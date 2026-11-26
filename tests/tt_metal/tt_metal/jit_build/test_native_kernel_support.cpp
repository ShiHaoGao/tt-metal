// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <elf.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/debug/inspector/data.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/experimental/native_kernel/native_kernel.hpp"
#include "mock_blackhole_fixture.hpp"
#include "llrt/hal.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_elffile.hpp"
#include "llrt/tt_memory.h"
#include "llrt/zone_meta.hpp"

namespace tt::tt_metal {
namespace {
// Complete linked RISC-V ELF fixture; copied from test_owned_elf.cpp so this
// receiver has no link-time dependency on another test translation unit.
struct LinkedElf {
    static constexpr size_t text_offset = 0x80;
    static constexpr size_t reloc_offset = 0x90;
    static constexpr size_t symbol_offset = 0xa8;
    static constexpr size_t strings_offset = 0xc8;
    static constexpr size_t names_offset = 0xd0;
    static constexpr size_t segments_offset = 0x130;
    static constexpr size_t sections_offset = 0x180;
    static constexpr size_t text_section = 1;
    static constexpr size_t relocation_section = 3;
    static constexpr size_t symbol_section = 4;
    static constexpr size_t names_section = 6;
    std::vector<std::byte> bytes = std::vector<std::byte>(sections_offset + 8 * sizeof(Elf32_Shdr));

    template <typename T>
    void put(size_t offset, const T& value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    }

    template <typename T>
    T get(size_t offset) const {
        T value{};
        std::memcpy(&value, bytes.data() + offset, sizeof(value));
        return value;
    }

    Elf32_Shdr section(size_t index) const { return get<Elf32_Shdr>(sections_offset + index * sizeof(Elf32_Shdr)); }
    void section(size_t index, const Elf32_Shdr& value) { put(sections_offset + index * sizeof(Elf32_Shdr), value); }

    explicit LinkedElf(uint32_t text_address = 0x1000, uint32_t data_address = 0x2000) {
        Elf32_Ehdr header{};
        std::memcpy(header.e_ident, ELFMAG, SELFMAG);
        header.e_ident[EI_CLASS] = ELFCLASS32;
        header.e_ident[EI_DATA] = ELFDATA2LSB;
        header.e_ident[EI_VERSION] = EV_CURRENT;
        header.e_type = ET_EXEC;
        header.e_machine = EM_RISCV;
        header.e_version = EV_CURRENT;
        header.e_entry = text_address;
        header.e_phoff = sizeof(header);
        header.e_shoff = sections_offset;
        header.e_ehsize = sizeof(header);
        header.e_phentsize = sizeof(Elf32_Phdr);
        header.e_phnum = 2;
        header.e_shentsize = sizeof(Elf32_Shdr);
        header.e_shnum = 8;
        header.e_shstrndx = names_section;
        put(0, header);
        put(sizeof(header), Elf32_Phdr{PT_LOAD, text_offset, text_address, text_address, 12, 12, PF_R | PF_X, 4});
        put(sizeof(header) + sizeof(Elf32_Phdr),
            Elf32_Phdr{PT_LOAD, text_offset + 12, data_address, text_address + 12, 4, 4, PF_R | PF_W, 4});
        // lui ra, hi(target); addi ra, ra, lo(target); ret
        put(text_offset, std::array<uint32_t, 4>{text_address | 0xb7u, 0x00808093u, 0x00008067u, 0x12345678u});
        put(reloc_offset, Elf32_Rela{text_address, ELF32_R_INFO(1, R_RISCV_HI20), 0});
        put(reloc_offset + sizeof(Elf32_Rela), Elf32_Rela{text_address + 4, ELF32_R_INFO(1, R_RISCV_LO12_I), 0});
        Elf32_Sym symbol{};
        symbol.st_name = 1;
        symbol.st_value = text_address + 8;
        symbol.st_info = ELF32_ST_INFO(STB_GLOBAL, STT_FUNC);
        symbol.st_shndx = text_section;
        put(symbol_offset + sizeof(Elf32_Sym), symbol);
        constexpr char strings[] = "\0target\0";
        std::memcpy(bytes.data() + strings_offset, strings, sizeof(strings));
        constexpr char names[] = "\0.text\0.data\0.rela.text\0.symtab\0.strtab\0.shstrtab\0.segments\0";
        std::memcpy(bytes.data() + names_offset, names, sizeof(names));
        const auto name = [&](const char* value) {
            size_t offset = 1;
            while (std::strcmp(names + offset, value)) {
                offset += std::strlen(names + offset) + 1;
            }
            return static_cast<uint32_t>(offset);
        };
        section(
            1,
            Elf32_Shdr{
                name(".text"), SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, text_address, text_offset, 12, 0, 0, 4, 0});
        section(
            2,
            Elf32_Shdr{
                name(".data"), SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, data_address, text_offset + 12, 4, 0, 0, 4, 0});
        section(
            3,
            Elf32_Shdr{
                name(".rela.text"),
                SHT_RELA,
                0,
                0,
                reloc_offset,
                2 * sizeof(Elf32_Rela),
                symbol_section,
                text_section,
                4,
                sizeof(Elf32_Rela)});
        section(
            4,
            Elf32_Shdr{
                name(".symtab"), SHT_SYMTAB, 0, 0, symbol_offset, 2 * sizeof(Elf32_Sym), 5, 1, 4, sizeof(Elf32_Sym)});
        section(5, Elf32_Shdr{name(".strtab"), SHT_STRTAB, 0, 0, strings_offset, sizeof(strings), 0, 0, 1, 0});
        section(6, Elf32_Shdr{name(".shstrtab"), SHT_STRTAB, 0, 0, names_offset, sizeof(names), 0, 0, 1, 0});
        section(7, Elf32_Shdr{name(".segments"), SHT_PROGBITS, 0, 0, segments_offset, 24, 0, 0, 4, 0});
        put(segments_offset, std::array<uint32_t, 6>{text_address, text_address, 12, data_address, data_address, 4});
    }
};

struct NativeElf {
    static constexpr size_t note_offset = 0x90;
    static constexpr size_t sections_offset = 0x200;
    std::vector<std::byte> bytes = std::vector<std::byte>(sections_offset + 8 * sizeof(Elf32_Shdr));
    template <class T>
    void put(size_t offset, const T& v) {
        std::memcpy(bytes.data() + offset, &v, sizeof(v));
    }
    NativeElf(uint8_t kind, uint8_t role) {
        Elf32_Ehdr h{};
        std::memcpy(h.e_ident, ELFMAG, SELFMAG);
        h.e_ident[EI_CLASS] = ELFCLASS32;
        h.e_ident[EI_DATA] = ELFDATA2LSB;
        h.e_ident[EI_VERSION] = EV_CURRENT;
        h.e_type = ET_EXEC;
        h.e_machine = EM_RISCV;
        h.e_version = EV_CURRENT;
        h.e_entry = 0x1000;
        h.e_phoff = sizeof(h);
        h.e_phnum = 2;
        h.e_phentsize = sizeof(Elf32_Phdr);
        h.e_ehsize = sizeof(h);
        h.e_shoff = sections_offset;
        h.e_shnum = 8;
        h.e_shentsize = sizeof(Elf32_Shdr);
        h.e_shstrndx = 4;
        put(0, h);
        put(sizeof(h), Elf32_Phdr{PT_LOAD, 0x80, 0x1000, 0x1000, 4, 4, PF_R | PF_X, 4});
        put(sizeof(h) + sizeof(Elf32_Phdr), Elf32_Phdr{PT_LOAD, 0x84, 0x2000, 0x1004, 4, 4, PF_R | PF_W, 4});
        put(0x80, uint32_t{0x00008067});
        put(0x84, uint32_t{0x12345678});
        put(note_offset,
            tt_native_image_record{
                TT_NATIVE_IMAGE_MAGIC,
                TT_NATIVE_IMAGE_ABI_VERSION,
                kind,
                role,
                TT_NATIVE_ARCH_BLACKHOLE,
                TT_NATIVE_LOADING_DISCRETE,
                TT_NATIVE_PROFILE_ABSENT,
                TT_NATIVE_PRINT_ABSENT,
                1,
                TT_NATIVE_WORKER_STREAM_SDK,
                0});
        constexpr char names[] = "\0.text\0.data\0.tt_native_image\0.shstrtab\0.symtab\0.strtab\0.rela.text\0";
        std::memcpy(bytes.data() + 0x100, names, sizeof(names));
        put(sections_offset + sizeof(Elf32_Shdr),
            Elf32_Shdr{1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x1000, 0x80, 4, 0, 0, 4, 0});
        put(sections_offset + 2 * sizeof(Elf32_Shdr),
            Elf32_Shdr{7, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0x2000, 0x84, 4, 0, 0, 4, 0});
        put(sections_offset + 3 * sizeof(Elf32_Shdr), Elf32_Shdr{13, SHT_PROGBITS, 0, 0, note_offset, 16, 0, 0, 4, 0});
        put(sections_offset + 4 * sizeof(Elf32_Shdr),
            Elf32_Shdr{30, SHT_STRTAB, 0, 0, 0x100, sizeof(names), 0, 0, 1, 0});
        put(sections_offset + 5 * sizeof(Elf32_Shdr),
            Elf32_Shdr{40, SHT_SYMTAB, 0, 0, 0x150, sizeof(Elf32_Sym), 6, 1, 4, sizeof(Elf32_Sym)});
        put(sections_offset + 6 * sizeof(Elf32_Shdr), Elf32_Shdr{48, SHT_STRTAB, 0, 0, 0x170, 1, 0, 0, 1, 0});
        put(sections_offset + 7 * sizeof(Elf32_Shdr),
            Elf32_Shdr{56, SHT_RELA, 0, 0, 0x180, 0, 5, 1, 4, sizeof(Elf32_Rela)});
    }
};

experimental::KernelElfImage native_image(uint8_t role = TT_NATIVE_ROLE_BRISC) {
    const std::array<NativeElf, 5> firmware_images{{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}}};
    const std::array<std::span<const std::byte>, 5> spans{
        firmware_images[0].bytes,
        firmware_images[1].bytes,
        firmware_images[2].bytes,
        firmware_images[3].bytes,
        firmware_images[4].bytes};
    const auto firmware = experimental::FirmwareBundle::from_images(spans);
    return experimental::KernelElfImage::from_bytes(
        NativeElf(TT_NATIVE_IMAGE_KERNEL, role).bytes, firmware, "owned native support");
}

void add_worker_contract(LinkedElf& input, tt::worker_stream_state::ImageRecord record) {
    constexpr size_t record_offset = 0x400;
    constexpr size_t names_offset = 0x480;
    input.bytes.resize(0x500);
    auto header = input.get<Elf32_Ehdr>(0);
    header.e_shnum = 9;
    input.put(0, header);
    constexpr char names[] =
        "\0.text\0.data\0.rela.text\0.symtab\0.strtab\0.shstrtab\0.segments\0.tt_worker_stream_state\0";
    std::memcpy(input.bytes.data() + names_offset, names, sizeof(names));
    const auto find_name = [&](const char* value) {
        size_t offset = 1;
        while (std::strcmp(names + offset, value)) {
            offset += std::strlen(names + offset) + 1;
        }
        return static_cast<uint32_t>(offset);
    };
    input.section(6, Elf32_Shdr{find_name(".shstrtab"), SHT_STRTAB, 0, 0, names_offset, sizeof(names), 0, 0, 1, 0});
    input.put(record_offset, record);
    input.section(
        8,
        Elf32_Shdr{
            find_name(".tt_worker_stream_state"), SHT_PROGBITS, 0, 0, record_offset, sizeof(record), 0, 0, 1, 0});
}

void add_zone(LinkedElf& input, uint32_t id, const char* name, uint32_t line) {
    constexpr size_t meta_offset = 0x400;
    constexpr size_t strings_offset = 0x410;
    constexpr size_t names_offset = 0x480;
    input.bytes.resize(0x500);
    auto header = input.get<Elf32_Ehdr>(0);
    header.e_shnum = 10;
    input.put(0, header);
    constexpr char names[] =
        "\0.text\0.data\0.rela.text\0.symtab\0.strtab\0.shstrtab\0.segments\0.tt_zone_meta\0.tt_zone_str\0";
    std::memcpy(input.bytes.data() + names_offset, names, sizeof(names));
    const auto find_name = [&](const char* value) {
        size_t offset = 1;
        while (std::strcmp(names + offset, value)) {
            offset += std::strlen(names + offset) + 1;
        }
        return static_cast<uint32_t>(offset);
    };
    input.section(6, Elf32_Shdr{find_name(".shstrtab"), SHT_STRTAB, 0, 0, names_offset, sizeof(names), 0, 0, 1, 0});
    const auto name_bytes = std::strlen(name) + 1;
    std::memcpy(input.bytes.data() + strings_offset, name, name_bytes);
    constexpr char file[] = "native.cpp";
    std::memcpy(input.bytes.data() + strings_offset + name_bytes, file, sizeof(file));
    input.put(meta_offset, std::array<uint32_t, 4>{id, 0, static_cast<uint32_t>(name_bytes), line});
    input.section(8, Elf32_Shdr{find_name(".tt_zone_meta"), SHT_PROGBITS, 0, 0, meta_offset, 16, 0, 0, 4, 0});
    input.section(
        9,
        Elf32_Shdr{
            find_name(".tt_zone_str"),
            SHT_PROGBITS,
            0,
            0,
            strings_offset,
            static_cast<uint32_t>(name_bytes + sizeof(file)),
            0,
            0,
            1,
            0});
}
}  // namespace

class NativeKernelSupport : public ::testing::Test {
protected:
    Hal hal_{tt::ARCH::BLACKHOLE, false, false, 0, false};
    llrt::RunTimeOptions options_{llrt::RunTimeOptions::ExplicitBuildOptions{.root_dir = "/", .cache_dir = "/tmp"}};
    KernelBuildContext context_{hal_, options_};
    const KernelSource source_ = KernelSource::from_source("void kernel_main() {}\n");
    const CoreRangeSet cores_{{CoreRange{CoreCoord{0, 0}}}};
};

TEST_F(NativeKernelSupport, ExplicitBuildContextConstructsBothKernelClassesWithoutRuntime) {
    ASSERT_FALSE(MetalContext::instance_exists());
    ComputeKernel compute(context_, source_, cores_, ComputeConfig{});
    DataMovementKernel data_movement(context_, source_, cores_, DataMovementConfig{});
    EXPECT_FALSE(compute.is_external_binary());
    EXPECT_FALSE(data_movement.is_external_binary());
    EXPECT_EQ(compute.kernel_source().source_, source_.source_);
    EXPECT_EQ(data_movement.kernel_source().source_, source_.source_);
    EXPECT_FALSE(MetalContext::instance_exists());
}

TEST_F(NativeKernelSupport, TypedBodyModeSeparatesSourceKernelHashes) {
    ComputeConfig native;
    native.body_mode = KernelBodyMode::Native;
    ComputeKernel sdk(context_, source_, cores_, ComputeConfig{});
    ComputeKernel native_kernel(context_, source_, cores_, native);
    EXPECT_NE(sdk.compute_hash(), native_kernel.compute_hash());
    DataMovementConfig native_dm;
    native_dm.body_mode = KernelBodyMode::Native;
    DataMovementKernel sdk_dm(context_, source_, cores_, DataMovementConfig{});
    DataMovementKernel native_dm_kernel(context_, source_, cores_, native_dm);
    EXPECT_NE(sdk_dm.compute_hash(), native_dm_kernel.compute_hash());
}

TEST_F(NativeKernelSupport, NativeHashIgnoresUnusedLlkOptionsAndPreservesRvvRecipe) {
    ComputeConfig first;
    first.body_mode = KernelBodyMode::Native;
    ComputeConfig second = first;
    second.math_fidelity = MathFidelity::LoFi;
    second.fp32_dest_acc_en = true;
    second.dst_full_sync_en = true;
    second.math_approx_mode = true;
    second.unpack_to_dest_mode = {UnpackToDestMode::UnpackToDestFp32};
    second.bfp8_pack_precise = true;
    ComputeKernel a(context_, source_, cores_, first);
    ComputeKernel b(context_, source_, cores_, second);
    EXPECT_EQ(a.compute_hash(), b.compute_hash());
    second.enable_trisc2_rvv = !first.enable_trisc2_rvv;
    ComputeKernel rvv(context_, source_, cores_, second);
    EXPECT_NE(a.compute_hash(), rvv.compute_hash());
}

TEST_F(NativeKernelSupport, ReservedBodyDefineRejectsWholeLateUpdate) {
    ComputeKernel kernel(context_, source_, cores_, ComputeConfig{});
    kernel.add_defines({{"KEEP", "1"}});
    const auto before = kernel.defines();
    EXPECT_ANY_THROW(kernel.add_defines({{"EARLIER", "2"}, {"TT_METAL_NATIVE_BODY", "1"}}));
    EXPECT_EQ(kernel.defines(), before);
}

TEST_F(NativeKernelSupport, ReservedBodyDefineRejectsConstruction) {
    ComputeConfig config;
    config.defines.emplace("TT_METAL_NATIVE_BODY", "1");
    EXPECT_ANY_THROW(ComputeKernel(context_, source_, cores_, config));
}

TEST(NativeKernelImageSupport, BytePackingOwnsCallerDataAndNeverUsesLabelAsAPath) {
    ASSERT_FALSE(MetalContext::instance_exists());
    ll_api::memory retained;
    {
        LinkedElf input;
        const auto original = input.bytes;
        retained = ll_api::memory(
            input.bytes,
            ll_api::memory::Loading::CONTIGUOUS_XIP,
            "/a/nonexistent/native/image/that/must/not/be/opened");
        EXPECT_EQ(input.bytes, original);
        std::fill(input.bytes.begin(), input.bytes.end(), std::byte{0});
    }
    EXPECT_EQ(retained.data(), (std::vector<uint32_t>{0x00000097u, 0x00808093u, 0x00008067u, 0x12345678u}));
    EXPECT_FALSE(MetalContext::instance_exists());
}

TEST(NativeKernelImageSupport, AlreadyOpenElfAndByteInputShareDiscretePacking) {
    LinkedElf input(0x2000, 0x1000);
    ll_api::ElfFile opened;
    opened.ReadImage(input.bytes, "already open");
    const auto from_opened = ll_api::memory::from_elf(opened, "diagnostic label", ll_api::memory::Loading::DISCRETE);
    const ll_api::memory from_bytes(input.bytes, ll_api::memory::Loading::DISCRETE, "diagnostic label");
    EXPECT_EQ(from_opened, from_bytes);
    EXPECT_EQ(from_bytes.data(), (std::vector<uint32_t>{0x12345678u, 0x000020b7u, 0x00808093u, 0x00008067u}));
}

TEST(NativeKernelImageSupport, DistinctByteImagesBothRegisterZoneMetadata) {
    LinkedElf first;
    LinkedElf second;
    constexpr uint32_t first_id = 0x00e10001;
    constexpr uint32_t second_id = 0x00e10002;
    add_zone(first, first_id, "first native zone", 71);
    add_zone(second, second_id, "second native zone", 72);
    auto& registry = tt::llrt::ZoneMetaRegistry::instance();
    registry.ingest_elf(first.bytes);
    registry.ingest_elf(second.bytes);
    std::map<uint32_t, std::string> names;
    registry.set_listener([&](std::span<const tt::llrt::ZoneMetaEntry* const> entries) {
        for (const auto* entry : entries) {
            names.emplace(entry->zone_id, entry->name);
        }
    });
    registry.set_listener([](std::span<const tt::llrt::ZoneMetaEntry* const>) {});
    EXPECT_EQ(names[first_id], "first native zone");
    EXPECT_EQ(names[second_id], "second native zone");
}

TEST(NativeKernelImageSupport, MalformedByteMetadataDoesNotOpenFallbackPathOrThrow) {
    const std::array<std::byte, 4> invalid{std::byte{0}, std::byte{1}, std::byte{2}, std::byte{3}};
    EXPECT_NO_THROW(tt::llrt::ZoneMetaRegistry::instance().ingest_elf(invalid));
}

TEST_F(NativeKernelSupport, ExternalKernelHasNoSourceCacheOrPrecompiledOverride) {
    NativeElfKernel kernel(
        context_, DEFAULT_CONTEXT_ID, cores_, experimental::NativeDataMovementConfig{native_image()});
    EXPECT_FALSE(kernel.binaries_exist_on_disk(nullptr, "/must/not/be/read"));
    EXPECT_ANY_THROW(
        kernel.set_precompiled_config(experimental::PrecompiledKernelConfig{.precompiled_dir = "/source/cache"}));
    EXPECT_THROW(kernel.get_profiler_zone_src_id(), std::logic_error);
    EXPECT_FALSE(MetalContext::instance_exists());
}

TEST_F(NativeKernelSupport, ExternalMetadataAndSizesRetainActualImageWithoutRuntime) {
    NativeElfKernel kernel(
        context_, DEFAULT_CONTEXT_ID, cores_, experimental::NativeDataMovementConfig{native_image()});
    const auto metadata = kernel.meta(nullptr);
    EXPECT_EQ(metadata.source, "owned native support");
    ASSERT_EQ(kernel.owned_binaries().size(), 1u);
    EXPECT_EQ(kernel.get_binary_packed_size(nullptr, 0), kernel.owned_binaries()[0]->get_packed_size());
    EXPECT_EQ(kernel.get_binary_text_size(nullptr, 0), kernel.owned_binaries()[0]->get_text_size());
    EXPECT_FALSE(MetalContext::instance_exists());
}

class NativeKernelMetadataMock : public MockBlackholeMeshDispatchFixture {};

TEST_F(NativeKernelMetadataMock, ExternalImagesHaveOpaqueAccessAndNoSourceElfPaths) {
    auto* device = devices_.at(0).get();
    const auto id = extract_context_id(device);
    const auto context = KernelBuildContext::from_runtime(id);
    const CoreRangeSet cores{CoreRange({0, 0}, {0, 0})};
    NativeElfKernel kernel(context, id, cores, experimental::NativeDataMovementConfig{native_image()});
    const auto access = kernel.query_buf_rw(*device);
    EXPECT_TRUE(access.opaque);
    EXPECT_TRUE(access.reads.empty());
    EXPECT_TRUE(access.writes.empty());
    EXPECT_TRUE(kernel.elf_paths_by_processor_index(*device, "/absent/source/cache").empty());
    EXPECT_EQ(kernel.binaries(*device), kernel.owned_binaries());
}

TEST_F(NativeKernelSupport, InspectorRetainsImageForFirstReadAfterKernelDestruction) {
    inspector::KernelImageRegistry registry;
    constexpr int watcher_id = 9173;
    std::vector<std::byte> expected;
    {
        NativeElfKernel kernel(
            context_, DEFAULT_CONTEXT_ID, cores_, experimental::NativeDataMovementConfig{native_image()});
        const auto bytes = kernel.native_images().images.front().image_bytes();
        expected.assign(bytes.begin(), bytes.end());
        registry.insert(watcher_id, kernel.native_images().images);
    }
    const auto retained = registry.find(watcher_id, TT_NATIVE_ROLE_BRISC);
    ASSERT_TRUE(retained);
    EXPECT_EQ(std::vector<std::byte>(retained->image_bytes().begin(), retained->image_bytes().end()), expected);
}

TEST(NativeKernelInspectorSupport, ReplacingWatcherIdUsesActualRoleAndRejectsMissingProcessor) {
    inspector::KernelImageRegistry registry;
    const auto brisc = native_image(TT_NATIVE_ROLE_BRISC);
    const auto ncrisc = native_image(TT_NATIVE_ROLE_NCRISC);
    registry.insert(9321, std::span(&brisc, 1));
    EXPECT_TRUE(registry.find(9321, TT_NATIVE_ROLE_BRISC));
    registry.insert(9321, std::span(&ncrisc, 1));
    EXPECT_FALSE(registry.find(9321, TT_NATIVE_ROLE_BRISC));
    const auto replaced = registry.find(9321, TT_NATIVE_ROLE_NCRISC);
    ASSERT_TRUE(replaced);
    EXPECT_EQ(replaced->role(), experimental::TensixKernelRole::Ncrisc);
    EXPECT_FALSE(registry.find(9321, TT_NATIVE_ROLE_TRISC0));
    EXPECT_FALSE(registry.find(1234567, TT_NATIVE_ROLE_NCRISC));
}

TEST(NativeKernelInspectorSupport, RegistryTeardownClearsIdentityWhileReturnedImageKeepsBytes) {
    std::optional<experimental::KernelElfImage> retained;
    std::vector<std::byte> expected;
    {
        inspector::KernelImageRegistry registry;
        const auto image = native_image();
        expected.assign(image.image_bytes().begin(), image.image_bytes().end());
        registry.insert(9471, std::span(&image, 1));
        retained = registry.find(9471, TT_NATIVE_ROLE_BRISC);
    }
    inspector::KernelImageRegistry next_context;
    EXPECT_FALSE(next_context.find(9471, TT_NATIVE_ROLE_BRISC));
    ASSERT_TRUE(retained);
    EXPECT_EQ(std::vector<std::byte>(retained->image_bytes().begin(), retained->image_bytes().end()), expected);
}

TEST(NativeKernelImageSupport, WorkerContractIsHarvestedByBytesAndAlreadyOpenElf) {
    using namespace tt::worker_stream_state;
    LinkedElf input;
    add_worker_contract(input, ImageRecord{kVersion, static_cast<uint8_t>(FirmwareRole::Brisc), 0, 0});
    ll_api::ElfFile elf;
    elf.ReadImage(input.bytes);
    const auto from_opened = ll_api::memory::from_elf(elf, "worker contract", ll_api::memory::Loading::DISCRETE);
    const ll_api::memory from_bytes(input.bytes, ll_api::memory::Loading::DISCRETE);
    EXPECT_TRUE(acceptsImage(from_opened.worker_stream_state_image(), FirmwareRole::Brisc));
    EXPECT_TRUE(acceptsImage(from_bytes.worker_stream_state_image(), FirmwareRole::Brisc));
}

TEST(NativeKernelImageSupport, InvalidWorkerContractDoesNotGrantOwnership) {
    using namespace tt::worker_stream_state;
    LinkedElf input;
    add_worker_contract(input, ImageRecord{kVersion, static_cast<uint8_t>(FirmwareRole::Brisc), 1, 0});
    const ll_api::memory packed(input.bytes, ll_api::memory::Loading::DISCRETE);
    EXPECT_FALSE(acceptsImage(packed.worker_stream_state_image(), FirmwareRole::Brisc));
    EXPECT_FALSE(acceptsImage(packed.worker_stream_state_image(), FirmwareRole::Trisc0));
}

TEST_F(NativeKernelMetadataMock, FirstLookupAfterProgramAndKernelDestructionRetainsOwnedBytes) {
    inspector::KernelImageRegistry registry;
    std::vector<std::byte> expected;
    constexpr int watcher_id = 9531;
    {
        Program program;
        auto* device = devices_.at(0).get();
        const auto id = extract_context_id(device);
        const auto context = KernelBuildContext::from_runtime(id);
        const CoreRangeSet cores{CoreRange({0, 0}, {0, 0})};
        auto kernel = std::make_shared<NativeElfKernel>(
            context, id, cores, experimental::NativeDataMovementConfig{native_image()});
        program.impl().add_kernel(kernel, HalProgrammableCoreType::TENSIX);
        const auto& image = kernel->native_images().images.front();
        expected.assign(image.image_bytes().begin(), image.image_bytes().end());
        registry.insert(watcher_id, kernel->native_images().images);
    }
    const auto retained = registry.find(watcher_id, TT_NATIVE_ROLE_BRISC);
    ASSERT_TRUE(retained);
    EXPECT_EQ(std::vector<std::byte>(retained->image_bytes().begin(), retained->image_bytes().end()), expected);
}
}  // namespace tt::tt_metal
