// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <elf.h>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/native_kernel.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include "../api/metal2_host_api/test_helpers.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/device/device_impl.hpp"
#include "impl/experimental/native_kernel/native_kernel.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_execution.hpp"
#include "impl/program/program_impl.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal {
namespace {
// A complete immutable ELF fixture, parsed by the production image reader.
// Declared firmware bytes are never registered as an actual successful boot.
struct PayloadElf {
    static constexpr size_t sections_offset = 0x200;
    std::vector<std::byte> bytes = std::vector<std::byte>(sections_offset + 8 * sizeof(Elf32_Shdr));

    template <class T>
    void put(size_t offset, const T& value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    }

    PayloadElf(uint8_t kind, uint8_t role) {
        Elf32_Ehdr header{};
        std::memcpy(header.e_ident, ELFMAG, SELFMAG);
        header.e_ident[EI_CLASS] = ELFCLASS32;
        header.e_ident[EI_DATA] = ELFDATA2LSB;
        header.e_ident[EI_VERSION] = EV_CURRENT;
        header.e_type = ET_EXEC;
        header.e_machine = EM_RISCV;
        header.e_version = EV_CURRENT;
        header.e_entry = 0x1000;
        header.e_phoff = sizeof(header);
        header.e_phnum = 2;
        header.e_phentsize = sizeof(Elf32_Phdr);
        header.e_ehsize = sizeof(header);
        header.e_shoff = sections_offset;
        header.e_shnum = 8;
        header.e_shentsize = sizeof(Elf32_Shdr);
        header.e_shstrndx = 4;
        put(0, header);
        put(sizeof(header), Elf32_Phdr{PT_LOAD, 0x80, 0x1000, 0x1000, 4, 4, PF_R | PF_X, 4});
        put(sizeof(header) + sizeof(Elf32_Phdr),
            Elf32_Phdr{PT_LOAD, 0x84, 0x2000, 0x1004, 4, 4, PF_R | PF_W, 4});
        put(0x80, uint32_t{0x00008067});
        put(0x84, uint32_t{0x12345678});
        put(0x90, tt_native_image_record{
                      TT_NATIVE_IMAGE_MAGIC, TT_NATIVE_IMAGE_ABI_VERSION, kind, role, TT_NATIVE_ARCH_BLACKHOLE,
                      kind == TT_NATIVE_IMAGE_KERNEL ? TT_NATIVE_LOADING_CONTIGUOUS_XIP : TT_NATIVE_LOADING_DISCRETE,
                      TT_NATIVE_PROFILE_ABSENT, TT_NATIVE_PRINT_ABSENT, 1,
                      TT_NATIVE_WORKER_STREAM_SDK, 0});
        constexpr char names[] = "\0.text\0.data\0.tt_native_image\0.shstrtab\0.symtab\0.strtab\0.rela.text\0";
        std::memcpy(bytes.data() + 0x100, names, sizeof(names));
        put(sections_offset + sizeof(Elf32_Shdr),
            Elf32_Shdr{1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x1000, 0x80, 4, 0, 0, 4, 0});
        put(sections_offset + 2 * sizeof(Elf32_Shdr),
            Elf32_Shdr{7, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0x2000, 0x84, 4, 0, 0, 4, 0});
        put(sections_offset + 3 * sizeof(Elf32_Shdr),
            Elf32_Shdr{13, SHT_PROGBITS, 0, 0, 0x90, 16, 0, 0, 4, 0});
        put(sections_offset + 4 * sizeof(Elf32_Shdr),
            Elf32_Shdr{30, SHT_STRTAB, 0, 0, 0x100, sizeof(names), 0, 0, 1, 0});
        put(sections_offset + 5 * sizeof(Elf32_Shdr),
            Elf32_Shdr{40, SHT_SYMTAB, 0, 0, 0x150, sizeof(Elf32_Sym), 6, 1, 4, sizeof(Elf32_Sym)});
        put(sections_offset + 6 * sizeof(Elf32_Shdr), Elf32_Shdr{48, SHT_STRTAB, 0, 0, 0x170, 1, 0, 0, 1, 0});
        put(sections_offset + 7 * sizeof(Elf32_Shdr),
            Elf32_Shdr{56, SHT_RELA, 0, 0, 0x180, 0, 5, 1, 4, sizeof(Elf32_Rela)});
    }

    void metadata(std::span<const std::byte> metadata, std::string_view section_name) {
        Elf32_Ehdr header{};
        std::memcpy(&header, bytes.data(), sizeof(header));
        std::array<Elf32_Shdr, 8> sections{};
        std::memcpy(sections.data(), bytes.data() + header.e_shoff, sizeof(sections));
        const auto names_section = sections[header.e_shstrndx];
        std::string names(reinterpret_cast<const char*>(bytes.data() + names_section.sh_offset), names_section.sh_size);
        const auto name_offset = names.size();
        names.append(section_name);
        names.push_back('\0');
        const size_t names_offset = std::max<size_t>(0x500, (0x400 + metadata.size() + 0xff) & ~size_t{0xff});
        const size_t table_offset = std::max<size_t>(0x600, (names_offset + names.size() + 0xff) & ~size_t{0xff});
        bytes.resize(table_offset + 9 * sizeof(Elf32_Shdr));
        std::memcpy(bytes.data() + 0x400, metadata.data(), metadata.size());
        std::memcpy(bytes.data() + names_offset, names.data(), names.size());
        sections[header.e_shstrndx].sh_offset = names_offset;
        sections[header.e_shstrndx].sh_size = names.size();
        std::memcpy(bytes.data() + table_offset, sections.data(), sizeof(sections));
        put(table_offset + 8 * sizeof(Elf32_Shdr),
            Elf32_Shdr{static_cast<uint32_t>(name_offset), SHT_PROGBITS, 0, 0, 0x400,
                       static_cast<uint32_t>(metadata.size()), 0, 0, 4, 0});
        header.e_shoff = table_offset;
        header.e_shnum = 9;
        put(0, header);
    }
};

experimental::KernelElfImage payload_image(uint8_t addressing, bool has_payload_window = true) {
    std::array<PayloadElf, TT_NATIVE_ROLE_COUNT> firmware{{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}}};
    for (uint8_t role = 0; role != firmware.size(); ++role) {
        const tt_niu_handoff_record record{
            TT_NIU_HANDOFF_MAGIC, TT_NIU_HANDOFF_VERSION, TT_NIU_HANDOFF_RECORD_BYTES, role,
            TT_NATIVE_ARCH_BLACKHOLE, 2, 16, TT_NIU_HANDOFF_LAYOUT_VERSION, TT_NIU_HANDOFF_PROTOCOL,
            0xb040, TT_NIU_HANDOFF_L1_BYTES, 0x9520, TT_NIU_HANDOFF_COUNTER_BYTES,
            TT_NIU_HANDOFF_COUNTER_CONTRACT, TT_NIU_HANDOFF_PROCESSOR_MASK, TT_NIU_HANDOFF_REQUEST_OFFSET,
            TT_NIU_HANDOFF_REQUEST_BYTES, TT_NIU_HANDOFF_RECEIPT_OFFSET, TT_NIU_HANDOFF_RECEIPT_BYTES,
            TT_NIU_TRAFFIC_TRACKED_ISSUING_NIU_V1};
        firmware[role].metadata(std::as_bytes(std::span(&record, 1)), ".tt_niu_handoff");
    }
    const auto bundle = experimental::FirmwareBundle::from_images(
        {firmware[0].bytes, firmware[1].bytes, firmware[2].bytes, firmware[3].bytes, firmware[4].bytes});
    const tt_native_noc_record header{
        TT_NATIVE_NOC_MAGIC, TT_NATIVE_NOC_ABI_VERSION,
        static_cast<uint16_t>(sizeof(tt_native_noc_record) +
                              (has_payload_window ? sizeof(tt_native_noc_window) : 0)), TT_NATIVE_ROLE_BRISC,
        TT_NATIVE_ARCH_BLACKHOLE, 0, TT_NIU_TRAFFIC_TRACKED_ISSUING_NIU_V1, 0, 0, 0,
        TT_NATIVE_NOC_PAYLOAD_WORKER_L1_NONPOSTED, static_cast<uint16_t>(has_payload_window), TT_NATIVE_NOC_WINDOW_BYTES};
    const tt_native_noc_window window{1, 3, 0, 64, 64, TT_NATIVE_NOC_WINDOW_READ, addressing, 1, 0};
    std::vector<std::byte> metadata(header.record_bytes);
    std::memcpy(metadata.data(), &header, sizeof(header));
    if (has_payload_window) std::memcpy(metadata.data() + sizeof(header), &window, sizeof(window));
    PayloadElf kernel(TT_NATIVE_IMAGE_KERNEL, TT_NATIVE_ROLE_BRISC);
    kernel.metadata(metadata, TT_NATIVE_NOC_SECTION);
    return experimental::KernelElfImage::from_bytes(kernel.bytes, bundle);
}

enum class ProjectionCase : uint8_t;
enum class OuterPreparationCase : uint8_t;

class NativePayloadBindingsTest : public ::testing::Test {
    template <class Execution>
    friend void exercise_projection_case(NativePayloadBindingsTest&, ProjectionCase);
    template <class Execution>
    friend void exercise_outer_preparation_case(NativePayloadBindingsTest&, OuterPreparationCase);

protected:
    void SetUp() override {
        slow.emplace();
        std::optional<std::string> previous;
        if (const auto* value = std::getenv("TT_METAL_ALLOCATOR_MODE_HYBRID")) previous = value;
        setenv("TT_METAL_ALLOCATOR_MODE_HYBRID", "1", 1);
        MetalEnvDescriptor descriptor{.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 2).value()};
        descriptor.set_device_profiler_mode(DeviceProfilerMode::Disabled);
        environment = std::make_unique<MetalEnv>(std::move(descriptor));
        context_id = MetalContext::create_instance(*environment);
        context = &MetalContext::instance(*context_id);
        const DispatchCoreConfig dispatch{DispatchCoreType::WORKER, DispatchCoreAxis::COL};
        context->initialize(dispatch, 1, {}, DEFAULT_WORKER_L1_SIZE, true);
        mesh = distributed::MeshDeviceImpl::create(
            *context_id, distributed::MeshDeviceConfig(distributed::MeshShape{1, 2}), DEFAULT_L1_SMALL_SIZE,
            DEFAULT_TRACE_REGION_SIZE, 1, dispatch, {}, DEFAULT_WORKER_L1_SIZE);
        if (previous) setenv("TT_METAL_ALLOCATOR_MODE_HYBRID", previous->c_str(), 1);
        else unsetenv("TT_METAL_ALLOCATOR_MODE_HYBRID");
        ASSERT_EQ(context->get_cluster().get_target_device_type(), tt::TargetDevice::Mock);
        ASSERT_EQ(mesh->get_devices().size(), 2u);
        for (auto* device : mesh->get_devices()) ASSERT_FALSE(context->native_firmware(device->id()));

        BufferShardingArgs sharding(
            ShardSpecBuffer(CoreRangeSet(CoreRange({0, 0}, {1, 0})), {1, 1}, ShardOrientation::ROW_MAJOR,
                            {1, 1}, {2, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
        experimental::per_core_allocation::set_per_core_allocation(sharding, true);
        distributed::DeviceLocalBufferConfig local;
        local.page_size = 1024;
        local.buffer_type = BufferType::L1;
        local.sharding_args = sharding;
        allocation = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local, mesh.get());
        make_workload(TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT);
    }

    void TearDown() override {
        kernel.reset();
        second_kernel.reset();
        work.reset();
        allocation.reset();
        if (mesh) {
            mesh->close();
            mesh.reset();
        }
        if (context_id) MetalContext::destroy_instance(false, *context_id);
        environment.reset();
        slow.reset();
    }

    void make_workload(
        uint8_t addressing, const CoreRangeSet& cores = CoreRangeSet(CoreRange({0, 0}, {1, 0})),
        bool has_payload_window = true) {
        Program program(std::make_shared<detail::ProgramImpl>(*context_id));
        const auto handle = experimental::CreateKernelFromElf(
            program, cores,
            experimental::NativeDataMovementConfig{
                payload_image(addressing, has_payload_window), NOC::NOC_0, NOC_MODE::DM_DYNAMIC_NOC});
        kernel = program.impl().get_kernel(handle);
        work = std::make_unique<distributed::MeshWorkload>();
        work->add_program(
            distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 0}, distributed::MeshCoordinate{0, 1}),
            std::move(program));
    }

    void add_same_type_kernel() {
        const auto handle = experimental::CreateKernelFromElf(
            program(), CoreRangeSet(CoreRange({1, 0}, {1, 0})),
            experimental::NativeDataMovementConfig{
                payload_image(TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT), NOC::NOC_0, NOC_MODE::DM_DYNAMIC_NOC});
        second_kernel = program().impl().get_kernel(handle);
    }

    Program& program() { return work->get_programs().begin()->second; }

    std::array<uint32_t, 3> arguments(const distributed::MeshCoordinate& coordinate, CoreCoord home) {
        auto* device = mesh->impl().get_device(coordinate);
        const auto endpoint = device->virtual_noc0_coordinate(0, device->worker_core_from_logical_core(home));
        const auto base = experimental::per_core_allocation::get_per_core_address(
            *allocation->get_device_buffer(coordinate), home);
        return {endpoint.x, endpoint.y, static_cast<uint32_t>(base)};
    }

    template <class Execution>
    auto requests() {
        std::vector<typename Execution::PayloadBindingRequest> result;
        for (uint32_t chip = 0; chip != 2; ++chip) {
            const distributed::MeshCoordinate coordinate{0, chip};
            auto* device = mesh->impl().get_device(coordinate);
            for (uint32_t x = 0; x != 2; ++x) {
                const CoreCoord issuer{x, 0};
                result.push_back({
                    .program = &program(), .kernel = kernel, .role = experimental::TensixKernelRole::Brisc,
                    .window = 0, .coordinate = coordinate, .issuer = issuer,
                    .arguments = arguments(coordinate, issuer),
                    .allocation = device->allocator_impl()->pin_l1(allocation, coordinate, issuer, BufferRegion{0, 64})});
            }
        }
        return result;
    }

    template <class Execution>
    static constexpr bool has_native_projection_api() {
        if constexpr (requires {
                          typename Execution::NativePayloadRequest;
                          typename Execution::NativePayloadProjection;
                          typename Execution::NativePayloadInspectionBatch;
                      }) {
            using Request = typename Execution::NativePayloadRequest;
            using Projection = typename Execution::NativePayloadProjection;
            using Batch = typename Execution::NativePayloadInspectionBatch;
            return requires(
                distributed::MeshDevice& candidate_mesh,
                std::span<distributed::MeshWorkload* const> candidate_workloads,
                std::vector<Request> candidate_requests,
                Projection& candidate_projection,
                Batch& candidate_batch) {
                {
                    Execution::prepare_native_payload_projection(
                        candidate_mesh, candidate_workloads, std::move(candidate_requests))
                } -> std::same_as<Projection>;
                { candidate_projection.inspect() } -> std::same_as<Batch>;
                Execution::acquire_managed(
                    candidate_mesh, candidate_workloads, std::move(candidate_projection), std::move(candidate_batch));
            } && !std::is_default_constructible_v<Projection> &&
                   !std::is_aggregate_v<Projection> && !std::is_copy_constructible_v<Projection> &&
                   std::is_move_constructible_v<Projection> && !std::is_default_constructible_v<Batch> &&
                   !std::is_aggregate_v<Batch> && !std::is_copy_constructible_v<Batch> &&
                   std::is_move_constructible_v<Batch>;
        } else {
            return false;
        }
    }

    template <class Execution>
    static constexpr bool has_native_projection_validation_api() {
        if constexpr (has_native_projection_api<Execution>()) {
            return requires(
                const typename Execution::NativePayloadProjection& projection,
                distributed::MeshDevice& candidate_mesh,
                std::span<distributed::MeshWorkload* const> candidate_workloads,
                const typename Execution::NativePayloadInspectionBatch& batch) {
                { projection.validate(candidate_mesh, candidate_workloads, batch) } -> std::same_as<void>;
            };
        } else {
            return false;
        }
    }

    template <class Execution>
    static constexpr bool has_outer_preparation_api() {
        if constexpr (has_native_projection_validation_api<Execution>()) {
            if constexpr (requires { typename Execution::NativePayloadProjection::Scope; }) {
                using Projection = typename Execution::NativePayloadProjection;
                using Batch = typename Execution::NativePayloadInspectionBatch;
                using Scope = typename Projection::Scope;
                return requires(
                    Projection& mutable_projection,
                    const Projection& const_projection,
                    detail::ProgramPreparation& preparation,
                    std::mutex& lock,
                    const Batch& batch,
                    const Scope& scope,
                    const typename Execution::Preparation& execution_prep) {
                    { mutable_projection.prepare(preparation, lock) } -> std::same_as<Scope>;
                    { const_projection.validate_issue(batch) } -> std::same_as<void>;
                    { const_projection.validate_active_issue() } -> std::same_as<void>;
                    { scope.owns_inspection_batch() } -> std::same_as<bool>;
                    { execution_prep.owns_payload_inspections() } -> std::same_as<bool>;
                } && !std::is_default_constructible_v<Scope> && !std::is_copy_constructible_v<Scope> &&
                       std::is_nothrow_move_constructible_v<Scope>;
            } else {
                return false;
            }
        } else {
            return false;
        }
    }

    template <class Execution>
    auto projection_inputs(bool remote_home = false, bool include_second = false) {
        using Request = typename Execution::NativePayloadRequest;
        using Pin = AllocatorImpl::L1AllocationPin;
        std::vector<Pin> pins;
        std::vector<Request> requests;
        auto append_kernel = [&](const std::shared_ptr<Kernel>& selected) {
            for (uint32_t chip = 0; chip != 2; ++chip) {
                const distributed::MeshCoordinate coordinate{0, chip};
                auto* device = mesh->impl().get_device(coordinate);
                for (const CoreCoord issuer : selected->logical_cores()) {
                    const CoreCoord home = remote_home ? CoreCoord{1 - issuer.x, 0} : issuer;
                    auto pin = device->allocator_impl()->pin_l1(
                        allocation, coordinate, home, BufferRegion{0, 64});
                    const auto tuple = arguments(coordinate, home);
                    requests.push_back({
                        .program = &program(), .kernel = selected, .role = experimental::TensixKernelRole::Brisc,
                        .window = 0, .coordinate = coordinate, .issuer = issuer,
                        .arguments = tuple, .allocation = pin.view()});
                    pins.push_back(std::move(pin));
                }
            }
        };
        append_kernel(kernel);
        if (include_second) append_kernel(second_kernel);
        return std::tuple{std::move(pins), std::move(requests)};
    }

    template <class Execution>
    void expect_projection_boot_only_failure(
        typename Execution::NativePayloadProjection&& projection,
        typename Execution::NativePayloadInspectionBatch&& batch,
        std::span<distributed::MeshWorkload* const> workloads) {
        try {
            auto invocation =
                Execution::acquire_managed(*mesh, workloads, std::move(projection), std::move(batch));
            FAIL() << "Mock payload projection unexpectedly produced a managed invocation";
        } catch (const std::exception& error) {
            EXPECT_NE(
                std::string(error.what()).find("successful actual SDK boot"),
                std::string::npos)
                << "Projection should pass CPU identity/tuple validation before the expected Mock boot failure: "
                << error.what();
        }
    }

    enum class Case {
        HostPreparation, BatchContract, MissingCoverage, DuplicateCoverage, ForeignProgram, ForeignKernel,
        WrongRole, WrongWindow, WrongPlacement, WrongIssuer, WrongDevice, WrongEndpoint,
        ChildBounds, BaseAlignment, IssuerLocal, IssuerLocalTuple, MissingBootConsumesBatch, ProgramChanged,
        WorkloadChanged
    };

    enum class PinViewCase {
        IssuedContract, NonOwning, MoveIdentity, LastPin, Withdrawal, ScopedInspection
    };

    template <class Pin>
    void exercise_pin_view(PinViewCase test) {
        const distributed::MeshCoordinate coordinate{0, 0};
        const CoreCoord home{1, 0};
        auto* device = mesh->impl().get_device(coordinate);
        auto* original_buffer = allocation->get_device_buffer(coordinate);
        const auto original_id = original_buffer->unique_id();
        const auto base = experimental::per_core_allocation::get_per_core_address(*original_buffer, home);
        auto& allocator = *device->allocator_impl();
        std::optional<Pin> pin(allocator.pin_l1(allocation, coordinate, home, BufferRegion{64, 128}));
        ASSERT_TRUE(pin->live());

        // Keep the missing-API path runnable: a compile failure is not a
        // behavioral RED for allocator-issued views.
        if constexpr (requires(
                          const Pin& original,
                          const typename Pin::View& view,
                          const typename Pin::Inspection& inspection) {
                          original.view();
                          view.inspect();
                          inspection.buffer();
                          inspection.allocation_id();
                          inspection.device();
                          inspection.core();
                          inspection.begin();
                          inspection.end();
                          inspection.live();
                      }) {
            using View = typename Pin::View;
            using Inspection = typename Pin::Inspection;
            const Pin& original_pin = *pin;
            auto view = original_pin.view();
            const auto expect_original = [&](const Inspection& inspection) {
                EXPECT_TRUE(inspection.live());
                EXPECT_EQ(&inspection.buffer(), original_buffer);
                EXPECT_EQ(inspection.allocation_id(), original_id);
                EXPECT_EQ(inspection.device(), device);
                EXPECT_EQ(inspection.core(), home);
                EXPECT_EQ(inspection.begin(), base + 64);
                EXPECT_EQ(inspection.end(), base + 192);
            };
            {
                auto inspection = view.inspect();
                ASSERT_TRUE(inspection);
                expect_original(*inspection);
            }

            switch (test) {
                case PinViewCase::IssuedContract: {
                    EXPECT_FALSE(std::is_default_constructible_v<Pin>);
                    EXPECT_FALSE(std::is_copy_constructible_v<Pin>);
                    EXPECT_FALSE(std::is_copy_assignable_v<Pin>);
                    EXPECT_TRUE(std::is_nothrow_move_constructible_v<Pin>);
                    EXPECT_TRUE(std::is_nothrow_move_assignable_v<Pin>);
                    EXPECT_FALSE(std::is_default_constructible_v<View>);
                    EXPECT_FALSE(std::is_aggregate_v<View>);
                    EXPECT_TRUE(std::is_copy_constructible_v<View>);
                    EXPECT_TRUE(std::is_copy_assignable_v<View>);
                    EXPECT_FALSE((std::is_constructible_v<View, const Pin&>));
                    EXPECT_FALSE((std::is_constructible_v<View, Pin*>));
                    EXPECT_FALSE((std::is_constructible_v<View, std::shared_ptr<Pin>>));
                    EXPECT_FALSE((std::is_constructible_v<View, std::weak_ptr<Pin>>));
                    EXPECT_FALSE((std::is_constructible_v<View, std::weak_ptr<const Pin>>));
                    EXPECT_FALSE((std::is_constructible_v<View, std::weak_ptr<void>>));
                    EXPECT_FALSE((requires { typename Pin::State; }));
                    EXPECT_FALSE(std::is_default_constructible_v<Inspection>);
                    EXPECT_FALSE(std::is_aggregate_v<Inspection>);
                    EXPECT_FALSE(std::is_copy_constructible_v<Inspection>);
                    EXPECT_FALSE(std::is_copy_assignable_v<Inspection>);
                    EXPECT_TRUE(std::is_nothrow_move_constructible_v<Inspection>);
                    EXPECT_TRUE(std::is_nothrow_destructible_v<Inspection>);
                    EXPECT_TRUE((std::is_same_v<decltype(original_pin.view()), View>));
                    EXPECT_TRUE((std::is_same_v<decltype(std::as_const(view).inspect()), std::optional<Inspection>>));
                    break;
                }
                case PinViewCase::NonOwning: {
                    std::weak_ptr<distributed::MeshBuffer> original_allocation = allocation;
                    allocation.reset();
                    EXPECT_FALSE(original_allocation.expired());
                    pin.reset();
                    EXPECT_TRUE(original_allocation.expired());
                    EXPECT_FALSE(view.inspect());
                    break;
                }
                case PinViewCase::MoveIdentity: {
                    std::optional<Pin> destination(
                        allocator.pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32}));
                    auto replaced_view = destination->view();
                    Pin moved(std::move(*pin));
                    pin.reset();
                    *destination = std::move(moved);
                    EXPECT_FALSE(moved.live());
                    EXPECT_FALSE(replaced_view.inspect());
                    {
                        auto inspection = view.inspect();
                        ASSERT_TRUE(inspection);
                        expect_original(*inspection);
                    }
                    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
                    destination.reset();
                    EXPECT_FALSE(view.inspect());
                    EXPECT_NO_THROW(allocation->deallocate());
                    break;
                }
                case PinViewCase::LastPin: {
                    auto copied_view = view;
                    {
                        auto inspection = copied_view.inspect();
                        ASSERT_TRUE(inspection);
                        expect_original(*inspection);
                    }
                    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
                    pin.reset();
                    EXPECT_FALSE(view.inspect());
                    EXPECT_FALSE(copied_view.inspect());
                    EXPECT_NO_THROW(allocation->deallocate());
                    EXPECT_FALSE(allocation->is_allocated());
                    break;
                }
                case PinViewCase::Withdrawal: {
                    auto inspection = view.inspect();
                    ASSERT_TRUE(inspection);
                    ASSERT_TRUE(pin->live());
                    EXPECT_TRUE(mesh->close());
                    EXPECT_FALSE(pin->live());
                    EXPECT_FALSE(inspection->live());
                    EXPECT_FALSE(view.inspect());
                    EXPECT_NO_THROW(inspection.reset());
                    EXPECT_NO_THROW(pin.reset());
                    EXPECT_NO_THROW(allocation.reset());
                    break;
                }
                case PinViewCase::ScopedInspection: {
                    std::weak_ptr<distributed::MeshBuffer> original_allocation = allocation;
                    {
                        // The inspection can become the last native owner.
                        // This proves its scoped lifetime only; production
                        // lock placement needs its own integration coverage.
                        auto inspection = view.inspect();
                        ASSERT_TRUE(inspection);
                        pin.reset();
                        allocation.reset();
                        EXPECT_FALSE(original_allocation.expired());
                        expect_original(*inspection);
                        {
                            auto retained = original_allocation.lock();
                            ASSERT_TRUE(retained);
                            EXPECT_THROW(retained->deallocate(), std::runtime_error);
                        }
                    }
                    EXPECT_TRUE(original_allocation.expired());
                    EXPECT_FALSE(view.inspect());
                    break;
                }
            }
        } else {
            ADD_FAILURE() << "SDK lacks allocator-issued non-owning L1 pin views and scoped native inspections";
        }
    }

    template <class Execution>
    void exercise(Case test) {
        if constexpr (requires { typename Execution::PayloadBindingRequest; typename Execution::PayloadBindings; }) {
            if (test == Case::IssuerLocal || test == Case::IssuerLocalTuple)
                make_workload(TT_NATIVE_NOC_WINDOW_ISSUER_LOCAL);
            auto rows = requests<Execution>();
            const std::array workloads{work.get()};
            if (test == Case::HostPreparation || test == Case::BatchContract || test == Case::IssuerLocalTuple) {
                EXPECT_TRUE(kernel->cores_with_runtime_args().empty());
                if (test == Case::IssuerLocalTuple) {
                    const auto remote = arguments(distributed::MeshCoordinate{0, 0}, {1, 0});
                    rows.front().arguments[0] = remote[0];
                    rows.front().arguments[1] = remote[1];
                }
                {
                    auto bindings = Execution::prepare_payload_bindings(*mesh, workloads, std::move(rows));
                    EXPECT_FALSE(std::is_default_constructible_v<typename Execution::PayloadBindings>);
                    EXPECT_FALSE(std::is_aggregate_v<typename Execution::PayloadBindings>);
                    EXPECT_FALSE(std::is_copy_constructible_v<typename Execution::PayloadBindings>);
                    EXPECT_TRUE(std::is_move_constructible_v<typename Execution::PayloadBindings>);
                    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
                    for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
                }
                EXPECT_NO_THROW(allocation->deallocate());
                return;
            }
            if (test == Case::MissingBootConsumesBatch || test == Case::ProgramChanged || test == Case::WorkloadChanged) {
                auto bindings = Execution::prepare_payload_bindings(*mesh, workloads, std::move(rows));
                if (test == Case::ProgramChanged) {
                    experimental::CreateKernelFromElf(
                        program(), CoreRangeSet(CoreRange({2, 0}, {2, 0})),
                        experimental::NativeDataMovementConfig{
                            payload_image(TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT), NOC::NOC_0, NOC_MODE::DM_DYNAMIC_NOC});
                } else if (test == Case::WorkloadChanged) {
                    work->get_programs().clear();
                }
                try {
                    auto invocation = Execution::acquire_managed(*mesh, workloads, std::move(bindings));
                    FAIL() << "Host preparation must not manufacture a successful actual boot";
                } catch (const std::exception& error) {
                    if (test == Case::MissingBootConsumesBatch)
                        EXPECT_NE(std::string(error.what()).find("successful actual SDK boot"), std::string::npos);
                    else
                        EXPECT_EQ(std::string(error.what()).find("successful actual SDK boot"), std::string::npos)
                            << "Changed original objects must be rejected before consulting boot: " << error.what();
                }
                try {
                    auto invocation = Execution::acquire_managed(*mesh, workloads, std::move(bindings));
                    FAIL() << "A payload binding batch must be consumed even when acquisition fails";
                } catch (const std::exception& error) {
                    EXPECT_NE(std::string(error.what()).find("consum"), std::string::npos) << error.what();
                }
                EXPECT_NO_THROW(allocation->deallocate());
                return;
            }
            Program foreign(std::make_shared<detail::ProgramImpl>(*context_id));
            switch (test) {
                case Case::MissingCoverage: rows.pop_back(); break;
                case Case::DuplicateCoverage: {
                    auto extra = requests<Execution>();
                    rows.push_back(std::move(extra.front()));
                    break;
                }
                case Case::ForeignProgram: rows.front().program = &foreign; break;
                case Case::ForeignKernel: {
                    const auto handle = experimental::CreateKernelFromElf(
                        foreign, CoreRangeSet(CoreRange({0, 0}, {1, 0})),
                        experimental::NativeDataMovementConfig{
                            payload_image(TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT), NOC::NOC_0, NOC_MODE::DM_DYNAMIC_NOC});
                    rows.front().kernel = foreign.impl().get_kernel(handle);
                    break;
                }
                case Case::WrongRole: rows.front().role = experimental::TensixKernelRole::Ncrisc; break;
                case Case::WrongWindow: rows.front().window = 1; break;
                case Case::WrongPlacement: rows.front().coordinate = distributed::MeshCoordinate{0, 2}; break;
                case Case::WrongIssuer: rows.front().issuer = CoreCoord{2, 0}; break;
                case Case::WrongDevice: std::swap(rows.front().allocation, rows.back().allocation); break;
                case Case::WrongEndpoint: rows.front().arguments = arguments(distributed::MeshCoordinate{0, 0}, {1, 0}); break;
                case Case::ChildBounds: rows.front().arguments[2] += 64; break;
                case Case::BaseAlignment: {
                    const distributed::MeshCoordinate coordinate{0, 0};
                    rows.front().allocation = mesh->impl().get_device(coordinate)->allocator_impl()->pin_l1(
                        allocation, coordinate, {0, 0}, BufferRegion{0, 128});
                    rows.front().arguments[2] += 1;
                    break;
                }
                case Case::IssuerLocal: {
                    // The remote tuple must not widen an issuer-local window's home.
                    const distributed::MeshCoordinate coordinate{0, 0};
                    rows.front().arguments = arguments(coordinate, {1, 0});
                    rows.front().allocation = mesh->impl().get_device(coordinate)->allocator_impl()->pin_l1(
                        allocation, coordinate, {1, 0}, BufferRegion{0, 64});
                    break;
                }
                default: FAIL() << "Unexpected payload binding test case"; return;
            }
            EXPECT_THROW(Execution::prepare_payload_bindings(*mesh, workloads, std::move(rows)), std::exception);
        } else {
            ADD_FAILURE() << "SDK lacks original-allocation payload preparation and its single-use managed binding batch";
        }
    }

    std::optional<experimental::test_helpers::ScopedSlowDispatchOverride> slow;
    std::unique_ptr<MetalEnv> environment;
    std::optional<ContextId> context_id;
    MetalContext* context = nullptr;
    std::shared_ptr<distributed::MeshDevice> mesh;
    std::shared_ptr<distributed::MeshBuffer> allocation;
    std::unique_ptr<distributed::MeshWorkload> work;
    std::shared_ptr<Kernel> kernel;
    std::shared_ptr<Kernel> second_kernel;
};

TEST_F(NativePayloadBindingsTest, OriginalImageAndAllocationDoNotManufactureFirmwareOrUnboundTrafficEligibility) {
    auto* native = dynamic_cast<NativeElfKernel*>(kernel.get());
    ASSERT_NE(native, nullptr);
    ASSERT_EQ(native->native_images().images.front().noc_windows().size(), 1u);
    EXPECT_TRUE(kernel->cores_with_runtime_args().empty());
    EXPECT_THROW(native->validate_managed_traffic(), std::exception);
    const distributed::MeshCoordinate coordinate{0, 0};
    auto pin = mesh->impl().get_device(coordinate)->allocator_impl()->pin_l1(
        allocation, coordinate, {0, 0}, BufferRegion{0, 64});
    EXPECT_TRUE(pin.live());
    for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
}


// Host-owner destruction only: no test publishes LoadedFirmware, issue,
// selector clean, or native Retired. This covers the same real payload owner
// reset used by the lock-outside-destruction retirement path.
TEST_F(NativePayloadBindingsTest, PayloadOwnerMovesReleaseOnlyTheReplacedActualAllocationPins) {
    using Execution = detail::ProgramExecution;
    const std::array workloads{work.get()};
    auto firstAllocation = allocation;
    auto first = Execution::prepare_payload_bindings(*mesh, workloads, requests<Execution>());
    auto moved = std::move(first);
    EXPECT_THROW(firstAllocation->deallocate(), std::runtime_error);
    {
        // The moved-from owner has no residual pin. Its destruction cannot
        // release pins retained by the actual moved-to owner.
        auto empty = std::move(first);
    }
    EXPECT_THROW(firstAllocation->deallocate(), std::runtime_error);

    BufferShardingArgs sharding(
        ShardSpecBuffer(CoreRangeSet(CoreRange({0, 0}, {1, 0})), {1, 1},
                        ShardOrientation::ROW_MAJOR, {1, 1}, {2, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(sharding, true);
    distributed::DeviceLocalBufferConfig local;
    local.page_size = 1024;
    local.buffer_type = BufferType::L1;
    local.sharding_args = sharding;
    allocation = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{2048}, local, mesh.get());
    auto second = Execution::prepare_payload_bindings(*mesh, workloads, requests<Execution>());
    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
    moved = std::move(second);
    EXPECT_NO_THROW(firstAllocation->deallocate());
    EXPECT_FALSE(firstAllocation->is_allocated());
    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
    {
        auto finalOwner = std::move(moved);
    }
    EXPECT_NO_THROW(allocation->deallocate());
    EXPECT_FALSE(allocation->is_allocated());
    for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
}

TEST_F(NativePayloadBindingsTest, PayloadOwnerAloneRetainsOriginalProgramKernelAndAllocationUntilDestruction) {
    using Execution = detail::ProgramExecution;
    std::weak_ptr<detail::ProgramImpl> originalProgram = program().impl().shared_from_this();
    std::weak_ptr<Kernel> originalKernel = kernel;
    std::weak_ptr<distributed::MeshBuffer> originalAllocation = allocation;
    const std::array workloads{work.get()};
    {
        auto bindings = Execution::prepare_payload_bindings(*mesh, workloads, requests<Execution>());
        work.reset();
        kernel.reset();
        allocation.reset();
        EXPECT_FALSE(originalProgram.expired());
        EXPECT_FALSE(originalKernel.expired());
        EXPECT_FALSE(originalAllocation.expired());
        auto retained = originalAllocation.lock();
        ASSERT_TRUE(retained);
        EXPECT_THROW(retained->deallocate(), std::runtime_error);
        auto moved = std::move(bindings);
        EXPECT_FALSE(originalProgram.expired());
        EXPECT_FALSE(originalKernel.expired());
        EXPECT_FALSE(originalAllocation.expired());
    }
    EXPECT_TRUE(originalProgram.expired());
    EXPECT_TRUE(originalKernel.expired());
    EXPECT_TRUE(originalAllocation.expired());
    for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
}

enum class ProjectionCase : uint8_t {
    MultipleKernels,
    InventoryMutation,
    ProgramWrapperLifetime,
    RuntimeEndpointRemoteHome,
    IssuerLocalRemoteHome,
    StalePin,
    ChangedTupleAndWindow,
    OpaqueIdentity,
    ForeignInspectionBatch,
    MovedFromInspectionBatch,
    MovedProjectionInspectionBatch,
    ProgramWrapperReplacement,
    EmptyWindowInventory,
};

template <class Execution>
void exercise_projection_case(NativePayloadBindingsTest& test, ProjectionCase scenario) {
    if constexpr (!NativePayloadBindingsTest::template has_native_projection_api<Execution>()) {
        ADD_FAILURE() << "SDK lacks canonical native payload projection and inspection batch";
        return;
    } else {
        auto& mesh = *test.mesh;
        auto& work = test.work;
        auto& allocation = test.allocation;
        switch (scenario) {
            case ProjectionCase::MultipleKernels: {
                test.make_workload(
                    TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT, CoreRangeSet(CoreRange({0, 0}, {0, 0})));
                test.add_same_type_kernel();
                const std::array workloads{work.get()};
                ASSERT_EQ(test.program().impl().num_kernels(), 2u);
                const auto core_type_index =
                    test.context->hal().get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
                ASSERT_EQ(test.program().impl().get_kernels(core_type_index).size(), 2u);
                {
                    auto [pins, rows] = test.template projection_inputs<Execution>();
                    ASSERT_EQ(rows.size(), 2u);
                    try {
                        auto incomplete =
                            Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                        FAIL() << "A projection missing the second native kernel unexpectedly passed coverage";
                    } catch (const std::exception& error) {
                        EXPECT_NE(
                            std::string(error.what()).find("cover every image window"), std::string::npos)
                            << error.what();
                    }
                }
                auto [pins, rows] = test.template projection_inputs<Execution>(false, true);
                ASSERT_EQ(rows.size(), 4u);
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                auto batch = projection.inspect();
                EXPECT_FALSE(std::is_default_constructible_v<decltype(batch)>);
                test.template expect_projection_boot_only_failure<Execution>(
                    std::move(projection), std::move(batch), workloads);
                break;
            }
            case ProjectionCase::InventoryMutation: {
                auto [pins, rows] = test.template projection_inputs<Execution>();
                const std::array workloads{work.get()};
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                auto batch = projection.inspect();
                work->get_programs().clear();
                try {
                    auto invocation =
                        Execution::acquire_managed(mesh, workloads, std::move(projection), std::move(batch));
                    FAIL() << "A workload with a changed original inventory unexpectedly acquired";
                } catch (const std::exception& error) {
                    EXPECT_EQ(
                        std::string(error.what()).find("successful actual SDK boot"), std::string::npos)
                        << "Inventory drift must be rejected before consulting Mock boot: " << error.what();
                }
                break;
            }
            case ProjectionCase::ProgramWrapperLifetime: {
                auto [pins, rows] = test.template projection_inputs<Execution>();
                const std::array workloads{work.get()};
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                auto first = projection.inspect();
                work.reset();
                EXPECT_NO_THROW({
                    auto second = projection.inspect();
                    (void)second;
                });
                EXPECT_FALSE(std::is_copy_constructible_v<decltype(first)>);
                break;
            }
            case ProjectionCase::RuntimeEndpointRemoteHome: {
                auto [pins, rows] = test.template projection_inputs<Execution>(true, false);
                const std::array workloads{work.get()};
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                auto batch = projection.inspect();
                test.template expect_projection_boot_only_failure<Execution>(
                    std::move(projection), std::move(batch), workloads);
                break;
            }
            case ProjectionCase::IssuerLocalRemoteHome: {
                test.make_workload(TT_NATIVE_NOC_WINDOW_ISSUER_LOCAL);
                auto [pins, rows] = test.template projection_inputs<Execution>(true, false);
                const std::array workloads{work.get()};
                try {
                    auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                    FAIL() << "IssuerLocal projection unexpectedly accepted a remote allocation home";
                } catch (const std::exception& error) {
                    EXPECT_EQ(
                        std::string(error.what()).find("successful actual SDK boot"), std::string::npos)
                        << "IssuerLocal remote-home rejection must precede Mock boot: " << error.what();
                }
                break;
            }
            case ProjectionCase::StalePin: {
                auto [pins, rows] = test.template projection_inputs<Execution>();
                const std::array workloads{work.get()};
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                auto batch = projection.inspect();
                ASSERT_TRUE(mesh.close());
                try {
                    auto invocation =
                        Execution::acquire_managed(mesh, workloads, std::move(projection), std::move(batch));
                    FAIL() << "A projection with withdrawn allocator pins unexpectedly acquired";
                } catch (const std::exception& error) {
                    EXPECT_EQ(
                        std::string(error.what()).find("successful actual SDK boot"), std::string::npos)
                        << "Stale projection must be rejected before Mock boot: " << error.what();
                }
                break;
            }
            case ProjectionCase::ChangedTupleAndWindow: {
                const std::array workloads{work.get()};
                {
                    auto [pins, rows] = test.template projection_inputs<Execution>();
                    rows.front().arguments[2] += 64;
                    try {
                        auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                        FAIL() << "A tuple outside the exact child unexpectedly produced a projection";
                    } catch (const std::exception& error) {
                        EXPECT_EQ(std::string(error.what()).find("successful actual SDK boot"), std::string::npos);
                    }
                }
                {
                    auto [pins, rows] = test.template projection_inputs<Execution>();
                    rows.front().window = 1;
                    try {
                        auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                        FAIL() << "A window outside the immutable image inventory unexpectedly projected";
                    } catch (const std::exception& error) {
                        EXPECT_EQ(std::string(error.what()).find("successful actual SDK boot"), std::string::npos);
                    }
                }
                break;
            }
            case ProjectionCase::OpaqueIdentity: {
                using Projection = typename Execution::NativePayloadProjection;
                using Batch = typename Execution::NativePayloadInspectionBatch;
                auto [first_pins, first_rows] = test.template projection_inputs<Execution>();
                auto [second_pins, second_rows] = test.template projection_inputs<Execution>();
                const std::array workloads{work.get()};
                auto first = Execution::prepare_native_payload_projection(mesh, workloads, std::move(first_rows));
                auto second = Execution::prepare_native_payload_projection(mesh, workloads, std::move(second_rows));
                auto first_batch = first.inspect();
                auto second_batch = second.inspect();
                EXPECT_FALSE(std::is_default_constructible_v<Projection>);
                EXPECT_FALSE(std::is_aggregate_v<Projection>);
                EXPECT_FALSE(std::is_copy_constructible_v<Projection>);
                EXPECT_TRUE(std::is_nothrow_move_constructible_v<Projection>);
                EXPECT_FALSE(std::is_default_constructible_v<Batch>);
                EXPECT_FALSE(std::is_aggregate_v<Batch>);
                EXPECT_FALSE(std::is_copy_constructible_v<Batch>);
                EXPECT_TRUE(std::is_nothrow_move_constructible_v<Batch>);
                EXPECT_FALSE((std::is_constructible_v<Batch, const Projection&>));
                EXPECT_FALSE((std::is_constructible_v<Projection, const Batch&>));
                auto moved = std::move(first);
                auto moved_batch = moved.inspect();
                (void)first_batch;
                (void)second_batch;
                (void)moved_batch;
                EXPECT_FALSE(std::is_copy_assignable_v<Batch>);
                break;
            }
            case ProjectionCase::ForeignInspectionBatch:
            case ProjectionCase::MovedFromInspectionBatch:
            case ProjectionCase::MovedProjectionInspectionBatch:
            case ProjectionCase::ProgramWrapperReplacement: {
                if constexpr (!NativePayloadBindingsTest::template has_native_projection_validation_api<Execution>()) {
                    ADD_FAILURE() << "SDK lacks native projection validation against an identity-bound inspection batch";
                } else {
                    auto [pins, rows] = test.template projection_inputs<Execution>();
                    const std::array workloads{work.get()};
                    auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                    auto batch = projection.inspect();
                    if (scenario == ProjectionCase::ForeignInspectionBatch) {
                        auto [foreign_pins, foreign_rows] = test.template projection_inputs<Execution>();
                        auto foreign = Execution::prepare_native_payload_projection(
                            mesh, workloads, std::move(foreign_rows));
                        auto foreign_batch = foreign.inspect();
                        EXPECT_THROW(projection.validate(mesh, workloads, foreign_batch), std::runtime_error);
                        EXPECT_NO_THROW(projection.validate(mesh, workloads, batch));
                    } else if (scenario == ProjectionCase::MovedFromInspectionBatch) {
                        auto moved_batch = std::move(batch);
                        EXPECT_THROW(projection.validate(mesh, workloads, batch), std::runtime_error);
                        EXPECT_NO_THROW(projection.validate(mesh, workloads, moved_batch));
                    } else if (scenario == ProjectionCase::ProgramWrapperReplacement) {
                        const auto* original_workload_owner = &work->impl();
                        auto& programs = work->get_programs();
                        {
                            // Keep the old node allocated while creating its
                            // replacement, then destroy its Program wrapper.
                            // A row that retained Program* now points at freed
                            // storage, while the actual workload still lives.
                            auto original = programs.extract(programs.begin());
                            Program replacement(std::make_shared<detail::ProgramImpl>(*test.context_id));
                            work->add_program(original.key(), std::move(replacement));
                            ASSERT_NE(&programs.begin()->second, &original.mapped());
                        }
                        EXPECT_EQ(&work->impl(), original_workload_owner);
                        EXPECT_THROW(projection.validate(mesh, workloads, batch), std::runtime_error);
                    } else {
                        auto moved_projection = std::move(projection);
                        EXPECT_NO_THROW(moved_projection.validate(mesh, workloads, batch));
                        EXPECT_THROW(projection.validate(mesh, workloads, batch), std::runtime_error);
                        std::weak_ptr<distributed::MeshBuffer> original_allocation = allocation;
                        {
                            auto sole_batch_owner = std::move(batch);
                            pins.clear();
                            allocation.reset();
                            EXPECT_FALSE(original_allocation.expired());
                            EXPECT_NO_THROW(moved_projection.validate(mesh, workloads, sole_batch_owner));
                            EXPECT_FALSE(original_allocation.expired());
                        }
                        EXPECT_TRUE(original_allocation.expired());
                    }
                    if (allocation) {
                        EXPECT_THROW(allocation->deallocate(), std::runtime_error);
                    }
                }
                break;
            }
            case ProjectionCase::EmptyWindowInventory: {
                test.make_workload(
                    TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT, CoreRangeSet(CoreRange({0, 0}, {1, 0})), false);
                const auto* native = dynamic_cast<const NativeElfKernel*>(test.kernel.get());
                ASSERT_NE(native, nullptr);
                ASSERT_EQ(native->native_images().images.size(), 1u);
                ASSERT_TRUE(native->native_images().images.front().noc_windows().empty());
                const std::array workloads{work.get()};
                std::vector<typename Execution::NativePayloadRequest> rows;
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                auto batch = projection.inspect();
                EXPECT_NO_THROW(allocation->deallocate());
                test.template expect_projection_boot_only_failure<Execution>(
                    std::move(projection), std::move(batch), workloads);
                break;
            }
        }
    }
}

#define NATIVE_PROJECTION_TEST(name, scenario) \
    TEST_F(NativePayloadBindingsTest, name) { \
        exercise_projection_case<detail::ProgramExecution>(*this, ProjectionCase::scenario); \
    }
NATIVE_PROJECTION_TEST(NativeProjectionAcceptsMultipleNativeKernelsOfOneCoreType, MultipleKernels)
NATIVE_PROJECTION_TEST(NativeProjectionRejectsOriginalInventoryMutationBeforeBoot, InventoryMutation)
NATIVE_PROJECTION_TEST(NativeProjectionUsesCanonicalProgramImplAfterWrapperDestruction, ProgramWrapperLifetime)
NATIVE_PROJECTION_TEST(NativeProjectionAcceptsRuntimeEndpointRemoteHome, RuntimeEndpointRemoteHome)
NATIVE_PROJECTION_TEST(NativeProjectionRejectsIssuerLocalRemoteHome, IssuerLocalRemoteHome)
NATIVE_PROJECTION_TEST(NativeProjectionRejectsStalePinBeforeBoot, StalePin)
NATIVE_PROJECTION_TEST(NativeProjectionRejectsChangedTupleAndAbiWindowBeforeBoot, ChangedTupleAndWindow)
NATIVE_PROJECTION_TEST(NativeProjectionAndInspectionBatchAreOpaqueIdentityBoundValues, OpaqueIdentity)
NATIVE_PROJECTION_TEST(NativeProjectionRejectsForeignInspectionBatch, ForeignInspectionBatch)
NATIVE_PROJECTION_TEST(NativeProjectionRejectsMovedFromInspectionBatch, MovedFromInspectionBatch)
NATIVE_PROJECTION_TEST(NativeProjectionRetainsInspectionIdentityAcrossProjectionMove, MovedProjectionInspectionBatch)
NATIVE_PROJECTION_TEST(NativeProjectionRejectsReplacedProgramAfterOriginalWrapperDestruction, ProgramWrapperReplacement)
NATIVE_PROJECTION_TEST(NativeProjectionAcceptsEmptyRequestsForZeroWindowInventory, EmptyWindowInventory)
#undef NATIVE_PROJECTION_TEST

enum class OuterPreparationCase : uint8_t {
    ZeroPermanentPins,
    OuterLockOrderedLifetime,
    NestedBorrowAndCrossThreadExclusion,
    MoveOwnershipTransfer,
    IssueTupleValidation,
};

struct TrackingPreparationLock {
    std::mutex mutex;
    bool locked = false;
    size_t lock_count = 0;
    size_t unlock_count = 0;
    std::weak_ptr<distributed::MeshBuffer> watched_allocation;
    bool alive_at_last_unlock = false;

    void lock() {
        mutex.lock();
        locked = true;
        ++lock_count;
    }
    void unlock() noexcept {
        alive_at_last_unlock = !watched_allocation.expired();
        locked = false;
        ++unlock_count;
        mutex.unlock();
    }
};

template <class Execution>
void exercise_outer_preparation_case(NativePayloadBindingsTest& test, OuterPreparationCase scenario) {
    if constexpr (!NativePayloadBindingsTest::template has_outer_preparation_api<Execution>()) {
        ADD_FAILURE() << "SDK lacks outer preparation inspection scope and CPU issue tuple validation";
        return;
    } else {
        auto& mesh = *test.mesh;
        auto& work = test.work;
        auto& allocation = test.allocation;
        const std::array workloads{work.get()};

        const auto payload_abi_offset = [&]() -> uint32_t {
            const auto* native = dynamic_cast<const NativeElfKernel*>(test.kernel.get());
            EXPECT_NE(native, nullptr);
            return native->native_images().images.front().noc_windows().front().abi_word_offset;
        };

        const auto install_runtime_tuples = [&](bool remote_home = false) {
            const uint32_t offset = payload_abi_offset();
            for (const CoreCoord issuer : test.kernel->logical_cores()) {
                const CoreCoord home = remote_home ? CoreCoord{1 - issuer.x, 0} : issuer;
                const auto tuple0 = test.arguments({0, 0}, home);
                const auto tuple1 = test.arguments({0, 1}, home);
                ASSERT_EQ(tuple0, tuple1);
                std::vector<uint32_t> words(offset + 3, 0xdeadbeefu);
                words[offset + 0] = tuple0[0];
                words[offset + 1] = tuple0[1];
                words[offset + 2] = tuple0[2];
                test.kernel->set_runtime_args(issuer, words);
            }
        };

        switch (scenario) {
            case OuterPreparationCase::ZeroPermanentPins: {
                std::weak_ptr<distributed::MeshBuffer> original_allocation = allocation;
                {
                    auto [candidate_pins, candidate_rows] = test.template projection_inputs<Execution>();
                    auto candidate =
                        Execution::prepare_native_payload_projection(mesh, workloads, std::move(candidate_rows));
                    auto candidate_batch = candidate.inspect();
                    test.template expect_projection_boot_only_failure<Execution>(
                        std::move(candidate), std::move(candidate_batch), workloads);
                }
                auto [pins, rows] = test.template projection_inputs<Execution>();
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                {
                    auto batch = projection.inspect();
                    (void)batch;
                }
                pins.clear();
                allocation.reset();
                EXPECT_TRUE(original_allocation.expired());
                detail::ProgramPreparation preparation;
                TrackingPreparationLock lock;
                EXPECT_THROW(
                    {
                        auto failed = projection.prepare(preparation, lock);
                        (void)failed;
                    },
                    std::runtime_error);
                EXPECT_FALSE(preparation.occupied());
                EXPECT_FALSE(lock.locked);
                break;
            }
            case OuterPreparationCase::OuterLockOrderedLifetime: {
                auto [pins, rows] = test.template projection_inputs<Execution>();
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                install_runtime_tuples();
                detail::ProgramPreparation preparation;
                TrackingPreparationLock lock;
                lock.watched_allocation = allocation;
                {
                    auto outer = projection.prepare(preparation, lock);
                    EXPECT_TRUE(outer.owns_inspection_batch());
                    EXPECT_TRUE(preparation.occupied());
                    EXPECT_FALSE(lock.locked);
                    pins.clear();
                    allocation.reset();
                    EXPECT_FALSE(lock.watched_allocation.expired());
                    EXPECT_NO_THROW(projection.validate_active_issue());
                    lock.alive_at_last_unlock = false;
                }
                EXPECT_TRUE(lock.alive_at_last_unlock)
                    << "Final inspection batch owner must be destroyed strictly after releasing admission lock";
                EXPECT_TRUE(lock.watched_allocation.expired());
                EXPECT_FALSE(preparation.occupied());
                EXPECT_FALSE(lock.locked);
                break;
            }
            case OuterPreparationCase::NestedBorrowAndCrossThreadExclusion: {
                auto [pins, rows] = test.template projection_inputs<Execution>(true, false);
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                install_runtime_tuples(true);
                detail::ProgramPreparation preparation;
                TrackingPreparationLock lock;
                lock.watched_allocation = allocation;
                {
                    auto outer = projection.prepare(preparation, lock);
                    EXPECT_TRUE(outer.owns_inspection_batch());
                    pins.clear();
                    allocation.reset();
                    ASSERT_FALSE(lock.watched_allocation.expired());
                    {
                        auto nested = projection.prepare(preparation, lock);
                        EXPECT_FALSE(nested.owns_inspection_batch());
                        EXPECT_NO_THROW(projection.validate_active_issue());

                        bool rejected_other_thread = false;
                        std::thread contender([&] {
                            try {
                                auto illegal = projection.prepare(preparation, lock);
                                (void)illegal;
                            } catch (const std::exception&) {
                                rejected_other_thread = true;
                            }
                        });
                        contender.join();
                        EXPECT_TRUE(rejected_other_thread);
                    }
                    EXPECT_TRUE(preparation.occupied());
                    EXPECT_FALSE(lock.watched_allocation.expired());
                    EXPECT_NO_THROW(projection.validate_active_issue());
                    lock.alive_at_last_unlock = false;
                }
                EXPECT_TRUE(lock.alive_at_last_unlock);
                EXPECT_TRUE(lock.watched_allocation.expired());
                EXPECT_FALSE(preparation.occupied());
                break;
            }
            case OuterPreparationCase::MoveOwnershipTransfer: {
                auto [pins, rows] = test.template projection_inputs<Execution>();
                auto projection = Execution::prepare_native_payload_projection(mesh, workloads, std::move(rows));
                install_runtime_tuples();
                detail::ProgramPreparation preparation;
                TrackingPreparationLock lock;
                lock.watched_allocation = allocation;
                {
                    std::optional<typename Execution::NativePayloadProjection::Scope> outer(
                        projection.prepare(preparation, lock));
                    ASSERT_TRUE(outer->owns_inspection_batch());
                    pins.clear();
                    allocation.reset();
                    auto moved = std::move(*outer);
                    EXPECT_FALSE(outer->owns_inspection_batch());
                    EXPECT_TRUE(moved.owns_inspection_batch());
                    outer.reset();
                    EXPECT_TRUE(preparation.occupied());
                    EXPECT_FALSE(lock.watched_allocation.expired());
                    EXPECT_NO_THROW(projection.validate_active_issue());
                    lock.alive_at_last_unlock = false;
                }
                EXPECT_TRUE(lock.alive_at_last_unlock);
                EXPECT_TRUE(lock.watched_allocation.expired());
                EXPECT_FALSE(preparation.occupied());
                break;
            }
            case OuterPreparationCase::IssueTupleValidation: {
                {
                    auto [truncated_pins, truncated_rows] = test.template projection_inputs<Execution>();
                    auto truncated_projection =
                        Execution::prepare_native_payload_projection(mesh, workloads, std::move(truncated_rows));
                    detail::ProgramPreparation truncated_prep;
                    TrackingPreparationLock truncated_lock;

                    EXPECT_THROW(truncated_projection.validate_active_issue(), std::runtime_error);
                    auto outer = truncated_projection.prepare(truncated_prep, truncated_lock);
                    truncated_pins.clear();
                    EXPECT_THROW(truncated_projection.validate_active_issue(), std::runtime_error);

                    const uint32_t offset = payload_abi_offset();
                    for (const CoreCoord issuer : test.kernel->logical_cores()) {
                        std::vector<uint32_t> truncated(offset + 2, 0xdeadbeefu);
                        test.kernel->set_runtime_args(issuer, truncated);
                    }
                    EXPECT_THROW(truncated_projection.validate_active_issue(), std::runtime_error);
                }

                test.make_workload(TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT);
                const std::array fresh_workloads{work.get()};
                auto [pins, rows] = test.template projection_inputs<Execution>();
                auto projection =
                    Execution::prepare_native_payload_projection(mesh, fresh_workloads, std::move(rows));
                detail::ProgramPreparation preparation;
                TrackingPreparationLock lock;
                {
                    auto outer = projection.prepare(preparation, lock);
                    pins.clear();

                    install_runtime_tuples();
                    EXPECT_NO_THROW(projection.validate_active_issue());

                    auto batch = projection.inspect();
                    EXPECT_NO_THROW(projection.validate_issue(batch));
                    {
                        auto [foreign_pins, foreign_rows] = test.template projection_inputs<Execution>();
                        auto foreign = Execution::prepare_native_payload_projection(
                            mesh, fresh_workloads, std::move(foreign_rows));
                        auto foreign_batch = foreign.inspect();
                        EXPECT_THROW(projection.validate_issue(foreign_batch), std::runtime_error);
                    }

                    const uint32_t offset = payload_abi_offset();
                    auto& mutated = test.kernel->runtime_args(CoreCoord{0, 0});
                    ASSERT_GE(mutated.size(), offset + 3u);
                    mutated[offset + 2] += 64;
                    EXPECT_THROW(projection.validate_active_issue(), std::runtime_error);
                    EXPECT_THROW(projection.validate_issue(batch), std::runtime_error);

                    install_runtime_tuples();
                    EXPECT_NO_THROW(projection.validate_active_issue());

                    ASSERT_TRUE(mesh.close());
                    EXPECT_THROW(projection.validate_active_issue(), std::runtime_error);
                    EXPECT_THROW(projection.validate_issue(batch), std::runtime_error);
                }
                break;
            }
        }
    }
}

#define OUTER_PREPARATION_TEST(name, scenario) \
    TEST_F(NativePayloadBindingsTest, name) { \
        exercise_outer_preparation_case<detail::ProgramExecution>(*this, OuterPreparationCase::scenario); \
    }
OUTER_PREPARATION_TEST(OuterPreparationProjectionRetainsZeroPermanentStrongPins, ZeroPermanentPins)
OUTER_PREPARATION_TEST(OuterPreparationAcquiresOutsideLockAndReleasesAfterUnlock, OuterLockOrderedLifetime)
OUTER_PREPARATION_TEST(OuterPreparationNestedScopeBorrowsWithoutReplacingOrReleasingEarly, NestedBorrowAndCrossThreadExclusion)
OUTER_PREPARATION_TEST(OuterPreparationMoveTransfersInspectionBatchOwnership, MoveOwnershipTransfer)
OUTER_PREPARATION_TEST(OuterPreparationIssueValidatorVerifiesActiveBatchAndRuntimeTuple, IssueTupleValidation)
#undef OUTER_PREPARATION_TEST

#define L1_PIN_VIEW_TEST(name, scenario) \
    TEST_F(NativePayloadBindingsTest, name) { exercise_pin_view<AllocatorImpl::L1AllocationPin>(PinViewCase::scenario); }
L1_PIN_VIEW_TEST(L1PinViewIsAllocatorIssuedAndCannotBeCallerMinted, IssuedContract)
L1_PIN_VIEW_TEST(L1PinViewDoesNotRetainOriginalAllocationAfterLastPin, NonOwning)
L1_PIN_VIEW_TEST(L1PinViewKeepsOriginalIdentityAcrossPinMoves, MoveIdentity)
L1_PIN_VIEW_TEST(L1PinViewLastPinReleaseInvalidatesAllCopiedViews, LastPin)
L1_PIN_VIEW_TEST(L1PinViewAllocatorWithdrawalInvalidatesViewWhilePinStillExists, Withdrawal)
L1_PIN_VIEW_TEST(L1PinViewScopedInspectionRetainsExactPinUntilScopeExit, ScopedInspection)
#undef L1_PIN_VIEW_TEST

#define PAYLOAD_BINDING_TEST(name, scenario) \
    TEST_F(NativePayloadBindingsTest, name) { exercise<detail::ProgramExecution>(Case::scenario); }
PAYLOAD_BINDING_TEST(HostPreparationNeedsNeitherBootNorFinalRuntimeArgumentsAndRetainsOriginalPins, HostPreparation)
PAYLOAD_BINDING_TEST(BatchIsOpaqueMoveOnlyAndCannotBeCallerMinted, BatchContract)
PAYLOAD_BINDING_TEST(RejectsMissingActualChipIssuerWindowCoverage, MissingCoverage)
PAYLOAD_BINDING_TEST(RejectsDuplicateActualChipIssuerWindowCoverage, DuplicateCoverage)
PAYLOAD_BINDING_TEST(RejectsForeignProgramOwner, ForeignProgram)
PAYLOAD_BINDING_TEST(RejectsCopiedImageInForeignKernelOwner, ForeignKernel)
PAYLOAD_BINDING_TEST(RejectsRoleAbsentFromOriginalKernelImage, WrongRole)
PAYLOAD_BINDING_TEST(RejectsWindowAbsentFromOriginalKernelImage, WrongWindow)
PAYLOAD_BINDING_TEST(RejectsCoordinateOutsideOriginalPlacement, WrongPlacement)
PAYLOAD_BINDING_TEST(RejectsIssuerOutsideOriginalKernel, WrongIssuer)
PAYLOAD_BINDING_TEST(RejectsPinFromAnotherActualDevice, WrongDevice)
PAYLOAD_BINDING_TEST(RejectsTupleEndpointDifferentFromOriginalPinHome, WrongEndpoint)
PAYLOAD_BINDING_TEST(RejectsRelativeWindowOutsideExactLogicalChild, ChildBounds)
PAYLOAD_BINDING_TEST(RejectsBaseThatViolatesOriginalWindowAlignment, BaseAlignment)
PAYLOAD_BINDING_TEST(IssuerLocalWindowUsesOriginalIssuerAndCannotAdoptTupleHome, IssuerLocal)
PAYLOAD_BINDING_TEST(IssuerLocalWindowAcceptsAnotherTupleEndpointWithoutChangingItsOriginalHome, IssuerLocalTuple)
PAYLOAD_BINDING_TEST(AcquireRequiresActualBootAndConsumesBatchOnFailure, MissingBootConsumesBatch)
PAYLOAD_BINDING_TEST(AcquireRevalidatesOriginalProgramBeforeBoot, ProgramChanged)
PAYLOAD_BINDING_TEST(AcquireRevalidatesCompleteWorkloadBeforeBoot, WorkloadChanged)
#undef PAYLOAD_BINDING_TEST

}  // namespace
}  // namespace tt::tt_metal
