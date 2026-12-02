// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/prebuilt_elf_kernel.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <tt-metalium/program.hpp>
#include <tt_stl/assert.hpp>

#include "common/stable_hash.hpp"
#include "impl/context/context_types.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build_env_manager.hpp"
#include "llrt/llrt.hpp"
#include "llrt/tt_memory.h"

namespace tt::tt_metal {

namespace {

std::vector<std::byte> copy_elf_bytes(std::span<const std::byte> bytes, std::string_view role_name) {
    TT_FATAL(!bytes.empty(), "Prebuilt ELF image for {} must not be empty", role_name);
    return {bytes.begin(), bytes.end()};
}

std::string digest_elf_images(const std::vector<std::vector<std::byte>>& images) {
    tt::StableHasher hasher;
    for (const auto& img : images) {
        hasher.update(static_cast<uint64_t>(img.size()));
        hasher.update(img.data(), img.size());
    }
    return fmt::format("{:016x}", hasher.digest());
}

class PrebuiltElfKernel final : public Kernel {
public:
    template <typename Cfg>
    PrebuiltElfKernel(
        ContextId context_id,
        HalProgrammableCoreType core_type,
        HalProcessorClassType proc_class,
        const CoreRangeSet& cores,
        std::vector<std::vector<std::byte>> elf_images,
        const Cfg& config,
        std::string_view label_prefix,
        std::optional<uint32_t> explicit_compute_proc_type = std::nullopt) :
        Kernel(
            context_id, core_type, proc_class, KernelSource::from_source(std::string(label_prefix)),
            cores, config.compile_args, config.defines, config.named_compile_args),
        config_(config),
        raw_elfs_(std::move(elf_images)),
        elf_digest_hex_(digest_elf_images(raw_elfs_)),
        explicit_compute_proc_type_(explicit_compute_proc_type) {
        this->set_full_name(fmt::format("{}_{}", label_prefix, elf_digest_hex_));
    }

    bool is_prebuilt_elf() const override { return true; }
    Config config() const override { return config_; }
    uint8_t expected_num_binaries() const override { return static_cast<uint8_t>(raw_elfs_.size()); }

    uint32_t get_kernel_processor_type(int index) const override {
        TT_ASSERT(0 <= index && index < expected_num_binaries(), "index out of bounds");
        if (const auto* dm = std::get_if<DataMovementConfig>(&config_)) {
            return static_cast<uint32_t>(enchantum::to_underlying(dm->processor));
        }
        if (const auto* eth = std::get_if<EthernetConfig>(&config_)) {
            return static_cast<uint32_t>(enchantum::to_underlying(eth->processor));
        }
        if (explicit_compute_proc_type_.has_value()) {
            TT_ASSERT(index == 0, "Single-TRISC PrebuiltElfKernel has only binary index 0");
            return *explicit_compute_proc_type_;
        }
        return static_cast<uint32_t>(index);
    }

    uint64_t prepare_prebuilt(IDevice* device) override {
        TT_FATAL(device != nullptr, "PrebuiltElfKernel preparation requires a device");
        auto& ctx = MetalContext::instance(extract_context_id(device));
        const uint64_t build_key = ctx.build_env_manager().get_device_build_env(device->build_id()).build_key();
        std::lock_guard<std::mutex> lock(binaries_mutex_);
        if (owned_memories_.contains(build_key)) {
            return build_key;
        }
        const auto& hal = ctx.hal();
        const uint32_t core_type_idx = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
        const uint32_t proc_class_idx = enchantum::to_underlying(this->get_kernel_processor_class());
        const auto* eth_cfg = std::get_if<EthernetConfig>(&config_);
        const bool relocate_active_eth_iram =
            eth_cfg != nullptr && eth_cfg->eth_mode != Eth::IDLE && ctx.rtoptions().get_erisc_iram_enabled();

        std::vector<std::unique_ptr<ll_api::memory>> memories;
        std::vector<const ll_api::memory*> ptrs;
        memories.reserve(raw_elfs_.size());
        ptrs.reserve(raw_elfs_.size());
        for (size_t i = 0; i < raw_elfs_.size(); ++i) {
            const uint32_t proc_type = this->get_kernel_processor_type(static_cast<int>(i));
            const auto load_type = hal.get_jit_build_config(core_type_idx, proc_class_idx, proc_type).memory_load;
            auto mem = std::make_unique<ll_api::memory>(
                raw_elfs_[i], load_type, fmt::format("{}:bin{}", this->kernel_full_name_, i));
            if (relocate_active_eth_iram) {
                mem->set_text_addr(hal.erisc_iram_relocate_dev_addr(static_cast<uint64_t>(mem->get_text_addr())));
                std::function<void(uint64_t&)> cb = [&hal](uint64_t& addr) { addr = hal.erisc_iram_relocate_dev_addr(addr); };
                mem->update_spans(cb);
            }
            ptrs.push_back(mem.get());
            memories.push_back(std::move(mem));
        }
        owned_memories_.emplace(build_key, std::move(memories));
        this->set_binaries(build_key, std::move(ptrs));
        return build_key;
    }

    bool configure(
        IDevice* device, const CoreCoord& logical_core, uint32_t base_address, const uint32_t offsets[]) const override {
        TT_FATAL(is_on_logical_core(logical_core), "Cannot configure kernel not on core {}", logical_core.str());
        auto& ctx = MetalContext::instance(extract_context_id(device));
        auto& env = MetalEnvAccessor(ctx.get_env()).impl();
        const uint64_t build_key = ctx.build_env_manager().get_device_build_env(device->build_id()).build_key();
        const auto& bins = this->binaries(build_key);
        const ChipId device_id = device->id();
        if (const auto* dm = std::get_if<DataMovementConfig>(&config_)) {
            const CoreCoord worker = device->worker_core_from_logical_core(logical_core);
            llrt::write_binary_to_address(env, *bins[0], device_id, worker, base_address + offsets[enchantum::to_underlying(dm->processor)]);
            return true;
        }
        if (std::holds_alternative<ComputeConfig>(config_)) {
            const CoreCoord worker = device->worker_core_from_logical_core(logical_core);
            const auto dm_count = ctx.hal().get_processor_types_count(HalProgrammableCoreType::TENSIX, 0);
            if (explicit_compute_proc_type_.has_value()) {
                llrt::write_binary_to_address(
                    env, *bins[0], device_id, worker, base_address + offsets[dm_count + *explicit_compute_proc_type_]);
                return true;
            }
            for (int t = 0; t < 3; ++t) {
                llrt::write_binary_to_address(env, *bins[t], device_id, worker, base_address + offsets[dm_count + t]);
            }
            return true;
        }
        const auto& eth = std::get<EthernetConfig>(config_);
        const auto& hal = ctx.hal();
        const CoreCoord eth_core = device->ethernet_core_from_logical_core(logical_core);
        if (hal.get_core_kernel_stored_in_config_buffer(this->get_kernel_programmable_core_type())) {
            const uint32_t idx = hal.get_processor_index(
                this->get_kernel_programmable_core_type(), HalProcessorClassType::DM, enchantum::to_underlying(eth.processor));
            llrt::write_binary_to_address(env, *bins[0], device_id, eth_core, base_address + offsets[idx]);
        } else {
            llrt::test_load_write_read_risc_binary(
                env, *bins[0], device_id, eth_core,
                hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type()),
                enchantum::to_underlying(HalProcessorClassType::DM),
                static_cast<int>(enchantum::to_underlying(eth.processor)));
        }
        return true;
    }

    void generate_binaries(IDevice*, JitBuildOptions&) const override {
        throw std::logic_error("PrebuiltElfKernel does not support JIT compilation");
    }
    void read_binaries(IDevice*, const std::string&) override {
        throw std::logic_error("PrebuiltElfKernel does not support disk binary reading");
    }
    std::string_view get_compiler_opt_level() const override {
        if (const auto* dm = std::get_if<DataMovementConfig>(&config_)) { return enchantum::to_string(dm->opt_level); }
        if (const auto* eth = std::get_if<EthernetConfig>(&config_)) { return enchantum::to_string(eth->opt_level); }
        return enchantum::to_string(std::get<ComputeConfig>(config_).opt_level);
    }
    std::string_view get_linker_opt_level() const override { return this->get_compiler_opt_level(); }

private:
    std::string config_hash() const override {
        if (const auto* dm = std::get_if<DataMovementConfig>(&config_)) {
            return fmt::format("prebuilt_dm_{}_{}_{}_{}", enchantum::to_string(dm->processor),
                               enchantum::to_string(dm->noc), enchantum::to_string(dm->noc_mode), elf_digest_hex_);
        }
        if (const auto* eth = std::get_if<EthernetConfig>(&config_)) {
            return fmt::format("prebuilt_eth_{}_{}_{}_{}_{}", enchantum::to_string(eth->eth_mode),
                               enchantum::to_string(eth->processor), enchantum::to_string(eth->noc),
                               enchantum::to_string(eth->noc_mode), elf_digest_hex_);
        }
        if (explicit_compute_proc_type_.has_value()) {
            return fmt::format("prebuilt_compute_trisc{}_{}", *explicit_compute_proc_type_, elf_digest_hex_);
        }
        return fmt::format("prebuilt_compute_{}", elf_digest_hex_);
    }

    Config config_;
    std::vector<std::vector<std::byte>> raw_elfs_;
    std::string elf_digest_hex_;
    std::optional<uint32_t> explicit_compute_proc_type_;
    mutable std::mutex binaries_mutex_;
    std::unordered_map<uint64_t, std::vector<std::unique_ptr<ll_api::memory>>> owned_memories_;
};

}  // namespace

namespace experimental {

KernelHandle CreateKernelFromElf(
    Program& program, const CoreRangeSet& cores, std::span<const std::byte> elf_bytes, const DataMovementConfig& config) {
    TT_FATAL(!cores.empty(), "CreateKernelFromElf requires a non-empty CoreRangeSet");
    TT_FATAL(
        config.processor == DataMovementProcessor::RISCV_0 || config.processor == DataMovementProcessor::RISCV_1,
        "Prebuilt DataMovement kernel supports only RISCV_0 (BRISC) or RISCV_1 (NCRISC)");
    std::vector<std::vector<std::byte>> images{copy_elf_bytes(elf_bytes, enchantum::to_string(config.processor))};
    auto label = fmt::format("prebuilt_dm_{}", enchantum::to_string(config.processor));
    auto kernel = std::make_shared<PrebuiltElfKernel>(
        program.impl().get_context_id(), HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM,
        cores, std::move(images), config, label);
    return program.impl().add_kernel(kernel, HalProgrammableCoreType::TENSIX);
}

KernelHandle CreateKernelFromElf(
    Program& program,
    const CoreRangeSet& cores,
    std::span<const std::byte> trisc0_elf,
    std::span<const std::byte> trisc1_elf,
    std::span<const std::byte> trisc2_elf,
    const ComputeConfig& config) {
    TT_FATAL(!cores.empty(), "CreateKernelFromElf requires a non-empty CoreRangeSet");
    std::vector<std::vector<std::byte>> images{
        copy_elf_bytes(trisc0_elf, "TRISC0"),
        copy_elf_bytes(trisc1_elf, "TRISC1"),
        copy_elf_bytes(trisc2_elf, "TRISC2"),
    };
    auto kernel = std::make_shared<PrebuiltElfKernel>(
        program.impl().get_context_id(), HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE,
        cores, std::move(images), config, "prebuilt_compute");
    return program.impl().add_kernel(kernel, HalProgrammableCoreType::TENSIX);
}

KernelHandle CreateKernelFromElf(
    Program& program,
    const CoreRangeSet& cores,
    uint32_t trisc_index,
    std::span<const std::byte> trisc_elf,
    const ComputeConfig& config) {
    TT_FATAL(!cores.empty(), "CreateKernelFromElf requires a non-empty CoreRangeSet");
    TT_FATAL(trisc_index < 3, "Prebuilt compute role index {} out of range (expected 0..2)", trisc_index);
    std::vector<std::vector<std::byte>> images{
        copy_elf_bytes(trisc_elf, fmt::format("TRISC{}", trisc_index)),
    };
    auto label = fmt::format("prebuilt_compute_trisc{}", trisc_index);
    auto kernel = std::make_shared<PrebuiltElfKernel>(
        program.impl().get_context_id(), HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE,
        cores, std::move(images), config, label, trisc_index);
    return program.impl().add_kernel(kernel, HalProgrammableCoreType::TENSIX);
}

KernelHandle CreateKernelFromElf(
    Program& program, const CoreRangeSet& cores, std::span<const std::byte> erisc_elf, const EthernetConfig& config) {
    TT_FATAL(!cores.empty(), "CreateKernelFromElf requires a non-empty CoreRangeSet");
    TT_FATAL(
        config.processor == DataMovementProcessor::RISCV_0 || config.processor == DataMovementProcessor::RISCV_1,
        "Prebuilt Ethernet kernel supports only RISCV_0 or RISCV_1");
    const HalProgrammableCoreType eth_core_type =
        config.eth_mode == Eth::IDLE ? HalProgrammableCoreType::IDLE_ETH : HalProgrammableCoreType::ACTIVE_ETH;
    const ContextId context_id = program.impl().get_context_id();
    const auto& hal = MetalContext::instance(context_id).hal();
    TT_FATAL(
        static_cast<uint32_t>(enchantum::to_underlying(config.processor)) < hal.get_num_risc_processors(eth_core_type),
        "Prebuilt Ethernet kernel processor out of range for core type");
    std::vector<std::vector<std::byte>> images{copy_elf_bytes(erisc_elf, "ERISC")};
    auto label = fmt::format("prebuilt_eth_{}_{}", enchantum::to_string(config.eth_mode), enchantum::to_string(config.processor));
    auto kernel = std::make_shared<PrebuiltElfKernel>(
        context_id, eth_core_type, HalProcessorClassType::DM, cores, std::move(images), config, label);
    return program.impl().add_kernel(kernel, eth_core_type);
}

void PrepareNativeProgram(Program& program, IDevice& device) { program.impl().prepare_native(&device); }

std::array<std::vector<std::byte>, 5> GetLoadedTensixFirmware(IDevice& device) {
    return MetalContext::instance(extract_context_id(&device)).get_loaded_tensix_firmware(device.build_id());
}

}  // namespace experimental

}  // namespace tt::tt_metal
