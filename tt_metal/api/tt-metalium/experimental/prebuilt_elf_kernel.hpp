// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/kernel_types.hpp>

namespace tt::tt_metal {
class IDevice;
class Program;
}  // namespace tt::tt_metal

namespace tt::tt_metal::experimental {

enum class TensixKernelRole : uint8_t {
    Brisc = 0,
    Ncrisc = 1,
    Trisc0 = 2,
    Trisc1 = 3,
    Trisc2 = 4,
};

KernelHandle CreateKernelFromElf(
    Program& program,
    const CoreRangeSet& cores,
    std::span<const std::byte> elf_bytes,
    const DataMovementConfig& config);

KernelHandle CreateKernelFromElf(
    Program& program,
    const CoreRangeSet& cores,
    std::span<const std::byte> trisc0_elf,
    std::span<const std::byte> trisc1_elf,
    std::span<const std::byte> trisc2_elf,
    const ComputeConfig& config);

KernelHandle CreateKernelFromElf(
    Program& program,
    const CoreRangeSet& cores,
    uint32_t trisc_index,
    std::span<const std::byte> trisc_elf,
    const ComputeConfig& config);

KernelHandle CreateKernelFromElf(
    Program& program,
    const CoreRangeSet& cores,
    std::span<const std::byte> erisc_elf,
    const EthernetConfig& config);

void PrepareNativeProgram(Program& program, IDevice& device);

std::array<std::vector<std::byte>, 5> GetLoadedTensixFirmware(IDevice& device);

}  // namespace tt::tt_metal::experimental
