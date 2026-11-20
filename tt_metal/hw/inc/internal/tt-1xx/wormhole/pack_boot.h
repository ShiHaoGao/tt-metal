// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "hostdev/tensix_boot_state_contract.h"

namespace wormhole::pack_boot {

// Group D of daisychain 7 exposes the actual MOP and coprocessor busy
// signals, independent of the PCBuf override setting.
inline constexpr uint32_t threadSelector(unsigned thread) { return (1u << 29) | (7u << 16) | (19u + 2u * thread); }
inline constexpr bool threadIdle(uint32_t groupD) { return (groupD & ((1u << 25) | (1u << 26))) == 0; }

inline constexpr bool threadParked(uint32_t groupD) {
    constexpr uint32_t required = (1u << 23) | (1u << 31);  // FIFO empty, TRISC blocked on its read.
    return (groupD & (required | (1u << 24))) == required && threadIdle(groupD);
}

// Wormhole's empty FIFO override returns only an 8-bit value. A spurious
// response can therefore never be mistaken for a coordinator-issued token.
inline constexpr uint32_t peerInitToken = 0x101;
inline constexpr uint32_t packToken = 0x102;
inline constexpr uint32_t releaseToken = 0x103;

// TDMA-RISC STATUS: bit 0 is mover busy, bit 3 is command queue empty and
// bit 5 indicates both parameter credits have been returned.
inline constexpr bool tdmaIdle(uint32_t status) { return (status & 0x29u) == 0x28u; }
inline constexpr uint32_t packerResetMask = 0xfu << 2;

// Firmware first observes each physical park. At release it also re-reads the
// exact committed line counts: two drain observations per TRISC (seq 2,4)
// and one completed/parked Pack observation. READY is still zero here.
template <typename Invalidate>
inline bool released(const volatile tt_tensix_boot_state_region& region, uint64_t generation, Invalidate invalidate) {
    namespace wire = tt::tensix_boot_state::wire;
    if (!generation || wire::read_boot_generation(region, invalidate) != generation ||
        region.control.ready_flag != 0 || region.control.cmd_seq != 8) return false;
    uint32_t command;
    uint64_t command_generation;
    if (!wire::try_read_command(region.control, command, command_generation, invalidate) ||
        command != TT_TENSIX_BOOT_CMD_RELEASE || command_generation != generation) return false;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 0
#endif
    for (const volatile auto& line : region.trisc_drain_ack) {
        const auto ack = wire::read_peer_ack(line, invalidate);
        if (line.seq != 4 || ack.generation != generation || ack.phase != TT_TENSIX_BOOT_DRAIN_PHASE_AFTER_INIT ||
            !ack.drained || !ack.parked) return false;
    }
    const auto pack = wire::read_pack_ack(region.trisc2_pack_ack, invalidate);
    return region.trisc2_pack_ack.seq == 2 && pack.generation == generation && pack.completed && pack.parked &&
           wire::read_boot_generation(region, invalidate) == generation;
}
}  // namespace wormhole::pack_boot
