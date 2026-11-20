// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "hostdev/tensix_boot_state_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

// Each receipt owns a disjoint 32-byte line. Blackhole peers commit their own
// lines. On Wormhole BRISC commits each peer's report only after observing
// that peer's actual empty PCBuf park and coprocessor idle in hardware.
typedef struct __attribute__((aligned(TT_TENSIX_BOOT_STATE_ALIGNMENT))) tt_tensix_boot_control_line {
    uint32_t abi_version;
    uint32_t boot_generation_lo;
    uint32_t boot_generation_hi;
    uint32_t cmd_seq;
    uint32_t cmd_code;
    uint32_t cmd_generation_lo;
    uint32_t cmd_generation_hi;
    uint32_t ready_flag;
} tt_tensix_boot_control_line;

typedef struct __attribute__((aligned(TT_TENSIX_BOOT_STATE_ALIGNMENT))) tt_tensix_boot_peer_ack_line {
    uint32_t seq;
    uint32_t generation_lo;
    uint32_t generation_hi;
    uint8_t phase;
    uint8_t drained;
    uint8_t parked;
    uint8_t reserved0;
    uint32_t reserved1[4];
} tt_tensix_boot_peer_ack_line;

typedef struct __attribute__((aligned(TT_TENSIX_BOOT_STATE_ALIGNMENT))) tt_tensix_boot_pack_ack_line {
    uint32_t seq;
    uint32_t generation_lo;
    uint32_t generation_hi;
    uint8_t completed;
    uint8_t parked;
    uint8_t reserved0[2];
    uint32_t reserved1[4];
} tt_tensix_boot_pack_ack_line;

typedef struct __attribute__((aligned(TT_TENSIX_BOOT_STATE_ALIGNMENT))) tt_tensix_boot_state_region {
    tt_tensix_boot_control_line control;
    tt_tensix_boot_peer_ack_line trisc_drain_ack[3];
    tt_tensix_boot_pack_ack_line trisc2_pack_ack;
} tt_tensix_boot_state_region;

#ifdef __cplusplus
}  // extern "C"
#endif

#if defined(__cplusplus)
static_assert(sizeof(tt_tensix_boot_control_line) == 32, "Tensix boot control line size changed");
static_assert(sizeof(tt_tensix_boot_peer_ack_line) == 32, "Tensix boot peer ack line size changed");
static_assert(sizeof(tt_tensix_boot_pack_ack_line) == 32, "Tensix boot pack ack line size changed");
static_assert(sizeof(tt_tensix_boot_state_region) == TT_TENSIX_BOOT_STATE_L1_BYTES, "Tensix boot region size changed");
static_assert(alignof(tt_tensix_boot_state_region) == TT_TENSIX_BOOT_STATE_ALIGNMENT, "Tensix boot alignment changed");
static_assert(offsetof(tt_tensix_boot_state_region, control) == 0, "Tensix boot control offset changed");
static_assert(offsetof(tt_tensix_boot_state_region, trisc_drain_ack) == 32, "Tensix boot peer ack offset changed");
static_assert(offsetof(tt_tensix_boot_state_region, trisc2_pack_ack) == 128, "Tensix boot pack ack offset changed");

namespace tt::tensix_boot_state::wire {

struct PeerAckWire final {
    uint64_t generation = 0;
    uint8_t phase = TT_TENSIX_BOOT_DRAIN_PHASE_NONE;
    bool drained = false;
    bool parked = false;
};

struct PackAckWire final {
    uint64_t generation = 0;
    bool completed = false;
    bool parked = false;
};

// Receive an immutable host snapshot of the worker's terminal boot mailbox.
// The host transport must also receive the same bytes twice while the boot
// owner is retained. This proves reset completion, never Source payload.
inline bool completed_reset(const tt_tensix_boot_state_region& region, uint64_t generation) {
    const auto same_generation = [generation](uint32_t lo, uint32_t hi) {
        return (uint64_t(hi) << 32 | lo) == generation;
    };
    const auto committed = [](uint32_t seq) { return seq != 0 && (seq & 1u) == 0; };
    const auto& control = region.control;
    if (generation == 0 || control.abi_version != TT_TENSIX_BOOT_STATE_ABI_VERSION ||
        !same_generation(control.boot_generation_lo, control.boot_generation_hi) ||
        !committed(control.cmd_seq) || control.cmd_code != TT_TENSIX_BOOT_CMD_RELEASE ||
        !same_generation(control.cmd_generation_lo, control.cmd_generation_hi) || control.ready_flag != 1)
        return false;
    for (const auto& ack : region.trisc_drain_ack) {
        if (!committed(ack.seq) || !same_generation(ack.generation_lo, ack.generation_hi) ||
            ack.phase != TT_TENSIX_BOOT_DRAIN_PHASE_AFTER_INIT || ack.drained != 1 || ack.parked != 1)
            return false;
    }
    const auto& pack = region.trisc2_pack_ack;
    return committed(pack.seq) && same_generation(pack.generation_lo, pack.generation_hi) &&
           pack.completed == 1 && pack.parked == 1;
}

inline void hardware_barrier() {
#if defined(__riscv)
    asm volatile("fence iorw, iorw" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

template <typename Invalidate>
inline uint64_t read_boot_generation(
    const volatile tt_tensix_boot_state_region& region, Invalidate&& invalidate) {
    invalidate();
    if (region.control.abi_version != uint32_t(TT_TENSIX_BOOT_STATE_ABI_VERSION)) {
        return 0;
    }
    const uint32_t lo = region.control.boot_generation_lo;
    const uint32_t hi = region.control.boot_generation_hi;
    invalidate();
    if (region.control.abi_version != uint32_t(TT_TENSIX_BOOT_STATE_ABI_VERSION)) {
        return 0;
    }
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

template <typename Barrier>
inline void publish_command(
    volatile tt_tensix_boot_control_line& line,
    uint32_t cmd_code,
    uint64_t generation,
    Barrier&& barrier) {
    const uint32_t stable = line.cmd_seq & ~uint32_t(1);
    line.cmd_seq = stable + 1u;
    barrier();
    line.cmd_code = cmd_code;
    line.cmd_generation_lo = static_cast<uint32_t>(generation);
    line.cmd_generation_hi = static_cast<uint32_t>(generation >> 32);
    barrier();
    line.cmd_seq = stable + 2u;
    barrier();
}

template <typename Invalidate>
inline bool try_read_command(
    const volatile tt_tensix_boot_control_line& line,
    uint32_t& out_cmd,
    uint64_t& out_generation,
    Invalidate&& invalidate) {
    invalidate();
    const uint32_t s1 = line.cmd_seq;
    if ((s1 & 1u) != 0u) {
        return false;
    }
    invalidate();
    const uint32_t cmd = line.cmd_code;
    const uint32_t lo = line.cmd_generation_lo;
    const uint32_t hi = line.cmd_generation_hi;
    invalidate();
    const uint32_t s2 = line.cmd_seq;
    if (s1 != s2) {
        return false;
    }
    out_cmd = cmd;
    out_generation = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return true;
}

template <typename Barrier>
inline void publish_peer_ack(
    volatile tt_tensix_boot_peer_ack_line& line,
    uint64_t generation,
    uint8_t phase,
    bool drained,
    bool parked,
    Barrier&& barrier) {
    const uint32_t stable = line.seq & ~uint32_t(1);
    line.seq = stable + 1u;
    barrier();
    line.generation_lo = static_cast<uint32_t>(generation);
    line.generation_hi = static_cast<uint32_t>(generation >> 32);
    line.phase = phase;
    line.drained = drained ? 1u : 0u;
    line.parked = parked ? 1u : 0u;
    line.reserved0 = 0;
    barrier();
    line.seq = stable + 2u;
    barrier();
}

template <typename Invalidate>
inline PeerAckWire read_peer_ack(
    const volatile tt_tensix_boot_peer_ack_line& line, Invalidate&& invalidate) {
    invalidate();
    const uint32_t s1 = line.seq;
    if (s1 == 0u || (s1 & 1u) != 0u) {
        return {};
    }
    invalidate();
    const uint32_t lo = line.generation_lo;
    const uint32_t hi = line.generation_hi;
    const uint8_t phase = line.phase;
    const uint8_t drained = line.drained;
    const uint8_t parked = line.parked;
    invalidate();
    const uint32_t s2 = line.seq;
    if (s1 != s2) {
        return {};
    }
    return PeerAckWire{
        (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo),
        phase,
        drained != 0u,
        parked != 0u,
    };
}

template <typename Barrier>
inline void publish_pack_ack(
    volatile tt_tensix_boot_pack_ack_line& line,
    uint64_t generation,
    bool completed,
    bool parked,
    Barrier&& barrier) {
    const uint32_t stable = line.seq & ~uint32_t(1);
    line.seq = stable + 1u;
    barrier();
    line.generation_lo = static_cast<uint32_t>(generation);
    line.generation_hi = static_cast<uint32_t>(generation >> 32);
    line.completed = completed ? 1u : 0u;
    line.parked = parked ? 1u : 0u;
    line.reserved0[0] = 0;
    line.reserved0[1] = 0;
    barrier();
    line.seq = stable + 2u;
    barrier();
}

template <typename Invalidate>
inline PackAckWire read_pack_ack(
    const volatile tt_tensix_boot_pack_ack_line& line, Invalidate&& invalidate) {
    invalidate();
    const uint32_t s1 = line.seq;
    if (s1 == 0u || (s1 & 1u) != 0u) {
        return {};
    }
    invalidate();
    const uint32_t lo = line.generation_lo;
    const uint32_t hi = line.generation_hi;
    const uint8_t completed = line.completed;
    const uint8_t parked = line.parked;
    invalidate();
    const uint32_t s2 = line.seq;
    if (s1 != s2) {
        return {};
    }
    return PackAckWire{
        (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo),
        completed != 0u,
        parked != 0u,
    };
}

}  // namespace tt::tensix_boot_state::wire
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(tt_tensix_boot_control_line) == 32, "Tensix boot control line size changed");
_Static_assert(sizeof(tt_tensix_boot_peer_ack_line) == 32, "Tensix boot peer ack line size changed");
_Static_assert(sizeof(tt_tensix_boot_pack_ack_line) == 32, "Tensix boot pack ack line size changed");
_Static_assert(sizeof(tt_tensix_boot_state_region) == TT_TENSIX_BOOT_STATE_L1_BYTES, "Tensix boot region size changed");
_Static_assert(_Alignof(tt_tensix_boot_state_region) == TT_TENSIX_BOOT_STATE_ALIGNMENT, "Tensix boot alignment changed");
#endif
