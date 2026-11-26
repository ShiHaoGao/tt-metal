// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// Keep the bounded peer inventories and polling loops structured in firmware,
// including GCC LTO, as in the adjacent NIU boot receiver.
#if defined(__riscv) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-loop-optimize")
#endif

namespace tt::tensix_boot_state {

enum class Result : uint8_t { Rejected, Ready };

// Both rounds belong to one immutable firmware generation. The first excludes
// old work before boot initialization; the second drains the boot mutations.
// None is only an unpublished/pending response, never an active command.
enum class DrainPhase : uint8_t { None, BeforeInitialization, AfterInitialization };

// Generation zero is only a pending response; neither default record grants
// drain, ownership, completion or a cold-state capability.
struct DrainAndParkAck final {
    uint64_t generation = 0;
    DrainPhase phase = DrainPhase::None;
    bool drained = false;
    bool parked = false;
};

struct PackGenesisAck final {
    uint64_t generation = 0;
    bool completed = false;
    bool parked = false;
};

namespace detail {
inline constexpr bool isActivePhase(DrainPhase phase) {
    return phase == DrainPhase::BeforeInitialization || phase == DrainPhase::AfterInitialization;
}
// Blackhole STALLWAIT: C0 drains Scalar outstanding memory requests; C1-C4
// drain the two Unpackers, Packer and Matrix; C9-C12 drain the global mover,
// own RISC MMIO, SFPU and global Configuration pipeline. C5-C8 test Source
// ownership, not outstanding work, and must not enter a quiescence wait.
inline constexpr uint32_t drainConditions = 0x1e1f;
// NOP is blocked only when all nine block bits are set. STALLWAIT itself is
// complete when latched, so an independent NOP must cross the actual gate.
inline constexpr uint32_t blockAll = 0x1ff;
inline constexpr uint32_t pcBufOverrideEnable = (1u << 0) | (1u << 10) | (1u << 20);
inline constexpr uint32_t tdmaMoversBusy = (1u << 0) | (1u << 1);
inline constexpr uint32_t tdmaFifoEmpty = 1u << 3;
inline constexpr uint32_t tdmaError = 1u << 4;
// Blackhole has one Packer with four Dst read interfaces. These are the
// Packer reset and SrcA/SrcB ownership/selector reset bits, not four Pack bits.
inline constexpr uint32_t resetOwned = (1u << 2) | (1u << 15) | (1u << 16);
// Conservative firmware hold policy, matching the existing SDK reset hold.
// The ISA does not specify this value as the minimum hardware reset duration.
inline constexpr uint32_t resetHoldTicks = 5;
}  // namespace detail

// Only an actual TRISC boot-command handler calls this helper. Its IO captures
// that command's immutable generation and phase, passed by value. Each emission
// targets its own Tensix thread; issueNop is an independent instruction, and
// tensixSync must consume
// a real blocking CoprocessorDoneCheck response with PCBuf override disabled.
//
// publishDrainAndParkAck commits to the immediately following park. The ACK
// alone does not prove the PCBuf read is pending: BRISC must independently
// consume waitPcBufIdle for this thread. waitPcBufCommand must block/consume
// the actual PCBuf response; a plain memory fence or L1 run-byte poll is not
// this park. It must not permit normal kernel injection before boot releases
// the peers. No unit reset or fixed delay is a substitute for this drain.
template <typename IO>
inline void drainAndParkPeer(IO& io, uint64_t generation, DrainPhase phase) {
    if (generation == 0 || !detail::isActivePhase(phase)) {
        return;
    }
    io.issueStallWait(detail::drainConditions, detail::blockAll);
    io.issueNop();
    io.tensixSync();
    io.publishDrainAndParkAck(generation, phase);
    io.waitPcBufCommand();
}

// Cold-boot only, once before host-visible firmware READY. The selected
// firmware must own the unique BRISC reset writer and an unchanged, nonzero
// generation. All unknown old work must remain capable of cooperative drain;
// a blocked/failed adapter cannot publish READY. The caller treats Rejected
// and timeout as failed/poisoned boot, never as permission to try a unit reset.
//
// IO obligations at the live firmware seam:
// - peer0 is BRISC's actual injection freeze/completion, with NCRISC kept
//   parked; peers1-3 are TRISC0-2. requestDrainAndPark cannot acknowledge for a
//   peer. No issuer may enqueue independent TDMA/mover work after that freeze.
// - initializeFirmwareState completes the existing boot owner's Dst scrub,
//   GPR, PRNG/ENCC and configuration initialization between the two rounds. It
//   admits only that initialization, not ordinary GO or independent new work;
//   this coordinator neither duplicates those operations nor assigns ownership.
// - request/ACK publication preserves the complete generation and the same
//   DrainPhase. A previous BeforeInitialization ACK may remain visible while
//   AfterInitialization is pending, but cannot count toward its completion.
//   Unknown/future phases and foreign generations are rejected; request does
//   not fabricate a peer ACK. RV32 payload/commit ordering belongs to the live IO.
// - read* register methods consume actual MMIO responses. PCBuf idle reads
//   address only Tensix threads0-2, with override disabled and no later issue.
// - requestPackGenesis releases only TRISC2 for the first zero-input Flush
//   since reset, with complete neutral configuration/counters, followed by its
//   own Pack gate, independent NOP and blocking TTSync, then another PCBuf park.
//   The ACK is generation-tagged and cannot mean merely "Flush was issued".
// - releasePeers returns them to the ordinary boot wait loop, with no further
//   coprocessor injection until an admitted GO. publishReady is the existing
//   boot publication, not a second receipt/journal or a runtime Task observer.
//
// Source reset proves bank/ownership alignment only. It does not initialize
// SrcA payload, implied formats, Unpacker0 WroteDst history, configuration or
// ADC. Warm invocations preserve verified Last/completion and Source terminal
// state; neither NativeStart nor an individual Task may call this initializer.
template <typename IO>
inline Result initialize(IO& io) {
    const uint64_t generation = io.bootGeneration();
    if (generation == 0) {
        return Result::Rejected;
    }
    const auto unchanged = [&] { return io.bootGeneration() == generation; };

    const uint32_t override = io.readPcBufOverride() & ~detail::pcBufOverrideEnable;
    if (!unchanged()) {
        return Result::Rejected;
    }
    io.writePcBufOverride(override);
    if (io.readPcBufOverride() != override || !unchanged()) {
        return Result::Rejected;
    }

    const auto drainAndPark = [&](DrainPhase phase) {
        io.requestDrainAndPark(generation, phase);
#if defined(__clang__)
#pragma clang loop unroll(disable) interleave(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 0
#endif
        while (true) {
            if (!unchanged())
                return Result::Rejected;
            bool complete = true;
#if defined(__clang__)
#pragma clang loop unroll(disable) interleave(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 0
#endif
            for (unsigned peer = 0; peer != 4; ++peer) {
                const auto ack = io.readDrainAndParkAck(peer);
                if (!unchanged())
                    return Result::Rejected;
                if (ack.generation == 0) {
                    if (ack.phase != DrainPhase::None || ack.drained || ack.parked)
                        return Result::Rejected;
                    complete = false;
                    continue;
                }
                if (ack.generation != generation || !detail::isActivePhase(ack.phase))
                    return Result::Rejected;
                if (ack.phase != phase) {
                    if (phase != DrainPhase::AfterInitialization || ack.phase != DrainPhase::BeforeInitialization)
                        return Result::Rejected;
                    complete = false;
                    continue;
                }
                complete &= ack.drained && ack.parked;
            }
            if (complete)
                break;
            io.poll();
        }
#if defined(__clang__)
#pragma clang loop unroll(disable) interleave(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 0
#endif
        for (unsigned thread = 0; thread != 3; ++thread) {
            if (!unchanged())
                return Result::Rejected;
            io.waitPcBufIdle(thread);
            if (!unchanged())
                return Result::Rejected;
        }

        // The first actual status read flushes the TDMA request pipe, as in
        // wait_tdma_movers_done. Error is never mistaken for an idle mover.
        if (io.readTdmaStatus() & detail::tdmaError)
            return Result::Rejected;
#if defined(__clang__)
#pragma clang loop unroll(disable) interleave(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 0
#endif
        while (true) {
            if (!unchanged())
                return Result::Rejected;
            const uint32_t status = io.readTdmaStatus();
            if (status & detail::tdmaError)
                return Result::Rejected;
            if (!(status & detail::tdmaMoversBusy) && (status & detail::tdmaFifoEmpty))
                break;
            io.poll();
        }
        return Result::Ready;
    };

    if (drainAndPark(DrainPhase::BeforeInitialization) != Result::Ready) {
        return Result::Rejected;
    }
    if (!unchanged()) {
        return Result::Rejected;
    }
    io.initializeFirmwareState(generation);
    if (!unchanged()) {
        return Result::Rejected;
    }
    if (drainAndPark(DrainPhase::AfterInitialization) != Result::Ready) {
        return Result::Rejected;
    }

    const uint32_t previousReset = io.readSoftReset();
    if (!unchanged() || (previousReset & detail::resetOwned)) {
        return Result::Rejected;
    }
    const uint32_t asserted = previousReset | detail::resetOwned;
    io.writeSoftReset(asserted);
    if (io.readSoftReset() != asserted || !unchanged()) {
        return Result::Rejected;
    }

    const uint32_t start = io.readWallclock();
#if defined(__clang__)
#pragma clang loop unroll(disable) interleave(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 0
#endif
    while (true) {
        if (!unchanged()) {
            return Result::Rejected;
        }
        const uint32_t elapsed = io.readWallclock() - start;
        if (elapsed >= detail::resetHoldTicks) {
            break;
        }
        io.poll();
    }

    const uint32_t heldReset = io.readSoftReset();
    if (!unchanged() || (heldReset & detail::resetOwned) != detail::resetOwned) {
        return Result::Rejected;
    }
    const uint32_t released = heldReset & ~detail::resetOwned;
    io.writeSoftReset(released);
    if (io.readSoftReset() != released || !unchanged()) {
        return Result::Rejected;
    }

    io.requestPackGenesis(generation);
#if defined(__clang__)
#pragma clang loop unroll(disable) interleave(disable) vectorize(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 0
#endif
    while (true) {
        if (!unchanged()) {
            return Result::Rejected;
        }
        const auto ack = io.readPackGenesisAck();
        if (!unchanged() || (ack.generation != 0 && ack.generation != generation)) {
            return Result::Rejected;
        }
        if (ack.generation == 0 && (ack.completed || ack.parked)) {
            return Result::Rejected;
        }
        if (ack.generation == generation && ack.completed && ack.parked) {
            break;
        }
        io.poll();
    }
    io.waitPcBufIdle(2);
    if (!unchanged()) {
        return Result::Rejected;
    }
    io.releasePeers();
    if (!unchanged()) {
        return Result::Rejected;
    }
    io.publishReady(generation);
    return Result::Ready;
}

}  // namespace tt::tensix_boot_state

#if defined(__riscv) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
