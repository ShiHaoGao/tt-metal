// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only generated ABI and actual dispatch L1 carve. No SDK context/device is opened.
#include "hostdev/realtime_profiler_msgs.h"
#include "impl/dispatch/dispatch_mem_map.hpp"
#include "llrt/hal.hpp"
#include "llrt/rtoptions.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <type_traits>

namespace {

using namespace tt::tt_metal;
using Message = realtime_profiler_msgs::realtime_profiler_msg_t;
using Timing = realtime_profiler_msgs::realtime_profiler_dispatch_timing_t;
using Record = realtime_profiler_msgs::realtime_profiler_record_t;

void check(bool condition, const char* reason) {
    if (!condition) {
        throw std::runtime_error(reason);
    }
}

void check_factory(const realtime_profiler_msgs::Factory& factory) {
    check(factory.size_of<Message>() == sizeof(::realtime_profiler_msg_t), "generated message size drift");
    check(factory.size_of<Timing>() == sizeof(::realtime_profiler_dispatch_timing_t), "generated timing size drift");
    check(factory.size_of<Record>() == sizeof(::realtime_profiler_record_t), "generated record size drift");
    check(factory.offset_of<Message>(Message::Field::records) == offsetof(::realtime_profiler_msg_t, records),
          "generated record-ring offset drift");
    check(factory.offset_of<Message>(Message::Field::record_wr_idx) == offsetof(::realtime_profiler_msg_t, record_wr_idx),
          "generated record publication offset drift");
    check(factory.offset_of<Message>(Message::Field::program_occurrence_lo_fifo) ==
              offsetof(::realtime_profiler_msg_t, program_occurrence_lo_fifo),
          "generated occurrence-low FIFO offset drift");
    check(factory.offset_of<Message>(Message::Field::program_occurrence_hi_fifo) ==
              offsetof(::realtime_profiler_msg_t, program_occurrence_hi_fifo),
          "generated occurrence-high FIFO offset drift");
    check(factory.offset_of<Message>(Message::Field::program_worker_count_fifo) ==
              offsetof(::realtime_profiler_msg_t, program_worker_count_fifo),
          "generated worker-count FIFO offset drift");
    check(factory.offset_of<Message>(Message::Field::dispatch_timing_records) ==
              offsetof(::realtime_profiler_msg_t, dispatch_timing_records),
          "generated qualified queue offset drift");
    auto buffer = factory.create<Message>();
    auto view = buffer.view();
    check(view.records().size() == REALTIME_PROFILER_RECORD_SLOTS, "generated record-ring capacity drift");
    check(view.dispatch_timing_records().size() ==
              std::extent_v<decltype(::realtime_profiler_msg_t::dispatch_timing_records)>,
          "generated qualified queue capacity drift");
    view.dispatch_timing_records()[31].occurrence_hi() = 0xabcdef12;
    const auto* raw = reinterpret_cast<const ::realtime_profiler_msg_t*>(buffer.data());
    check(raw->dispatch_timing_records[31].occurrence_hi == 0xabcdef12, "last qualified slot aliases another region");
    view.records()[REALTIME_PROFILER_RECORD_SLOTS - 1].kernel_end().header() = 0x12345678;
    check(raw->records[REALTIME_PROFILER_RECORD_SLOTS - 1].kernel_end.header == 0x12345678,
          "last legacy record aliases another region");
}

void check_carve(const Hal& hal, CoreType core_type, uint32_t hardware_cqs, uint8_t cqs_per_core) {
    const tt::llrt::RunTimeOptions options(tt::llrt::RunTimeOptions::ExplicitBuildOptions{.root_dir = "/tmp"});
    const bool shared_fd_core = core_type == CoreType::DISPATCH;
    const CommandQueueDispatchLayout layout{.fd_kernels_on_same_core = shared_fd_core, .num_cqs_per_core = cqs_per_core};
    const DispatchMemMap map(core_type, hardware_cqs, hal, false, layout, options);
    const auto programmable_type = core_type == CoreType::ETH ? HalProgrammableCoreType::IDLE_ETH :
        (core_type == CoreType::DISPATCH ? HalProgrammableCoreType::DISPATCH : HalProgrammableCoreType::TENSIX);
    const uint64_t l1_end = hal.get_dev_size(programmable_type, HalL1MemAddrType::BASE);
    const auto alignment = hal.get_alignment(HalMemType::L1);
    for (uint8_t cq = 0; cq < cqs_per_core; ++cq) {
        const uint64_t base = map.get_device_command_queue_addr(CommandQueueDeviceAddrType::REALTIME_PROFILER_MSG, cq);
        const uint64_t next = map.get_device_command_queue_addr(CommandQueueDeviceAddrType::DISPATCH_TELEMETRY, cq);
        check(base % alignment == 0, "realtime profiler carve is not L1 aligned");
        check(base + sizeof(::realtime_profiler_msg_t) <= next, "qualified profiler queue overlaps telemetry");
        check(next <= l1_end, "qualified profiler queue exceeds dispatch L1");
        const uint64_t print_end = map.device_print_dispatch_l1_cache_addr(cq) +
                                  static_cast<uint64_t>(map.dispatch_s_device_print_l1_cache_size());
        check(print_end <= l1_end, "enlarged profiler shifts downstream dispatch storage outside L1");
        if (cq + 1 < cqs_per_core) {
            const uint64_t next_base = map.get_device_command_queue_addr(CommandQueueDeviceAddrType::REALTIME_PROFILER_MSG, cq + 1);
            check(print_end <= next_base, "CQ storage overlaps next CQ profiler queue");
        }
    }
}

}  // namespace

int main() {
    static_assert(sizeof(::realtime_profiler_record_t) == 32);
    static_assert(sizeof(::realtime_profiler_dispatch_timing_t) == 64);
    static_assert(offsetof(::realtime_profiler_msg_t, records) == 16);
    static_assert(REALTIME_PROFILER_RECORD_SLOTS == 16);
    static_assert(std::extent_v<decltype(::realtime_profiler_msg_t::dispatch_timing_records)> == 32);
    try {
        for (const auto architecture : {tt::ARCH::WORMHOLE_B0, tt::ARCH::BLACKHOLE, tt::ARCH::QUASAR}) {
            const Hal hal(architecture, false, false, 0, false);
            for (uint32_t index = 0; index < hal.get_programmable_core_type_count(); ++index) {
                const auto core_type = hal.get_programmable_core_type(index);
                if (hal.has_programmable_core_type(core_type)) {
                    check_factory(hal.get_realtime_profiler_msgs_factory(core_type));
                }
            }
            if (architecture == tt::ARCH::QUASAR) {
                check_carve(hal, CoreType::DISPATCH, 1, 1);
                check_carve(hal, CoreType::DISPATCH, 2, 2);
            } else {
                check_carve(hal, CoreType::WORKER, 1, 1);
                check_carve(hal, CoreType::WORKER, 2, 1);
                check_carve(hal, CoreType::ETH, 1, 1);
                check_carve(hal, CoreType::ETH, 2, 1);
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: realtime profiler generated layout/L1 carve: %s\n", error.what());
        return 1;
    }
    std::puts("realtime profiler generated layout/L1 carve passed");
    return 0;
}
