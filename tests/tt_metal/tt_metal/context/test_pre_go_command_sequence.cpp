// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <algorithm>
#include <cstring>
#include <map>

#include <tt_align.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/program.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/context/worker_stream_state_client.hpp"
#include "impl/dispatch/kernels/cq_commands.hpp"
#include "impl/program/program_impl.hpp"

namespace tt::tt_metal {
namespace {
TEST(PreGoCommandSequenceTest, PreGoStreamRegisterWritesHaveCongruentWordSources) {
    experimental::configure_mock_mode(tt::ARCH::BLACKHOLE, 1);
    const auto client = MetalContext::acquire_worker_stream_state_client(DeviceProfilerMode::Disabled);
    WorkerStreamStateAccess access(client);
    auto mesh = distributed::MeshDevice::create_unit_mesh(0, DEFAULT_L1_SMALL_SIZE, 65536);
    Program program;
    program.set_worker_stream_state_owner(tt::worker_stream_state::Owner::Program);
    program.impl().bind_worker_stream_state_client(client);
    const CoreRangeSet cores(CoreRange({0, 0}, {1, 0}));
    constexpr uint32_t registers[] = {0xffb40020, 0xffb40028, 0xffb4000c};
    PreGoZeroSpec spec;
    for (uint32_t address : registers) {
        spec.stream_counters.push_back({cores, address});
    }
    program.set_pre_go_zero_spec(std::move(spec));
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    workload.ensure_program_binaries_committed(mesh->mesh_command_queue());

    const auto& sequences = workload.get_programs().begin()->second.impl().get_cached_program_command_sequences();
    ASSERT_FALSE(sequences.empty());
    for (const auto& [key, sequence] : sequences) {
        const auto& commands = sequence.program_config_buffer_command_sequence;
        const auto* bytes = static_cast<const uint8_t*>(commands.data());
        std::map<uint32_t, size_t> counts;
        auto check_write = [&](uint32_t destination, size_t payload, uint64_t length, size_t destinations,
                               const uint8_t* dispatch) {
            if (std::ranges::find(registers, destination) == std::end(registers)) {
                return;
            }
            EXPECT_EQ(length, sizeof(uint32_t));
            EXPECT_EQ(payload % 16, destination % 16) << std::hex << destination;
            uint32_t word;
            std::memcpy(&word, dispatch + payload, sizeof(word));
            EXPECT_EQ(word, 0u);
            counts[destination] += destinations;
        };
        for (size_t offset = 0; offset < commands.size_bytes();) {
            const auto* prefetch = reinterpret_cast<const CQPrefetchCmd*>(bytes + offset);
            ASSERT_EQ(prefetch->base.cmd_id, CQ_PREFETCH_CMD_RELAY_INLINE);
            const auto* dispatch = bytes + offset + sizeof(*prefetch);
            const auto* cmd = reinterpret_cast<const CQDispatchCmd*>(dispatch);
            if (cmd->base.cmd_id == CQ_DISPATCH_CMD_WRITE_LINEAR) {
                const auto& write = reinterpret_cast<const CQDispatchCmdLarge*>(dispatch)->write_linear;
                check_write(write.addr, sizeof(CQDispatchCmdLarge), write.length,
                            std::max<uint32_t>(write.num_mcast_dests, 1), dispatch);
            } else if (cmd->base.cmd_id == CQ_DISPATCH_CMD_WRITE_PACKED_LARGE_UNICAST) {
                const auto& packed = cmd->write_packed_large_unicast;
                const auto* subs = reinterpret_cast<const CQDispatchWritePackedLargeUnicastSubCmd*>(dispatch + sizeof(*cmd));
                const auto alignment = MetalContext::instance().hal().get_alignment(HalMemType::L1);
                size_t payload = tt::align(sizeof(*cmd) + packed.count * sizeof(*subs), alignment);
                for (uint16_t i = 0; i < packed.count; ++i) {
                    check_write(subs[i].addr, payload, subs[i].length, 1, dispatch);
                    payload += tt::align(subs[i].length, packed.alignment);
                }
            }
            ASSERT_GT(prefetch->relay_inline.stride, 0u);
            offset += prefetch->relay_inline.stride;
            ASSERT_LE(offset, commands.size_bytes());
        }
        for (uint32_t address : registers) {
            EXPECT_EQ(counts[address], 2u) << std::hex << address;
        }
    }
    EXPECT_NO_THROW(mesh->close());
    MetalContext::destroy_all_instances(false);
    experimental::disable_mock_mode();
}

}  // namespace
}  // namespace tt::tt_metal
