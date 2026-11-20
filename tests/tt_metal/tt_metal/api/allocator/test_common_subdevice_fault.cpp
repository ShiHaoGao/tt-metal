// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Register only in an isolated executable linked with MetaliumAllocationFault.
// Do not add this TU or the operator-new interposer to SDK aggregates.
#include "common_subdevice_allocation_fixture.hpp"
#include "MetaliumAllocationFault.hpp"

#include <new>
#include <tt-metalium/graph_tracking.hpp>
#include "impl/memory_tracking/shm_tracking_processor.hpp"

namespace common_subdevice_allocation_tests {
TEST_F(CommonSubDeviceAllocation, LaterSelectedBankFailureRollsBackScopedOwner) {
    const auto configuration = metalium_fault::settings();
    ASSERT_NO_FATAL_FAILURE(initialize(1, false, 256 * kPage));
    ASSERT_NO_FATAL_FAILURE(require_supported());
    const std::vector<CoreCoord> selected{cores[0], cores[1]};

    // Keep the real allocation observers installed. The only interposition is
    // persistent host OOM in the separate process, including every unwind path.
    const auto& processors = GraphTracker::instance().get_processors();
    const auto shm_count = std::count_if(processors.begin(), processors.end(), [](const auto& processor) {
        return dynamic_cast<ShmTrackingProcessor*>(processor.get()) != nullptr;
    });
    ASSERT_EQ(shm_count, 1);

    // Populate the actual scoped owner through its factory, never a synthetic
    // BankManager or a free-list edit. The standalone bank fixture observes a
    // growth boundary after 126 prefixes; that count is only a preparation here,
    // not evidence of a particular bank boundary in this owning factory.
    std::vector<std::shared_ptr<MeshBuffer>> existing;
    existing.reserve(126);
    for (size_t index = 0; index < 126; ++index) {
        ASSERT_NO_THROW(existing.push_back(common(selected)));
        ASSERT_TRUE(existing.back()->is_allocated());
    }
    auto* original_child = existing.front()->get_device_buffer(coordinates.front());
    ASSERT_NE(original_child, nullptr);
    auto* actual_owner = original_child->impl().allocator_;
    ASSERT_NE(actual_owner, nullptr);
    const auto before = snapshot();
    // Include the real registration owner even if future per-chip owners are
    // not exposed by MeshDevice::allocator_impl(SubDeviceId).
    const auto owner_buffers = actual_owner->get_allocated_buffers();
    const auto owner_statistics = actual_owner->get_statistics(BufferType::L1);
    std::vector<std::pair<L1BankId, Ranges>> owner_ranges;
    for (const auto& core : groups.front()) {
        const auto& ids = actual_owner->get_bank_ids_from_logical_core(BufferType::L1, core);
        ASSERT_EQ(ids.size(), 1u);
        const L1BankId id{ids.front()};
        owner_ranges.emplace_back(id, actual_owner->get_l1_allocated_ranges(id));
    }
    const auto expect_owner_unchanged = [&] {
        EXPECT_EQ(actual_owner->get_allocated_buffers(), owner_buffers);
        const auto now = actual_owner->get_statistics(BufferType::L1);
        EXPECT_EQ(now.total_allocatable_size_bytes, owner_statistics.total_allocatable_size_bytes);
        EXPECT_EQ(now.total_allocated_bytes, owner_statistics.total_allocated_bytes);
        EXPECT_EQ(now.total_free_bytes, owner_statistics.total_free_bytes);
        EXPECT_EQ(now.largest_free_block_bytes, owner_statistics.largest_free_block_bytes);
        for (const auto& [id, ranges] : owner_ranges) {
            EXPECT_EQ(actual_owner->get_l1_allocated_ranges(id), ranges);
        }
    };

    std::shared_ptr<MeshBuffer> result;
    bool caught_bad_alloc = false;
    bool caught_other = false;
    metalium_fault::Window window(configuration);
    window.arm();
    try {
        result = common(selected);
    } catch (const std::bad_alloc&) {
        caught_bad_alloc = true;
    } catch (...) {
        caught_other = true;
    }
    const auto observed = window.finish();
    metalium_fault::expectOutcome(configuration, observed, caught_bad_alloc, caught_other);
    if (configuration.ordinal) {
        EXPECT_EQ(result, nullptr);
    } else {
        ASSERT_NE(result, nullptr);
        expect_projection(result, selected);
        result->deallocate();
        result.reset();
    }
    expect_unchanged(before);
    expect_owner_unchanged();
    auto retry = common(selected);
    expect_projection(retry, selected);
    retry->deallocate();
    retry.reset();
    expect_unchanged(before);
    expect_owner_unchanged();
    existing.clear();
    expect_switchable();
    ::testing::Test::RecordProperty("actual_shm_processors", std::to_string(shm_count));
    ::testing::Test::RecordProperty("actual_factory_prefixes", "126");
    ::testing::Test::RecordProperty("cleanup_completed", "true");
    // No AllocatorImpl getter is safe in replacement new: its L1 getters take
    // the already-held mutex and allocate, while l1_manager_ is private. Do not
    // assert a later-bank boundary based on an ordinal or standalone manager.
    // The original precise later-selected-bank obligation remains OPEN.
    ::testing::Test::RecordProperty("actual_later_selected_bank_boundary", "not-covered");
}
}  // namespace common_subdevice_allocation_tests
