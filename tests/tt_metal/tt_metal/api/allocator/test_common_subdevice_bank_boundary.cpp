// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Supplemental isolated executable linked with MetaliumAllocationFault only.
// The original Common18 sources and their fault body remain unchanged.
#include "common_subdevice_allocation_fixture.hpp"
#include "MetaliumAllocationFault.hpp"

#include <array>
#include <new>
#include <tt-metalium/graph_tracking.hpp>
#include "impl/memory_tracking/shm_tracking_processor.hpp"

namespace tt::tt_metal {
// Test-only, read-only access to the actual scoped owning allocator. Resolve
// its manager/actual-bank slots before replacement new is armed. No mutation,
// callback, observer registry or alternative allocator enters product code.
struct AllocatorFaultObservation {
    using Slot = BankManager::AllocatorDependencies::AllocatorID;
    struct SelectedBanks {
        const BankManager* manager;
        std::array<Slot, 2> slots;
    };
    static SelectedBanks selected_banks(const AllocatorImpl& owner, L1BankId first, L1BankId later) {
        return {owner.l1_manager_.get(), {owner.l1_allocator_id(first), owner.l1_allocator_id(later)}};
    }
};
}  // namespace tt::tt_metal

namespace common_subdevice_allocation_tests {
namespace {
struct OwningBankObservation {
    AllocatorFaultObservation::SelectedBanks banks;
    std::array<size_t, 2> before;
    DeviceAddr bytes;
    size_t first_partial_ordinal = 0;
    size_t partial_observations = 0;
    bool rejection_seen = false;
    bool first_reserved_at_rejection = false;
    std::array<size_t, 2> first_rejection_bytes{};

    static void observe(void* opaque, size_t ordinal, bool rejected) noexcept {
        auto& self = *static_cast<OwningBankObservation*>(opaque);
        // BankManager::get_statistics delegates directly to the real
        // FreeListOpt's existing metadata scan: no mutex, host allocation,
        // range cache update or Device/manager lookup. The owning factory
        // runs synchronously on this thread, under its original owner lock.
        // MetaliumAllocationFault aborts if this callback allocates recursively.
        const std::array<size_t, 2> current{
            self.banks.manager->get_statistics(self.banks.slots[0]).total_allocated_bytes,
            self.banks.manager->get_statistics(self.banks.slots[1]).total_allocated_bytes};
        const bool partial = current[0] == self.before[0] + self.bytes && current[1] == self.before[1];
        if (partial) {
            if (!self.first_partial_ordinal) { self.first_partial_ordinal = ordinal; }
            ++self.partial_observations;
        }
        if (rejected && !self.rejection_seen) {
            self.rejection_seen = true;
            self.first_reserved_at_rejection = partial;
            self.first_rejection_bytes = current;
        }
    }
};
}  // namespace

TEST_F(CommonSubDeviceAllocation, LaterSelectedBankOomIsObservedInActualOwningFactory) {
    const auto configuration = metalium_fault::settings();
    ASSERT_NO_FATAL_FAILURE(initialize(1, false, 256 * kPage));
    ASSERT_NO_FATAL_FAILURE(require_supported());
    const std::vector<CoreCoord> selected{cores[0], cores[1]};
    const auto& processors = GraphTracker::instance().get_processors();
    const auto shm_count = std::count_if(processors.begin(), processors.end(), [](const auto& processor) {
        return dynamic_cast<ShmTrackingProcessor*>(processor.get()) != nullptr;
    });
    ASSERT_EQ(shm_count, 1);

    // Unlike the standalone bank fixture, this actual owner starts without a
    // lockstep prefix. Prepare its own metadata growth boundary through real
    // owning factories. 127 is a workload size, never an assumed fault ordinal:
    // a count probe MUST actually observe first reserved/later unchanged.
    // If allocator growth changes, the probe fails instead of silently losing
    // the precise boundary. The original 126-prefix Common18 body is separate.
    constexpr size_t prefix_count = 127;
    std::vector<std::shared_ptr<MeshBuffer>> existing;
    existing.reserve(prefix_count);
    for (size_t index = 0; index < prefix_count; ++index) {
        ASSERT_NO_THROW(existing.push_back(common(selected)));
        ASSERT_TRUE(existing.back()->is_allocated());
    }
    auto* original_child = existing.front()->get_device_buffer(coordinates.front());
    ASSERT_NE(original_child, nullptr);
    auto* actual_owner = original_child->impl().allocator_;
    ASSERT_NE(actual_owner, nullptr);
    const auto order = corerange_to_cores(grid(selected), std::nullopt, true);
    ASSERT_EQ(order.size(), 2u);
    const auto& first_keys = actual_owner->get_bank_ids_from_logical_core(BufferType::L1, order[0]);
    const auto& later_keys = actual_owner->get_bank_ids_from_logical_core(BufferType::L1, order[1]);
    ASSERT_EQ(first_keys.size(), 1u);
    ASSERT_EQ(later_keys.size(), 1u);
    ASSERT_NE(first_keys.front(), later_keys.front());
    const auto banks = AllocatorFaultObservation::selected_banks(
        *actual_owner, L1BankId{first_keys.front()}, L1BankId{later_keys.front()});
    ASSERT_NE(banks.manager, nullptr);
    ASSERT_NE(banks.slots[0], banks.slots[1]);
    ASSERT_GT(banks.slots[0].get(), 0u);
    ASSERT_GT(banks.slots[1].get(), 0u);
    const std::array<size_t, 2> bank_bytes{
        banks.manager->get_statistics(banks.slots[0]).total_allocated_bytes,
        banks.manager->get_statistics(banks.slots[1]).total_allocated_bytes};
    const auto bytes = original_child->aligned_size_per_bank();
    ASSERT_EQ(bytes, kPage);
    ASSERT_EQ(bank_bytes[0], prefix_count * bytes);
    ASSERT_EQ(bank_bytes[1], prefix_count * bytes);
    const auto before = snapshot();
    OwningBankObservation observation{banks, bank_bytes, bytes};

    std::shared_ptr<MeshBuffer> result;
    bool caught_bad_alloc = false;
    bool caught_other = false;
    metalium_fault::Window window(configuration, OwningBankObservation::observe, &observation);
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
    EXPECT_GT(observation.first_partial_ordinal, 0u)
        << "The real owning factory must expose host allocation after its first selected bank commits";
    EXPECT_GT(observation.partial_observations, 0u);
    if (configuration.ordinal) {
        // This supplemental test intentionally accepts only the boundary
        // ordinal discovered by its successful count probe in a fresh process.
        // An earlier unrelated OOM must fail this exact-boundary test.
        EXPECT_TRUE(observation.rejection_seen);
        EXPECT_TRUE(observation.first_reserved_at_rejection);
        EXPECT_EQ(observation.first_partial_ordinal, configuration.ordinal);
        EXPECT_EQ(observation.first_rejection_bytes[0], bank_bytes[0] + bytes);
        EXPECT_EQ(observation.first_rejection_bytes[1], bank_bytes[1]);
        EXPECT_EQ(result, nullptr);
    } else {
        ASSERT_NE(result, nullptr);
        expect_projection(result, selected);
        result->deallocate();
        result.reset();
    }
    expect_unchanged(before);
    EXPECT_EQ(banks.manager->get_statistics(banks.slots[0]).total_allocated_bytes, bank_bytes[0]);
    EXPECT_EQ(banks.manager->get_statistics(banks.slots[1]).total_allocated_bytes, bank_bytes[1]);
    auto retry = common(selected);
    ASSERT_NO_FATAL_FAILURE(expect_projection(retry, selected));
    retry->deallocate();
    retry.reset();
    expect_unchanged(before);
    existing.clear();
    expect_switchable();
    ::testing::Test::RecordProperty("actual_shm_processors", std::to_string(shm_count));
    ::testing::Test::RecordProperty("actual_factory_prefixes", std::to_string(prefix_count));
    ::testing::Test::RecordProperty("actual_first_global_bank", std::to_string(first_keys.front()));
    ::testing::Test::RecordProperty("actual_later_global_bank", std::to_string(later_keys.front()));
    ::testing::Test::RecordProperty("actual_first_private_slot", std::to_string(banks.slots[0].get()));
    ::testing::Test::RecordProperty("actual_later_private_slot", std::to_string(banks.slots[1].get()));
    ::testing::Test::RecordProperty("owning_partial_reservation_first_ordinal",
                                    std::to_string(observation.first_partial_ordinal));
    ::testing::Test::RecordProperty("owning_first_bank_reserved_at_rejection",
                                    observation.first_reserved_at_rejection ? "true" : "false");
    ::testing::Test::RecordProperty("cleanup_completed", "true");
    // This property describes only this executed process; acceptance also
    // requires the matching successful probe/repeat and fixed candidate identity.
    ::testing::Test::RecordProperty("actual_later_selected_bank_boundary",
                                    configuration.ordinal && observation.first_reserved_at_rejection
                                        ? "observed-rejection" : "probe-only");
}
}  // namespace common_subdevice_allocation_tests
