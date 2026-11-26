// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "common_subdevice_allocation_fixture.hpp"

namespace common_subdevice_allocation_tests {

class CommonSubDeviceExtent : public CommonSubDeviceAllocation {
protected:
    // This fixture is explicitly Wormhole. These are independent architecture
    // expectations, not values inferred from the allocation being inspected.
    static constexpr DeviceAddr kSmallPage = 16;
    static constexpr uint32_t kPages = 3;
    static constexpr DeviceAddr kLogicalBytes = 48;
    static constexpr DeviceAddr kReservedBytes = 96;
    static constexpr DeviceAddr kPhysicalBytes = 32;
    static constexpr DeviceAddr kCapacity = 4096;

    void initialize_extent() {
        ASSERT_NO_FATAL_FAILURE(initialize(1, false, kCapacity));
        auto lease = mesh->impl().sub_device_l1_scope(SubDeviceId{0}, coordinates[0]).acquire();
        const auto& config = lease.allocator().get_config();
        ASSERT_EQ(config.l1_alignment, 16u);
        ASSERT_EQ(config.dram_alignment, 32u);
        ASSERT_EQ(config.allocator_mode, AllocatorMode::HYBRID);
        const auto& physical_config = physical[0]->allocator_impl()->get_config();
        ASSERT_EQ(physical_config.l1_alignment, 16u);
        ASSERT_EQ(physical_config.dram_alignment, 32u);
        ASSERT_EQ(physical_config.allocator_mode, AllocatorMode::HYBRID);
    }
};

TEST_F(CommonSubDeviceExtent, SmallPagesMirrorTheEntireActualReservation) {
    ASSERT_NO_FATAL_FAILURE(initialize_extent());
    const std::vector<CoreCoord> selected{cores[0], cores[1]};
    ASSERT_NO_FATAL_FAILURE(reach_aperture(0, selected));
    const auto before = snapshot();
    auto lease = mesh->impl().sub_device_l1_scope(SubDeviceId{0}, coordinates[0]).acquire();
    auto& primary = lease.allocator();
    auto& device_owner = *physical[0]->allocator_impl();
    const auto primary_before = primary.get_statistics(BufferType::L1);
    const auto device_before = device_owner.get_statistics(BufferType::L1);

    std::shared_ptr<MeshBuffer> allocation;
    ASSERT_NO_THROW(allocation = common(selected, kPages, SubDeviceId{0}, AddressMode::Common, kSmallPage));
    ASSERT_NE(allocation, nullptr);
    auto* child = allocation->get_device_buffer(coordinates[0]);
    ASSERT_NE(child, nullptr);
    EXPECT_EQ(child->impl().allocator_, &primary);
    ASSERT_EQ(child->aligned_page_size(), kSmallPage);
    ASSERT_EQ(child->aligned_size_per_bank(), kLogicalBytes);
    const auto [begin, end] = aperture();
    const auto base = per_core::get_per_core_address(*allocation, coordinates[0], selected.front());
    ASSERT_EQ(base, begin);
    ASSERT_LE(base + kReservedBytes, end);
    const Ranges expected{{base, base + kReservedBytes}};
    EXPECT_EQ(clip(primary.get_l1_allocated_ranges(), base, end), expected);
    EXPECT_EQ(clip(device_owner.get_l1_allocated_ranges(), base, end), expected);
    for (const auto& core : selected) {
        const auto& banks = primary.get_bank_ids_from_logical_core(BufferType::L1, core);
        ASSERT_EQ(banks.size(), 1u);
        EXPECT_EQ(per_core::get_per_core_address(*allocation, coordinates[0], core), base);
        EXPECT_EQ(clip(primary.get_l1_allocated_ranges(L1BankId{banks[0]}), base, end), expected);
        EXPECT_EQ(clip(physical_ranges(0, core), base, end), expected);
    }
    const auto primary_now = primary.get_statistics(BufferType::L1);
    const auto device_now = device_owner.get_statistics(BufferType::L1);
    EXPECT_EQ(primary_now.total_allocated_bytes, primary_before.total_allocated_bytes + kReservedBytes);
    EXPECT_EQ(primary_now.total_free_bytes + kReservedBytes, primary_before.total_free_bytes);
    EXPECT_EQ(device_now.total_allocated_bytes, device_before.total_allocated_bytes + kReservedBytes);
    EXPECT_EQ(device_now.total_free_bytes + kReservedBytes, device_before.total_free_bytes);

    ASSERT_NO_THROW(allocation->deallocate());
    expect_unchanged(before);
}

TEST_F(CommonSubDeviceExtent, SmallPagePinUsesLogicalBytesAndRejectsAllocatorPadding) {
    ASSERT_NO_FATAL_FAILURE(initialize_extent());
    const auto before = snapshot();
    std::shared_ptr<MeshBuffer> allocation;
    ASSERT_NO_THROW(allocation = common({cores[0], cores[1]}, kPages, SubDeviceId{0}, AddressMode::Common, kSmallPage));
    ASSERT_NE(allocation, nullptr);
    auto* child = allocation->get_device_buffer(coordinates[0]);
    ASSERT_NE(child, nullptr);
    ASSERT_EQ(child->aligned_size_per_bank(), kLogicalBytes);
    auto* owner = child->impl().allocator_;
    ASSERT_NE(owner, nullptr);
    const auto base = per_core::get_per_core_address(*allocation, coordinates[0], cores[0]);
    std::optional<AllocatorImpl::L1AllocationPin> tail;
    ASSERT_NO_THROW(tail.emplace(owner->pin_l1(allocation, coordinates[0], cores[0], BufferRegion{32, 16})));
    EXPECT_EQ(tail->begin(), base + 32);
    EXPECT_EQ(tail->end(), base + kLogicalBytes);
    EXPECT_TRUE(tail->live());
    EXPECT_EQ(&tail->buffer(), child);
    EXPECT_TRUE(tail->view().inspect().has_value());
    EXPECT_THROW(owner->pin_l1(allocation, coordinates[0], cores[0], BufferRegion{48, 16}), std::runtime_error);
    EXPECT_THROW(owner->pin_l1(allocation, coordinates[0], cores[0], BufferRegion{80, 16}), std::runtime_error);
    EXPECT_THROW(owner->pin_l1(allocation, coordinates[0], cores[0], BufferRegion{40, 16}), std::runtime_error);
    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
    EXPECT_TRUE(tail->live());
    tail.reset();
    ASSERT_NO_THROW(allocation->deallocate());
    expect_unchanged(before);
}

TEST_F(CommonSubDeviceExtent, PhysicalCommonCannotReuseTheScopedSmallPageTailAndCapacityRecovers) {
    ASSERT_NO_FATAL_FAILURE(initialize_extent());
    const std::vector<CoreCoord> selected{cores[0], cores[1]};
    ASSERT_NO_FATAL_FAILURE(reach_aperture(0, selected));
    const auto before = snapshot();
    const auto [begin, end] = aperture();
    ASSERT_EQ(end - begin, kCapacity);
    std::shared_ptr<MeshBuffer> allocation;
    ASSERT_NO_THROW(allocation = common(selected, kPages, SubDeviceId{0}, AddressMode::Common, kSmallPage));
    ASSERT_NE(allocation, nullptr);
    const auto base = per_core::get_per_core_address(*allocation, coordinates[0], selected.front());
    ASSERT_EQ(base, begin);

    std::shared_ptr<Buffer> physical_buffer;
    ASSERT_NO_THROW(physical_buffer = physical_allocation(0, selected, kPhysicalBytes));
    ASSERT_NE(physical_buffer, nullptr);
    for (const auto& core : selected) {
        // The physical owning factory must honor all 96 reserved bytes. A
        // mirror truncated to 48 permits this allocation at +64, corrupting
        // the tail of the still-live primary reservation.
        EXPECT_EQ(per_core::get_per_core_address(*physical_buffer, core), base + kReservedBytes);
        EXPECT_EQ(per_core::get_per_core_address(*allocation, coordinates[0], core), base);
    }
    ASSERT_NO_THROW(physical_buffer->impl().deallocate(*physical_buffer));
    ASSERT_NO_THROW(allocation->deallocate());
    expect_unchanged(before);

    // The complete original scoped capacity must be reusable after both
    // owners release; matching a range projection alone is insufficient.
    std::shared_ptr<MeshBuffer> full;
    ASSERT_NO_THROW(full = common(selected, 128, SubDeviceId{0}, AddressMode::Common, 32));
    ASSERT_NE(full, nullptr);
    for (const auto& core : selected) {
        EXPECT_EQ(per_core::get_per_core_address(*full, coordinates[0], core), begin);
        EXPECT_EQ(clip(physical_ranges(0, core), begin, end), (Ranges{{begin, end}}));
    }
    const auto full_snapshot = snapshot();
    EXPECT_THROW(common(selected, 1, SubDeviceId{0}, AddressMode::Common, 32), std::runtime_error);
    expect_unchanged(full_snapshot);
    ASSERT_NO_THROW(full->deallocate());
    expect_unchanged(before);
}

}  // namespace common_subdevice_allocation_tests
