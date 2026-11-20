// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_device_view.hpp>
#include <tt-metalium/sub_device.hpp>
#include <umd/device/types/arch.hpp>
#include "impl/buffers/buffer_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/allocator/algorithms/free_list_opt.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "tt_metal/impl/allocator/bank_manager.hpp"

namespace tt::tt_metal {
struct CommonCoreAllocationBankManagerTestAccess {
    static void fail_next_reservation(BankManager& manager, uint32_t allocator_id, DeviceAddr bank_bytes) {
        class FailOnce : public allocator::FreeListOpt {
        public:
            explicit FailOnce(DeviceAddr size) : FreeListOpt(size, 0x10000, 64, 64) { init(); }

            std::optional<DeviceAddr> allocate_at_address(DeviceAddr address, DeviceAddr size) override {
                auto reserved = FreeListOpt::allocate_at_address(address, size);
                if (fail_next_) {
                    fail_next_ = false;
                    throw std::runtime_error("injected selected-bank reservation failure");
                }
                return reserved;
            }

        private:
            bool fail_next_ = true;
        };

        manager.allocators_[allocator_id] = std::make_unique<FailOnce>(bank_bytes);
    }
};
}  // namespace tt::tt_metal

namespace common_core_allocation_tests {
using namespace tt::tt_metal;
using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
using Regions = std::vector<std::pair<DeviceAddr, DeviceAddr>>;

constexpr DeviceAddr kAlignment = 64;
constexpr DeviceAddr kBase = 0x10000;
constexpr DeviceAddr kBankBytes = 4096;
constexpr DeviceAddr kMockPageSize = 1024;
constexpr AllocatorID kLockstep{0};
constexpr AllocatorID kBank0{1};
constexpr AllocatorID kBank1{2};
constexpr AllocatorID kBank2{3};
constexpr AllocatorID kBank3{4};

class ScopedEnvironmentVariable {
public:
    ScopedEnvironmentVariable(const char* name, const char* value) : name_(name) {
        if (const char* previous = std::getenv(name)) {
            previous_ = previous;
        }
        status_ = setenv(name, value, 1);
    }

    ~ScopedEnvironmentVariable() {
        if (previous_) {
            setenv(name_.c_str(), previous_->c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }

    bool valid() const { return status_ == 0; }

private:
    std::string name_;
    std::optional<std::string> previous_;
    int status_ = -1;
};

BankManager::AllocatorDependencies dependencies(uint32_t banks) {
    std::unordered_map<AllocatorID, ttsl::SmallVector<AllocatorID>> graph;
    ttsl::SmallVector<AllocatorID> lockstep;
    for (uint32_t id = 1; id <= banks; ++id) {
        lockstep.push_back(AllocatorID{id});
        graph[AllocatorID{id}] = {kLockstep};
    }
    graph[kLockstep] = std::move(lockstep);
    return BankManager::AllocatorDependencies{graph};
}

struct CommonBanks {
    uint32_t bankCount;
    CoreRangeSet grid;
    BankManager manager;

    explicit CommonBanks(uint32_t count = 4, DeviceAddr bytes = kBankBytes) :
        bankCount(count),
        grid(CoreRange(CoreCoord(0, 0), CoreCoord(count - 1, 0))),
        manager(BufferType::L1, std::vector<int64_t>(count, 0), bytes,
                kAlignment, kAlignment, kBase, false, dependencies(count)) {}

    DeviceAddr one(AllocatorID bank, DeviceAddr bytes, bool bottomUp = true) {
        return manager.allocate_buffer(bytes, bytes, bottomUp, grid, 1, bank);
    }

    DeviceAddr common(const std::vector<AllocatorID>& banks, DeviceAddr bytes,
                      bool bottomUp = true, const Regions& extra = {}) {
        return manager.allocate_buffer_on_banks(bytes, bytes, bottomUp, grid,
                                                banks, extra);
    }

    Regions regions(AllocatorID bank) const {
        return manager.extract_state(bank).allocated_regions;
    }

    std::vector<Regions> snapshot() const {
        std::vector<Regions> result;
        for (uint32_t id = 0; id <= bankCount; ++id)
            result.push_back(regions(AllocatorID{id}));
        return result;
    }

    void release(const std::vector<AllocatorID>& banks, DeviceAddr address) {
        for (auto bank : banks)
            manager.deallocate_buffer(address, bank);
    }
};

TEST(CommonCoreAllocation, DisjointGroupsReuseOneAddressWithoutGlobalReservation) {
    CommonBanks f;
    const auto first = f.common({kBank0, kBank1}, 512);
    const auto second = f.common({kBank2, kBank3}, 512);
    EXPECT_EQ(first, kBase);
    EXPECT_EQ(second, first);
    EXPECT_TRUE(f.regions(kLockstep).empty());
    for (auto bank : {kBank0, kBank1, kBank2, kBank3})
        EXPECT_EQ(f.regions(bank), (Regions{{kBase, kBase + 512}}));
}

TEST(CommonCoreAllocation, OverlappingGroupsReserveSeparateSpans) {
    CommonBanks f;
    const auto first = f.common({kBank0, kBank1}, 512);
    const auto second = f.common({kBank1, kBank2}, 512);
    EXPECT_EQ(first, kBase);
    EXPECT_EQ(second, kBase + 512);
    EXPECT_EQ(f.regions(kBank0), (Regions{{kBase, kBase + 512}}));
    EXPECT_EQ(f.regions(kBank1), (Regions{{kBase, kBase + 1024}}));
    EXPECT_EQ(f.regions(kBank2), (Regions{{kBase + 512, kBase + 1024}}));
    EXPECT_TRUE(f.regions(kBank3).empty());
    EXPECT_TRUE(f.regions(kLockstep).empty());
}

TEST(CommonCoreAllocation, FullNonmemberAndHoleyMembershipRemainIndependent) {
    CommonBanks f;
    ASSERT_EQ(f.one(kBank1, kBankBytes), kBase);
    EXPECT_EQ(f.common({kBank0, kBank2}, 512), kBase);
    EXPECT_EQ(f.regions(kBank1), (Regions{{kBase, kBase + kBankBytes}}));
    EXPECT_TRUE(f.regions(kBank3).empty());
    EXPECT_TRUE(f.regions(kLockstep).empty());
}

TEST(CommonCoreAllocation, SelectedBanksExistingReservationsConstrainBothMembers) {
    CommonBanks f;
    ASSERT_EQ(f.one(kBank0, 512), kBase);
    ASSERT_EQ(f.one(kBank2, 1024), kBase);
    EXPECT_EQ(f.common({kBank0, kBank2}, 512), kBase + 1024);
    EXPECT_EQ(f.regions(kBank0),
              (Regions{{kBase, kBase + 512}, {kBase + 1024, kBase + 1536}}));
    EXPECT_EQ(f.regions(kBank2), (Regions{{kBase, kBase + 1536}}));
}

TEST(CommonCoreAllocation, ExistingAndLaterLockstepAllocationsAvoidTheGroup) {
    CommonBanks f;
    ASSERT_EQ(f.one(kLockstep, 512), kBase);
    EXPECT_EQ(f.common({kBank0, kBank2}, 512), kBase + 512);
    EXPECT_EQ(f.one(kLockstep, 512), kBase + 1024);
    EXPECT_EQ(f.regions(kLockstep),
              (Regions{{kBase, kBase + 512}, {kBase + 1024, kBase + 1536}}));
    EXPECT_TRUE(f.regions(kBank1).empty());
    EXPECT_TRUE(f.regions(kBank3).empty());
}

TEST(CommonCoreAllocation, AdditionalPersistentRangesConstrainTheCommonAddress) {
    CommonBanks f;
    // Unsorted overlapping external reservations must still exclude their union.
    const Regions extra{{kBase + 256, kBase + 768}, {kBase, kBase + 512}};
    EXPECT_EQ(f.common({kBank0, kBank2}, 512, true, extra), kBase + 768);
    // These external ranges are placement constraints, not newly owned blocks.
    EXPECT_EQ(f.regions(kBank0), (Regions{{kBase + 768, kBase + 1280}}));
    EXPECT_EQ(f.regions(kBank2), f.regions(kBank0));
    EXPECT_TRUE(f.regions(kLockstep).empty());
}

TEST(CommonCoreAllocation, TopDownPlacementUsesOneAlignedIntersection) {
    CommonBanks f;
    ASSERT_EQ(f.one(kBank2, 1024, false), kBase + kBankBytes - 1024);
    const auto address = f.common({kBank0, kBank2}, 512, false);
    EXPECT_EQ(address, kBase + kBankBytes - 1536);
    EXPECT_EQ(address % kAlignment, 0u);
    EXPECT_EQ(f.regions(kBank0), (Regions{{address, address + 512}}));
}

TEST(CommonCoreAllocation, UnalignedExternalBoundaryDoesNotProduceUnalignedBase) {
    CommonBanks f;
    EXPECT_EQ(f.common({kBank0, kBank1}, kAlignment, true,
                       {{kBase, kBase + kAlignment + 1}}),
              kBase + 2 * kAlignment);
}

TEST(CommonCoreAllocation, DifferentShrunkBankAperturesUseTheirActualIntersection) {
    CommonBanks f;
    // FreeListOpt currently supports shrinking the low end only.
    f.manager.shrink_size(1024, true, kBank2);
    EXPECT_EQ(f.common({kBank0, kBank2}, 512), kBase + 1024);
    EXPECT_EQ(f.regions(kBank0), (Regions{{kBase + 1024, kBase + 1536}}));
    EXPECT_EQ(f.regions(kBank2), f.regions(kBank0));
}

TEST(CommonCoreAllocation, NoCommonWindowFailsWithoutChangingAnyBank) {
    CommonBanks f;
    // Each member has 2 KiB free, but the free halves do not overlap.
    ASSERT_EQ(f.one(kBank0, 2048), kBase);
    ASSERT_EQ(f.one(kBank1, 2048, false), kBase + 2048);
    const auto before = f.snapshot();
    EXPECT_ANY_THROW(f.common({kBank0, kBank1}, 512));
    EXPECT_EQ(f.snapshot(), before);
    // Independent allocations still succeed on both banks after failed preflight.
    EXPECT_EQ(f.one(kBank0, 512), kBase + 2048);
    EXPECT_EQ(f.one(kBank1, 512), kBase);
}

TEST(CommonCoreAllocation, SmallLaterBankFailsWithoutPartialReservations) {
    CommonBanks f;
    f.manager.shrink_size(kBankBytes - kAlignment, true, kBank2);
    const auto before = f.snapshot();
    EXPECT_ANY_THROW(f.common({kBank0, kBank2}, 512));
    EXPECT_EQ(f.snapshot(), before);
    EXPECT_TRUE(f.regions(kBank0).empty());
}

TEST(CommonCoreAllocation, InvalidBankSelectionsAndGeometryFailBeforeMutation) {
    CommonBanks f;
    ASSERT_EQ(f.one(kBank0, 512), kBase);
    const std::vector<std::vector<AllocatorID>> invalid{
        {}, {kLockstep}, {kBank0, kLockstep}, {kBank0, kBank0},
        {kBank0, AllocatorID{5}}};
    for (const auto& banks : invalid) {
        const auto before = f.snapshot();
        EXPECT_ANY_THROW(f.common(banks, 512));
        EXPECT_EQ(f.snapshot(), before);
    }
    const DeviceAddr maximum = std::numeric_limits<DeviceAddr>::max();
    const std::vector<std::pair<DeviceAddr, DeviceAddr>> invalidGeometry{
        {0, 1}, {1, 0}, {193, 128}, {maximum, maximum}, {maximum / kAlignment + 1, 1}};
    for (const auto& [bytes, page] : invalidGeometry) {
        const auto before = f.snapshot();
        EXPECT_ANY_THROW(f.manager.allocate_buffer_on_banks(
            bytes, page, true, f.grid, {kBank0, kBank1}));
        EXPECT_EQ(f.snapshot(), before);
    }
}

TEST(CommonCoreAllocation, ReleasingOneGroupPreservesAnotherGroupsBanks) {
    CommonBanks f;
    const auto first = f.common({kBank0, kBank1}, 512);
    const auto second = f.common({kBank2, kBank3}, 512);
    ASSERT_EQ(first, second);
    f.release({kBank0, kBank1}, first);
    EXPECT_TRUE(f.regions(kBank0).empty());
    EXPECT_TRUE(f.regions(kBank1).empty());
    EXPECT_EQ(f.regions(kBank2), (Regions{{second, second + 512}}));
    EXPECT_EQ(f.regions(kBank3), f.regions(kBank2));
    EXPECT_EQ(f.common({kBank0, kBank1}, 512), first);
    // Global lockstep still sees the surviving per-bank reservations.
    EXPECT_EQ(f.one(kLockstep, 512), first + 512);
}

TEST(CommonCoreAllocation, EightDisjoint256KiBRowsDoNotStackAcrossAllBanks) {
    constexpr uint32_t banks = 16;
    constexpr DeviceAddr bankBytes = 1024 * 1024;
    constexpr DeviceAddr rowBytes = 256 * 1024;
    CommonBanks f(banks, bankBytes);
    for (uint32_t row = 0; row != 8; ++row) {
        const AllocatorID left{row * 2 + 1};
        const AllocatorID right{row * 2 + 2};
        EXPECT_EQ(f.common({left, right}, rowBytes), kBase);
        EXPECT_EQ(f.regions(left), (Regions{{kBase, kBase + rowBytes}}));
        EXPECT_EQ(f.regions(right), f.regions(left));
    }
    EXPECT_TRUE(f.regions(kLockstep).empty());
    // Every bank retains the other 3/4 of its capacity after all eight rows.
    for (uint32_t bank = 1; bank <= banks; ++bank)
        EXPECT_EQ(f.one(AllocatorID{bank}, bankBytes - rowBytes), kBase + rowBytes);
}

TEST(CommonCoreAllocation, LaterSelectedBankFailureRollsBackReservationsAndAllowsSameAddressRetry) {
    CommonBanks f;
    const std::vector<AllocatorID> selected{kBank1, kBank2};
    constexpr DeviceAddr size = 512;
    constexpr DeviceAddr page = 64;
    CommonCoreAllocationBankManagerTestAccess::fail_next_reservation(f.manager, kBank2.get(), kBankBytes);

    EXPECT_THROW(
        f.manager.allocate_buffer_on_banks(size, page, false, f.grid, selected),
        std::runtime_error);
    for (const auto bank : selected) {
        EXPECT_EQ(f.manager.get_statistics(bank).total_allocated_bytes, 0u);
        EXPECT_TRUE(f.manager.extract_state(bank).allocated_regions.empty());
    }

    const DeviceAddr retried = f.manager.allocate_buffer_on_banks(size, page, false, f.grid, selected);
    ASSERT_EQ(retried, kBase + kBankBytes - size);
    for (const auto bank : selected) {
        EXPECT_EQ(f.manager.get_statistics(bank).total_allocated_bytes, size);
    }
    EXPECT_EQ(f.manager.get_statistics(kBank3).total_allocated_bytes, 0u);

    for (const auto bank : selected) {
        f.manager.deallocate_buffer(retried, bank);
        EXPECT_EQ(f.manager.get_statistics(bank).total_allocated_bytes, 0u);
    }
}

TEST(CommonCoreAllocation, MockBufferCommonModeCoversSparseCoresAndReusesSelectedBanks) {
    ScopedEnvironmentVariable allocator_mode("TT_METAL_ALLOCATOR_MODE_HYBRID", "1");
    ASSERT_TRUE(allocator_mode.valid());

    const auto mock_cluster = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1);
    ASSERT_TRUE(mock_cluster.has_value());
    MetalEnv mock_env{MetalEnvDescriptor(*mock_cluster)};
    const auto mesh_shape = mock_env.get_system_mesh().shape();
    auto mesh_device = mock_env.create_mesh_device(distributed::MeshDeviceConfig(mesh_shape));
    ASSERT_EQ(mesh_device->num_devices(), 1u);
    auto devices = mesh_device->get_devices();
    ASSERT_EQ(devices.size(), 1u);
    IDevice* device = devices.front();
    ASSERT_GE(device->compute_with_storage_grid_size().x, 5u);

    const std::vector<CoreCoord> selected{{0, 0}, {2, 0}, {4, 0}};
    const std::vector<CoreCoord> holes{{1, 0}, {3, 0}};
    auto make_buffer = [device](const std::vector<CoreCoord>& cores,
                                experimental::per_core_allocation::AddressMode mode) {
        std::vector<CoreRange> ranges;
        ranges.reserve(cores.size());
        for (const auto& core : cores) {
            ranges.emplace_back(core);
        }
        CoreRangeSet grid(std::move(ranges));
        const auto count = static_cast<uint32_t>(cores.size());
        const std::array<uint32_t, 2> shard_shape{32, 32};
        const std::array<uint32_t, 2> page_shape{32, 32};
        const std::array<uint32_t, 2> tensor_shape{count, 1};
        ShardSpecBuffer shard_spec(grid, shard_shape, ShardOrientation::ROW_MAJOR, page_shape, tensor_shape);
        BufferShardingArgs args(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
        experimental::per_core_allocation::set_per_core_allocation(args, mode);
        return BufferImpl::create(
            device, kMockPageSize * count, kMockPageSize, BufferType::L1, args);
    };

    using AddressMode = experimental::per_core_allocation::AddressMode;
    auto common = make_buffer(selected, AddressMode::Common);
    ASSERT_TRUE(common->is_allocated());
    const auto& addresses = experimental::per_core_allocation::get_per_core_addresses(*common);
    EXPECT_EQ(experimental::per_core_allocation::get_address_mode(*common), AddressMode::Common);
    ASSERT_EQ(addresses.size(), selected.size());
    const DeviceAddr common_address =
        experimental::per_core_allocation::get_per_core_address(*common, selected.front());
    for (const auto& core : selected) {
        EXPECT_EQ(experimental::per_core_allocation::get_per_core_address(*common, core), common_address);
    }
    for (const auto& core : holes) {
        EXPECT_EQ(addresses.count(core), 0u);
    }

    auto hole_allocation = make_buffer({holes.front()}, AddressMode::Independent);
    EXPECT_EQ(
        experimental::per_core_allocation::get_per_core_address(*hole_allocation, holes.front()), common_address);

    common.reset();
    auto reused = make_buffer(selected, AddressMode::Common);
    ASSERT_TRUE(reused->is_allocated());
    for (const auto& core : selected) {
        EXPECT_EQ(experimental::per_core_allocation::get_per_core_address(*reused, core), common_address);
    }

    reused.reset();
    auto reserve_pages = [device](CoreCoord core, uint32_t pages) {
        const CoreRangeSet grid(core);
        const std::array<uint32_t, 2> shard_shape{32 * pages, 32};
        const std::array<uint32_t, 2> page_shape{32, 32};
        const std::array<uint32_t, 2> tensor_shape{pages, 1};
        BufferShardingArgs args(
            ShardSpecBuffer(grid, shard_shape, ShardOrientation::ROW_MAJOR, page_shape, tensor_shape),
            TensorMemoryLayout::HEIGHT_SHARDED);
        experimental::per_core_allocation::set_per_core_allocation(args, AddressMode::Independent);
        return BufferImpl::create(device, pages * kMockPageSize, kMockPageSize, BufferType::L1, args);
    };
    auto one_page_reservation = reserve_pages(selected[0], 1);
    auto two_page_reservation = reserve_pages(selected[1], 2);
    auto independent = make_buffer(selected, AddressMode::Independent);
    ASSERT_TRUE(independent->is_allocated());
    const auto& independent_addresses = experimental::per_core_allocation::get_per_core_addresses(*independent);
    ASSERT_EQ(independent_addresses.size(), selected.size());
    EXPECT_NE(independent_addresses.at(selected[0]), independent_addresses.at(selected[1]));
    EXPECT_NE(independent_addresses.at(selected[0]), independent_addresses.at(selected[2]));
    EXPECT_NE(independent_addresses.at(selected[1]), independent_addresses.at(selected[2]));
}

TEST(CommonCoreAllocation, MockBufferCommonModePadsUnalignedPageSizePerSelectedBank) {
    ScopedEnvironmentVariable allocator_mode("TT_METAL_ALLOCATOR_MODE_HYBRID", "1");
    ASSERT_TRUE(allocator_mode.valid());

    const auto mock_cluster = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1);
    ASSERT_TRUE(mock_cluster.has_value());
    MetalEnv mock_env{MetalEnvDescriptor(*mock_cluster)};
    auto mesh_device = mock_env.create_mesh_device(
        distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
    auto* device = mesh_device->get_devices().front();

    const std::vector<CoreCoord> selected{{0, 0}, {2, 0}, {4, 0}};
    std::vector<CoreRange> ranges;
    for (const auto& core : selected) {
        ranges.emplace_back(core);
    }
    constexpr DeviceAddr page_size = 1000;
    const std::array<uint32_t, 2> shard_shape{32, 32};
    const std::array<uint32_t, 2> page_shape{32, 32};
    const std::array<uint32_t, 2> tensor_shape{3, 1};
    BufferShardingArgs args(
        ShardSpecBuffer(
            CoreRangeSet(std::move(ranges)), shard_shape, ShardOrientation::ROW_MAJOR, page_shape, tensor_shape),
        TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(
        args, experimental::per_core_allocation::AddressMode::Common);

    auto allocated_ranges = [device, &selected]() {
        std::vector<Regions> result;
        for (const auto& core : selected) {
            const auto& bank_ids = device->allocator_impl()->get_bank_ids_from_logical_core(BufferType::L1, core);
            if (bank_ids.size() != 1) {
                ADD_FAILURE() << "Expected one L1 bank for each selected core";
                return std::vector<Regions>{};
            }
            result.push_back(device->allocator_impl()->get_l1_allocated_ranges(L1BankId{bank_ids.front()}));
        }
        return result;
    };
    auto reserved_bytes = [](const Regions& ranges) {
        DeviceAddr bytes = 0;
        for (const auto& [begin, end] : ranges) {
            bytes += end - begin;
        }
        return bytes;
    };
    const auto before = allocated_ranges();
    auto buffer = BufferImpl::create(
        device, page_size * selected.size(), page_size, BufferType::L1, args);
    ASSERT_TRUE(buffer->is_allocated());
    EXPECT_EQ(buffer->aligned_page_size(), 1008u);
    EXPECT_EQ(buffer->aligned_size_per_bank(), 1008u);
    const auto address = experimental::per_core_allocation::get_per_core_address(*buffer, selected.front());
    EXPECT_EQ(address % device->allocator_impl()->get_alignment(BufferType::L1), 0u);

    const auto after = allocated_ranges();
    ASSERT_EQ(after.size(), before.size());
    const DeviceAddr alignment = device->allocator()->get_alignment(BufferType::DRAM);
    const DeviceAddr expected_reservation =
        ((buffer->aligned_size_per_bank() + alignment - 1) / alignment) * alignment;
    for (size_t index = 0; index < after.size(); ++index) {
        EXPECT_EQ(reserved_bytes(after[index]) - reserved_bytes(before[index]), expected_reservation);
        EXPECT_EQ(experimental::per_core_allocation::get_per_core_address(*buffer, selected[index]), address);
    }
}

TEST(CommonCoreAllocation, MockMeshBufferCommonModeExtractsAddressesPerDevice) {
    ScopedEnvironmentVariable allocator_mode("TT_METAL_ALLOCATOR_MODE_HYBRID", "1");
    ASSERT_TRUE(allocator_mode.valid());

    const auto mock_cluster = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 2);
    ASSERT_TRUE(mock_cluster.has_value());
    MetalEnv mock_env{MetalEnvDescriptor(*mock_cluster)};
    auto mesh_device = mock_env.create_mesh_device(
        distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
    ASSERT_EQ(mesh_device->num_devices(), 2u);
    ASSERT_EQ(mesh_device->shape().mesh_size(), 2u);

    const std::vector<CoreCoord> selected{{0, 0}, {2, 0}, {4, 0}};
    const std::vector<CoreCoord> holes{{1, 0}, {3, 0}};
    auto devices = mesh_device->get_view().get_devices();
    ASSERT_EQ(devices.size(), 2u);
    for (auto* device : devices) {
        ASSERT_GE(device->compute_with_storage_grid_size().x, 5u);
    }

    auto args = [&] {
        std::vector<CoreRange> ranges;
        for (const auto& core : selected) {
            ranges.emplace_back(core);
        }
        const CoreRangeSet grid(std::move(ranges));
        const auto count = static_cast<uint32_t>(selected.size());
        const std::array<uint32_t, 2> shard_shape{32, 32};
        const std::array<uint32_t, 2> page_shape{32, 32};
        const std::array<uint32_t, 2> tensor_shape{count, 1};
        BufferShardingArgs result(
            ShardSpecBuffer(grid, shard_shape, ShardOrientation::ROW_MAJOR, page_shape, tensor_shape),
            TensorMemoryLayout::HEIGHT_SHARDED);
        experimental::per_core_allocation::set_per_core_allocation(
            result, experimental::per_core_allocation::AddressMode::Common);
        return result;
    }();
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = kMockPageSize,
        .buffer_type = BufferType::L1,
        .sharding_args = args,
    };
    const distributed::MeshBufferConfig mesh_config =
        distributed::ReplicatedBufferConfig{.size = kMockPageSize * selected.size()};
    auto buffer = distributed::MeshBuffer::create(mesh_config, local_config, mesh_device.get());

    for (const auto& coordinate : distributed::MeshCoordinateRange(mesh_device->shape())) {
        auto* local_buffer = buffer->get_device_buffer(coordinate);
        ASSERT_NE(local_buffer, nullptr);
        EXPECT_EQ(local_buffer->device(), mesh_device->impl().get_device(coordinate));
        EXPECT_EQ(
            experimental::per_core_allocation::get_address_mode(*local_buffer),
            experimental::per_core_allocation::AddressMode::Common);
        const auto& addresses = experimental::per_core_allocation::get_per_core_addresses(*local_buffer);
        ASSERT_EQ(addresses.size(), selected.size());
        const DeviceAddr common_address =
            experimental::per_core_allocation::get_per_core_address(*local_buffer, selected[0]);
        for (const auto& core : selected) {
            EXPECT_EQ(experimental::per_core_allocation::get_per_core_address(*local_buffer, core), common_address);
        }
        for (const auto& core : holes) {
            EXPECT_EQ(addresses.count(core), 0u);
        }
    }
}

TEST(CommonCoreAllocation, MockMeshBufferLaterDeviceFailureReleasesEarlierDeviceReservations) {
    ScopedEnvironmentVariable allocator_mode("TT_METAL_ALLOCATOR_MODE_HYBRID", "1");
    ASSERT_TRUE(allocator_mode.valid());

    const auto mock_cluster = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 2);
    ASSERT_TRUE(mock_cluster.has_value());
    MetalEnv mock_env{MetalEnvDescriptor(*mock_cluster)};
    auto mesh_device = mock_env.create_mesh_device(
        distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
    ASSERT_EQ(mesh_device->num_devices(), 2u);

    const auto coordinates = distributed::MeshCoordinateRange(mesh_device->shape());
    auto coord = coordinates.begin();
    ASSERT_NE(coord, coordinates.end());
    const auto first_coordinate = *coord++;
    ASSERT_NE(coord, coordinates.end());
    const auto later_coordinate = *coord;
    auto* first_device = mesh_device->impl().get_device(first_coordinate);
    auto* later_device = mesh_device->impl().get_device(later_coordinate);
    ASSERT_NE(first_device, nullptr);
    ASSERT_NE(later_device, nullptr);
    ASSERT_GE(first_device->compute_with_storage_grid_size().x, 1u);
    ASSERT_GE(later_device->compute_with_storage_grid_size().x, 1u);

    const CoreCoord selected_core{0, 0};
    const std::vector<CoreCoord> selected{{0, 0}, {2, 0}, {4, 0}};
    auto selected_bank_ranges = [&](IDevice* device) {
        std::vector<Regions> result;
        for (const auto& core : selected) {
            const auto& ids = device->allocator_impl()->get_bank_ids_from_logical_core(BufferType::L1, core);
            if (ids.size() != 1) {
                ADD_FAILURE() << "Expected one L1 bank for each selected core";
                return std::vector<Regions>{};
            }
            result.push_back(device->allocator_impl()->get_l1_allocated_ranges(L1BankId{ids.front()}));
        }
        return result;
    };
    const auto first_ranges_before = selected_bank_ranges(first_device);
    const auto later_ranges_before_hog = selected_bank_ranges(later_device);
    const auto bank_ids = later_device->allocator_impl()->get_bank_ids_from_logical_core(BufferType::L1, selected_core);
    ASSERT_EQ(bank_ids.size(), 1u);
    const DeviceAddr bank_bytes = later_device->allocator_impl()->get_bank_size(BufferType::L1);
    ASSERT_GT(bank_bytes, 2 * kMockPageSize);
    const DeviceAddr hog_size = (bank_bytes / kMockPageSize) * kMockPageSize;
    ASSERT_EQ(hog_size % kMockPageSize, 0u);
    ASSERT_LE(hog_size / kMockPageSize, std::numeric_limits<uint32_t>::max() / 32);
    const auto hog_pages = static_cast<uint32_t>(hog_size / kMockPageSize);
    const std::array<uint32_t, 2> shard_shape{32 * hog_pages, 32};
    const std::array<uint32_t, 2> page_shape{32, 32};
    const std::array<uint32_t, 2> tensor_shape{hog_pages, 1};
    BufferShardingArgs hog_args(
        ShardSpecBuffer(
            CoreRangeSet(selected_core),
            shard_shape,
            ShardOrientation::ROW_MAJOR,
            page_shape,
            tensor_shape),
        TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(
        hog_args, experimental::per_core_allocation::AddressMode::Independent);
    auto hog = BufferImpl::create(later_device, hog_size, kMockPageSize, BufferType::L1, hog_args);
    const auto later_ranges_with_hog = selected_bank_ranges(later_device);
    auto reserved_bytes = [](const Regions& ranges) {
        DeviceAddr bytes = 0;
        for (const auto& [begin, end] : ranges) {
            bytes += end - begin;
        }
        return bytes;
    };
    ASSERT_TRUE(hog->is_allocated());
    ASSERT_EQ(hog->num_dev_pages(), hog_pages);
    ASSERT_EQ(hog->aligned_size_per_bank(), hog_size);
    ASSERT_EQ(later_ranges_with_hog.size(), later_ranges_before_hog.size());
    const DeviceAddr bytes_before_hog = reserved_bytes(later_ranges_before_hog.front());
    const DeviceAddr bytes_after_hog = reserved_bytes(later_ranges_with_hog.front());
    ASSERT_EQ(bytes_after_hog - bytes_before_hog, hog->aligned_size_per_bank());
    ASSERT_LE(hog->aligned_size_per_bank(), bank_bytes);
    ASSERT_LT(bank_bytes - hog->aligned_size_per_bank(), kMockPageSize);

    std::vector<CoreRange> ranges;
    for (const CoreCoord core : selected) {
        ranges.emplace_back(core);
    }
    BufferShardingArgs common_args(
        ShardSpecBuffer(
            CoreRangeSet(std::move(ranges)), shard_shape, ShardOrientation::ROW_MAJOR, page_shape, {3, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(
        common_args, experimental::per_core_allocation::AddressMode::Common);
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = kMockPageSize,
        .buffer_type = BufferType::L1,
        .sharding_args = common_args,
    };
    const distributed::MeshBufferConfig mesh_config =
        distributed::ReplicatedBufferConfig{.size = 3 * kMockPageSize};

    EXPECT_THROW(distributed::MeshBuffer::create(mesh_config, local_config, mesh_device.get()), std::runtime_error);
    EXPECT_EQ(selected_bank_ranges(first_device), first_ranges_before);
    EXPECT_EQ(selected_bank_ranges(later_device), later_ranges_with_hog);

    hog->impl().deallocate(*hog);
    EXPECT_EQ(selected_bank_ranges(later_device), later_ranges_before_hog);
    auto retry = distributed::MeshBuffer::create(mesh_config, local_config, mesh_device.get());
    for (const auto& coordinate : coordinates) {
        auto* local_buffer = retry->get_device_buffer(coordinate);
        ASSERT_NE(local_buffer, nullptr);
        EXPECT_EQ(local_buffer->device(), mesh_device->impl().get_device(coordinate));
        EXPECT_EQ(
            experimental::per_core_allocation::get_address_mode(*local_buffer),
            experimental::per_core_allocation::AddressMode::Common);
        const auto& addresses = experimental::per_core_allocation::get_per_core_addresses(*local_buffer);
        ASSERT_EQ(addresses.size(), 3u);
        const auto address = experimental::per_core_allocation::get_per_core_address(
            *local_buffer, CoreCoord{0, 0});
        EXPECT_EQ(experimental::per_core_allocation::get_per_core_address(
                      *local_buffer, CoreCoord{2, 0}),
                  address);
        EXPECT_EQ(experimental::per_core_allocation::get_per_core_address(
                      *local_buffer, CoreCoord{4, 0}),
                  address);
    }
}

TEST(CommonCoreAllocation, MeshBufferPerCoreSubDeviceSupportsCommonAndRejectsIndependent) {
    ScopedEnvironmentVariable allocator_mode("TT_METAL_ALLOCATOR_MODE_HYBRID", "1");
    ASSERT_TRUE(allocator_mode.valid());

    const auto mock_cluster = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1);
    ASSERT_TRUE(mock_cluster.has_value());
    MetalEnv mock_env{MetalEnvDescriptor(*mock_cluster)};
    auto mesh_device = mock_env.create_mesh_device(
        distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
    ASSERT_EQ(mesh_device->num_devices(), 1u);

    const std::vector<CoreCoord> selected{{0, 0}, {2, 0}, {4, 0}};
    std::vector<CoreRange> ranges;
    for (const auto& core : selected) {
        ranges.emplace_back(core);
    }
    const CoreRangeSet grid(std::move(ranges));
    const auto count = static_cast<uint32_t>(selected.size());
    const std::array<uint32_t, 2> shard_shape{32, 32};
    const std::array<uint32_t, 2> page_shape{32, 32};
    const std::array<uint32_t, 2> tensor_shape{count, 1};
    BufferShardingArgs args(
        ShardSpecBuffer(grid, shard_shape, ShardOrientation::ROW_MAJOR, page_shape, tensor_shape),
        TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(
        args, experimental::per_core_allocation::AddressMode::Common);

    const auto manager = mesh_device->create_sub_device_manager(
        {SubDevice(std::array{grid})}, 4 * kMockPageSize);
    const auto alternate_manager = mesh_device->create_sub_device_manager(
        {SubDevice(std::array{grid})}, 4 * kMockPageSize);
    mesh_device->load_sub_device_manager(manager);
    const distributed::MeshBufferConfig mesh_config =
        distributed::ReplicatedBufferConfig{.size = kMockPageSize * selected.size()};

    auto* device = mesh_device->impl().get_devices().front();
    struct AllocatorSnapshot {
        std::unordered_set<Buffer*> buffers;
        Statistics l1;
    };
    auto snapshot = [](Allocator* allocator) {
        return AllocatorSnapshot{allocator->get_allocated_buffers(), allocator->get_statistics(BufferType::L1)};
    };
    auto expect_unchanged = [&](Allocator* allocator, const AllocatorSnapshot& before) {
        const auto after = snapshot(allocator);
        EXPECT_EQ(after.buffers, before.buffers);
        EXPECT_EQ(after.l1.total_allocatable_size_bytes, before.l1.total_allocatable_size_bytes);
        EXPECT_EQ(after.l1.total_allocated_bytes, before.l1.total_allocated_bytes);
        EXPECT_EQ(after.l1.total_free_bytes, before.l1.total_free_bytes);
        EXPECT_EQ(after.l1.largest_free_block_bytes, before.l1.largest_free_block_bytes);
    };
    auto* device_allocator = device->allocator().get();
    auto* sub_device_allocator = mesh_device->allocator(SubDeviceId{0}).get();
    ASSERT_NE(device_allocator, nullptr);
    ASSERT_NE(sub_device_allocator, nullptr);
    const auto device_ranges_before = snapshot(device_allocator);
    const auto sub_device_ranges_before = snapshot(sub_device_allocator);

    using AddressMode = experimental::per_core_allocation::AddressMode;
    for (const auto mode : {AddressMode::Common, AddressMode::Independent}) {
        auto mode_args = args;
        experimental::per_core_allocation::set_per_core_allocation(mode_args, mode);
        const distributed::DeviceLocalBufferConfig local_config{
            .page_size = kMockPageSize,
            .buffer_type = BufferType::L1,
            .sharding_args = mode_args,
            .sub_device_id = SubDeviceId{0},
        };

        std::optional<std::string> rejection;
        try {
            auto buffer = distributed::MeshBuffer::create(mesh_config, local_config, mesh_device.get());
            if (mode == AddressMode::Common) {
                EXPECT_TRUE(buffer->is_allocated());
                auto* child = buffer->get_device_buffer(distributed::MeshCoordinate(0, 0));
                ASSERT_NE(child, nullptr);
                auto lease = mesh_device->impl().sub_device_l1_scope(SubDeviceId{0}, distributed::MeshCoordinate(0, 0)).acquire();
                EXPECT_EQ(child->impl().allocator_, &lease.allocator());
                EXPECT_NE(child->impl().allocator_, device->allocator_impl().get());
            } else {
                ADD_FAILURE() << "Independent sub-device MeshBuffer escaped rejection";
            }
            buffer->deallocate();
        } catch (const std::exception& error) {
            rejection = error.what();
        }
        if (mode == AddressMode::Common) {
            EXPECT_FALSE(rejection.has_value());
        } else {
            ASSERT_TRUE(rejection.has_value());
            EXPECT_NE(rejection->find("per-core allocation with sub-device-scoped allocator is unsupported"),
                      std::string::npos);
        }
        expect_unchanged(device_allocator, device_ranges_before);
        expect_unchanged(sub_device_allocator, sub_device_ranges_before);
        EXPECT_EQ(mesh_device->get_active_sub_device_manager_id(), manager);
    }

    mesh_device->load_sub_device_manager(alternate_manager);
    EXPECT_EQ(mesh_device->get_active_sub_device_manager_id(), alternate_manager);
    mesh_device->load_sub_device_manager(manager);
    EXPECT_EQ(mesh_device->get_active_sub_device_manager_id(), manager);
}

TEST(CommonCoreAllocation, MeshBufferPerCoreSubDeviceRejectsBeforeRemoteOnlyReturn) {
    ScopedEnvironmentVariable allocator_mode("TT_METAL_ALLOCATOR_MODE_HYBRID", "1");
    ASSERT_TRUE(allocator_mode.valid());
    const auto mock_cluster = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1);
    ASSERT_TRUE(mock_cluster.has_value());
    MetalEnv mock_env{MetalEnvDescriptor(*mock_cluster)};
    auto mesh_device = mock_env.create_mesh_device(distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));
    ASSERT_EQ(mesh_device->num_devices(), 1u);
    auto* device = mesh_device->impl().get_devices().front();
    const auto original_shape = mesh_device->shape();
    const auto original_fabric_ids = mesh_device->get_view().get_fabric_node_ids();
    const CoreRangeSet grid(CoreCoord{0, 0});
    const auto manager = mesh_device->create_sub_device_manager({SubDevice(std::array{grid})}, 4 * kMockPageSize);
    const auto alternate_manager =
        mesh_device->create_sub_device_manager({SubDevice(std::array{grid})}, 4 * kMockPageSize);
    mesh_device->load_sub_device_manager(manager);

    struct AllocatorSnapshot {
        std::unordered_set<Buffer*> buffers;
        Statistics l1;
    };
    const std::array<Allocator*, 3> allocators{
        device->allocator().get(), mesh_device->allocator().get(), mesh_device->allocator(SubDeviceId{0}).get()};
    std::vector<AllocatorSnapshot> before;
    for (auto* allocator : allocators) {
        ASSERT_NE(allocator, nullptr);
        before.push_back({allocator->get_allocated_buffers(), allocator->get_statistics(BufferType::L1)});
    }

    // A normal single-rank MockEnv is all-local. Exercise the actual empty-local
    // entry branch with an all-remote view of the same nonempty shape/fabric IDs.
    // The underlying view object is non-const; restore it before manager/teardown
    // operations, including unwinding after a failed assertion or exception.
    // Retain the mesh owner; ScopedDevices owns the local devices, not the view.
    struct ScopedRemoteOnlyView {
        std::shared_ptr<distributed::MeshDevice> owner;
        distributed::MeshDeviceView& view;
        distributed::MeshDeviceView saved;
        explicit ScopedRemoteOnlyView(const std::shared_ptr<distributed::MeshDevice>& mesh) :
            owner(mesh), view(const_cast<distributed::MeshDeviceView&>(owner->get_view())), saved(view) {
            view = distributed::MeshDeviceView(
                saved.shape(),
                std::vector<distributed::MaybeRemote<IDevice*>>(
                    saved.num_devices(), distributed::MaybeRemote<IDevice*>::remote()),
                saved.get_fabric_node_ids());
        }
        ~ScopedRemoteOnlyView() { view = std::move(saved); }
    };

    using AddressMode = experimental::per_core_allocation::AddressMode;
    for (const auto mode : {AddressMode::Common, AddressMode::Independent}) {
        SCOPED_TRACE(mode == AddressMode::Common ? "Common" : "Independent");
        BufferShardingArgs args(
            ShardSpecBuffer(
                grid,
                std::array<uint32_t, 2>{32, 32},
                ShardOrientation::ROW_MAJOR,
                std::array<uint32_t, 2>{32, 32},
                std::array<uint32_t, 2>{1, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
        experimental::per_core_allocation::set_per_core_allocation(args, mode);
        const distributed::DeviceLocalBufferConfig local_config{
            .page_size = kMockPageSize,
            .buffer_type = BufferType::L1,
            .sharding_args = args,
            .sub_device_id = SubDeviceId{0},
        };
        const distributed::MeshBufferConfig mesh_config = distributed::ReplicatedBufferConfig{.size = kMockPageSize};
        std::optional<std::string> rejection;
        {
            ScopedRemoteOnlyView remote_view(mesh_device);
            ASSERT_EQ(mesh_device->get_view().num_devices(), 1u);
            ASSERT_TRUE(mesh_device->get_view().get_devices().empty());
            ASSERT_TRUE(mesh_device->is_remote_only());
            try {
                // Release an erroneously accepted object while its remote view
                // is still installed; acceptance is always a test failure.
                auto accepted = distributed::MeshBuffer::create(mesh_config, local_config, mesh_device.get());
                ADD_FAILURE() << "per-core + sub_device_id escaped rejection on a remote-only mesh";
            } catch (const std::exception& error) {
                rejection = error.what();
            }
        }
        EXPECT_TRUE(rejection.has_value());
        if (rejection) {
            EXPECT_NE(
                rejection->find("per-core allocation with sub-device-scoped allocator is unsupported"),
                std::string::npos);
        }
        EXPECT_EQ(mesh_device->shape(), original_shape);
        EXPECT_EQ(mesh_device->get_view().get_fabric_node_ids(), original_fabric_ids);
        ASSERT_EQ(mesh_device->impl().get_devices(), std::vector<IDevice*>{device});
        EXPECT_FALSE(mesh_device->is_remote_only());
        EXPECT_TRUE(device->is_initialized());
        for (size_t index = 0; index < allocators.size(); ++index) {
            EXPECT_EQ(allocators[index]->get_allocated_buffers(), before[index].buffers);
            const auto after = allocators[index]->get_statistics(BufferType::L1);
            EXPECT_EQ(after.total_allocatable_size_bytes, before[index].l1.total_allocatable_size_bytes);
            EXPECT_EQ(after.total_allocated_bytes, before[index].l1.total_allocated_bytes);
            EXPECT_EQ(after.total_free_bytes, before[index].l1.total_free_bytes);
            EXPECT_EQ(after.largest_free_block_bytes, before[index].l1.largest_free_block_bytes);
        }
        EXPECT_EQ(mesh_device->get_active_sub_device_manager_id(), manager);
        EXPECT_NO_THROW(mesh_device->load_sub_device_manager(alternate_manager));
        EXPECT_EQ(mesh_device->get_active_sub_device_manager_id(), alternate_manager);
        EXPECT_NO_THROW(mesh_device->load_sub_device_manager(manager));
        EXPECT_EQ(mesh_device->get_active_sub_device_manager_id(), manager);
    }
}

TEST(CommonCoreAllocation, MeshBufferUsesSubDeviceMeshAllocatorWithinItsCapacity) {
    ScopedEnvironmentVariable allocator_mode("TT_METAL_ALLOCATOR_MODE_HYBRID", "1");
    ASSERT_TRUE(allocator_mode.valid());

    const auto mock_cluster = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1);
    ASSERT_TRUE(mock_cluster.has_value());
    MetalEnv mock_env{MetalEnvDescriptor(*mock_cluster)};
    auto mesh_device = mock_env.create_mesh_device(
        distributed::MeshDeviceConfig(mock_env.get_system_mesh().shape()));

    const CoreRangeSet grid(CoreRange({0, 0}, {2, 0}));
    constexpr DeviceAddr local_l1_size = 4 * kMockPageSize;
    const auto manager = mesh_device->create_sub_device_manager(
        {SubDevice(std::array{grid})}, local_l1_size);
    mesh_device->load_sub_device_manager(manager);

    BufferShardingArgs args(
        ShardSpecBuffer(
            grid,
            std::array<uint32_t, 2>{32, 32},
            ShardOrientation::ROW_MAJOR,
            std::array<uint32_t, 2>{32, 32},
            std::array<uint32_t, 2>{3, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = kMockPageSize,
        .buffer_type = BufferType::L1,
        .sharding_args = args,
        .sub_device_id = SubDeviceId{0},
    };
    const distributed::MeshBufferConfig mesh_config =
        distributed::ReplicatedBufferConfig{.size = 3 * kMockPageSize};
    auto* scoped_allocator = mesh_device->allocator(SubDeviceId{0}).get();
    ASSERT_NE(scoped_allocator, nullptr);
    const auto initial_buffers = scoped_allocator->get_allocated_buffers();
    const auto initial_statistics = scoped_allocator->get_statistics(BufferType::L1);
    const DeviceAddr base = scoped_allocator->get_base_allocator_addr(HalMemType::L1);
    const DeviceAddr end = base + local_l1_size;
    auto create_mesh_buffer = [&] {
        return distributed::MeshBuffer::create(mesh_config, local_config, mesh_device.get());
    };
    auto expect_in_sub_device_capacity = [&](const std::shared_ptr<distributed::MeshBuffer>& buffer) {
        auto* backing = buffer->get_backing_buffer();
        ASSERT_NE(backing, nullptr);
        EXPECT_EQ(backing->device(), mesh_device.get());
        EXPECT_EQ(backing->allocator(), scoped_allocator);
        EXPECT_NE(backing->allocator(), mesh_device->allocator().get());
        EXPECT_TRUE(scoped_allocator->get_allocated_buffers().contains(backing));
        EXPECT_GE(backing->address(), base);
        EXPECT_LE(backing->address() + backing->aligned_size_per_bank(), end);
    };

    std::vector<std::shared_ptr<distributed::MeshBuffer>> buffers;
    for (size_t index = 0; index < 4; ++index) {
        buffers.push_back(create_mesh_buffer());
        expect_in_sub_device_capacity(buffers.back());
    }

    auto* device = mesh_device->impl().get_devices().front();
    ASSERT_NE(device, nullptr);
    auto* device_allocator = device->allocator().get();
    auto* device_allocator_impl = device->allocator_impl().get();
    ASSERT_NE(device_allocator, nullptr);
    ASSERT_NE(device_allocator_impl, nullptr);
    const auto device_buffers_before_pin = device_allocator->get_allocated_buffers();
    const auto device_stats_before_pin = device_allocator->get_statistics(BufferType::L1);
    const auto subdevice_buffers_before_pin = scoped_allocator->get_allocated_buffers();
    const auto subdevice_stats_before_pin = scoped_allocator->get_statistics(BufferType::L1);
    EXPECT_THROW(
        device_allocator_impl->pin_l1(
            buffers.front(), distributed::MeshCoordinate{0, 0}, CoreCoord{0, 0}, BufferRegion{0, 32}),
        std::runtime_error);
    EXPECT_TRUE(buffers.front()->is_allocated());
    EXPECT_EQ(device_allocator->get_allocated_buffers(), device_buffers_before_pin);
    EXPECT_EQ(scoped_allocator->get_allocated_buffers(), subdevice_buffers_before_pin);
    const auto device_stats_after_pin = device_allocator->get_statistics(BufferType::L1);
    EXPECT_EQ(device_stats_after_pin.total_allocated_bytes, device_stats_before_pin.total_allocated_bytes);
    EXPECT_EQ(device_stats_after_pin.total_free_bytes, device_stats_before_pin.total_free_bytes);
    const auto subdevice_stats_after_pin = scoped_allocator->get_statistics(BufferType::L1);
    EXPECT_EQ(subdevice_stats_after_pin.total_allocated_bytes, subdevice_stats_before_pin.total_allocated_bytes);
    EXPECT_EQ(subdevice_stats_after_pin.total_free_bytes, subdevice_stats_before_pin.total_free_bytes);

    const auto full_buffers = scoped_allocator->get_allocated_buffers();
    const auto full_statistics = scoped_allocator->get_statistics(BufferType::L1);
    EXPECT_THROW(create_mesh_buffer(), std::runtime_error);
    EXPECT_EQ(scoped_allocator->get_allocated_buffers(), full_buffers);
    const auto after_failure = scoped_allocator->get_statistics(BufferType::L1);
    EXPECT_EQ(after_failure.total_allocatable_size_bytes, full_statistics.total_allocatable_size_bytes);
    EXPECT_EQ(after_failure.total_allocated_bytes, full_statistics.total_allocated_bytes);
    EXPECT_EQ(after_failure.total_free_bytes, full_statistics.total_free_bytes);
    EXPECT_EQ(after_failure.largest_free_block_bytes, full_statistics.largest_free_block_bytes);

    buffers.back()->deallocate();
    buffers.pop_back();
    auto retry = create_mesh_buffer();
    expect_in_sub_device_capacity(retry);
    buffers.push_back(std::move(retry));

    for (const auto& buffer : buffers) {
        buffer->deallocate();
    }
    EXPECT_EQ(scoped_allocator->get_allocated_buffers(), initial_buffers);
    const auto final_statistics = scoped_allocator->get_statistics(BufferType::L1);
    EXPECT_EQ(final_statistics.total_allocatable_size_bytes, initial_statistics.total_allocatable_size_bytes);
    EXPECT_EQ(final_statistics.total_allocated_bytes, initial_statistics.total_allocated_bytes);
    EXPECT_EQ(final_statistics.total_free_bytes, initial_statistics.total_free_bytes);
    EXPECT_EQ(final_statistics.largest_free_block_bytes, initial_statistics.largest_free_block_bytes);
}

TEST(CommonCoreAllocation, CommonAllocationPinBlocksDeallocationAndRetainsItsSubrange) {
    ScopedEnvironmentVariable allocator_mode("TT_METAL_ALLOCATOR_MODE_HYBRID", "1");
    ASSERT_TRUE(allocator_mode.valid());

    const auto mock_cluster = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1);
    ASSERT_TRUE(mock_cluster.has_value());
    MetalEnv mock_env{MetalEnvDescriptor(*mock_cluster)};
    const auto mesh_shape = mock_env.get_system_mesh().shape();
    auto mesh_device = mock_env.create_mesh_device(distributed::MeshDeviceConfig(mesh_shape));
    auto* device = mesh_device->get_devices().front();

    const CoreCoord core{0, 0};
    BufferShardingArgs args(
        ShardSpecBuffer(
            CoreRangeSet(core),
            std::array<uint32_t, 2>{32, 32},
            ShardOrientation::ROW_MAJOR,
            std::array<uint32_t, 2>{32, 32},
            std::array<uint32_t, 2>{1, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(
        args, experimental::per_core_allocation::AddressMode::Common);
    auto buffer = BufferImpl::create(device, kMockPageSize, kMockPageSize, BufferType::L1, args);
    auto& allocator = *device->allocator_impl();
    using Pin = decltype(allocator.pin_l1(buffer, core, BufferRegion{32, 64}));
    std::optional<Pin> pin(allocator.pin_l1(buffer, core, BufferRegion{32, 64}));
    const auto base = experimental::per_core_allocation::get_per_core_address(*buffer, core);
    auto view = pin->view();
    auto inspection = view.inspect();
    ASSERT_TRUE(inspection.has_value());
    EXPECT_EQ(&inspection->buffer(), buffer.get());
    EXPECT_EQ(inspection->device(), device);
    EXPECT_EQ(inspection->core(), core);
    EXPECT_EQ(inspection->begin(), base + 32);
    EXPECT_EQ(inspection->end(), base + 96);
    EXPECT_TRUE(inspection->live());

    EXPECT_THROW(buffer->impl().deallocate(*buffer), std::runtime_error);
    EXPECT_TRUE(buffer->is_allocated());
    inspection.reset();
    pin.reset();
    EXPECT_FALSE(view.inspect().has_value());
    EXPECT_NO_THROW(buffer->impl().deallocate(*buffer));
    EXPECT_FALSE(buffer->is_allocated());
}

} // namespace common_core_allocation_tests
