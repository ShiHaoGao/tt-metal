// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_device_view.hpp>
#include <tt-metalium/sub_device.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"

namespace common_subdevice_allocation_tests {
using namespace tt::tt_metal;
namespace per_core = experimental::per_core_allocation;
using AddressMode = per_core::AddressMode;
using MeshBuffer = distributed::MeshBuffer;
using Coordinate = distributed::MeshCoordinate;
using Ranges = std::vector<std::pair<DeviceAddr, DeviceAddr>>;
constexpr DeviceAddr kPage = 1024;

class HybridMode {
public:
    HybridMode() {
        if (const auto* old = std::getenv("TT_METAL_ALLOCATOR_MODE_HYBRID")) {
            previous_ = old;
        }
        status_ = setenv("TT_METAL_ALLOCATOR_MODE_HYBRID", "1", 1);
    }
    ~HybridMode() {
        if (previous_) {
            setenv("TT_METAL_ALLOCATOR_MODE_HYBRID", previous_->c_str(), 1);
        } else {
            unsetenv("TT_METAL_ALLOCATOR_MODE_HYBRID");
        }
    }
    bool valid() const { return status_ == 0; }

private:
    std::optional<std::string> previous_;
    int status_ = -1;
};

class CommonSubDeviceAllocation : public ::testing::Test {
protected:
    struct Snapshot {
        AllocatorImpl* owner;
        std::unordered_set<Buffer*> buffers;
        Statistics statistics;
        Ranges all_ranges;
        std::vector<std::pair<L1BankId, Ranges>> ranges;
    };

    static CoreRangeSet grid(const std::vector<CoreCoord>& cores) {
        std::vector<CoreRange> ranges;
        for (const auto& core : cores) {
            ranges.emplace_back(core);
        }
        return CoreRangeSet(std::move(ranges));
    }

    static BufferShardingArgs sharding(
        const std::vector<CoreCoord>& cores, uint32_t pages, std::optional<AddressMode> mode) {
        BufferShardingArgs result(
            ShardSpecBuffer(
                grid(cores), std::array<uint32_t, 2>{pages, 1}, ShardOrientation::ROW_MAJOR,
                std::array<uint32_t, 2>{1, 1},
                std::array<uint32_t, 2>{pages * static_cast<uint32_t>(cores.size()), 1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
        if (mode) {
            per_core::set_per_core_allocation(result, *mode);
        }
        return result;
    }

    void initialize(uint32_t chips = 1, bool split_groups = false, DeviceAddr local_bytes = 4 * kPage) {
        ASSERT_TRUE(hybrid.valid());
        // The executable must start in fast-dispatch mode. Do not hide an
        // inherited slow-dispatch setting or turn discovery failure into RED.
        ASSERT_EQ(std::getenv("TT_METAL_SLOW_DISPATCH_MODE"), nullptr);
        const auto descriptor = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, chips);
        ASSERT_TRUE(descriptor.has_value());
        env = std::make_unique<MetalEnv>(MetalEnvDescriptor(*descriptor));
        mesh = env->create_mesh_device(distributed::MeshDeviceConfig(env->get_system_mesh().shape()));
        ASSERT_EQ(mesh->num_devices(), chips);
        for (const auto& coordinate : distributed::MeshCoordinateRange(mesh->shape())) {
            ASSERT_TRUE(mesh->impl().is_local(coordinate));
            coordinates.push_back(coordinate);
            physical.push_back(mesh->impl().get_device(coordinate));
        }
        ASSERT_EQ(physical.size(), chips);

        // Select real mapped banks on every physical chip. Nonzero, separated
        // global bank IDs expose a subdevice implementation that assumes 1..N.
        const auto worker_grid = mesh->allocator_impl()->get_config().compute_grid;
        for (const auto& core : corerange_to_cores(worker_grid, std::nullopt, true)) {
            if (core.x % 2 != 0 || core.y % 2 != 0) {
                continue;
            }
            bool usable = true;
            for (auto* device : physical) {
                auto& allocator = *device->allocator_impl();
                const auto* ids = allocator.find_bank_ids(BufferType::L1, core);
                if (!ids || ids->size() != 1 || ids->front() == 0) {
                    usable = false;
                    break;
                }
                for (const auto& previous : cores) {
                    const auto other = allocator.get_bank_ids_from_logical_core(BufferType::L1, previous).front();
                    if (ids->front() == other || ids->front() + 1 == other || other + 1 == ids->front()) {
                        usable = false;
                    }
                }
            }
            if (usable) {
                cores.push_back(core);
            }
            if (cores.size() == 6) {
                break;
            }
        }
        ASSERT_EQ(cores.size(), 6u) << "Mock topology cannot supply six sparse nonzero bank IDs";
        groups = split_groups ? std::vector<std::vector<CoreCoord>>{{cores[0], cores[1]}, {cores[2], cores[3]}}
                              : std::vector<std::vector<CoreCoord>>{{cores[0], cores[1], cores[2], cores[3]}};
        std::vector<SubDevice> definitions;
        for (const auto& group : groups) {
            definitions.emplace_back(std::array{grid(group)});
        }
        manager = mesh->create_sub_device_manager(definitions, local_bytes);
        alternate = mesh->create_sub_device_manager(definitions, local_bytes);
        mesh->load_sub_device_manager(*manager);
        ASSERT_EQ(mesh->get_active_sub_device_manager_id(), *manager);
        for (uint8_t id = 0; id < groups.size(); ++id) {
            auto lease = mesh->impl().sub_device_l1_scope(SubDeviceId{id}, coordinates.front()).acquire();
            auto& scoped = lease.allocator();
            EXPECT_EQ(scoped.get_worker_l1_size() - scoped.get_base_allocator_addr(HalMemType::L1), local_bytes);
            for (const auto& core : groups[id]) {
                EXPECT_EQ(scoped.get_bank_ids_from_logical_core(BufferType::L1, core),
                          mesh->allocator_impl()->get_bank_ids_from_logical_core(BufferType::L1, core));
            }
        }
    }

    std::shared_ptr<MeshBuffer> common(
        const std::vector<CoreCoord>& selected, uint32_t pages = 1, SubDeviceId id = SubDeviceId{0},
        AddressMode mode = AddressMode::Common, DeviceAddr page_size = kPage) {
        const distributed::DeviceLocalBufferConfig local{
            .page_size = page_size,
            .buffer_type = BufferType::L1,
            .sharding_args = sharding(selected, pages, mode),
            .bottom_up = true,
            .sub_device_id = id,
        };
        return MeshBuffer::create(
            distributed::ReplicatedBufferConfig{page_size * pages * selected.size()}, local, mesh.get());
    }

    std::shared_ptr<Buffer> physical_allocation(
        size_t chip, const std::vector<CoreCoord>& selected, DeviceAddr bytes,
        std::optional<AddressMode> mode = AddressMode::Common) {
        // This is the owning overload: no explicit address and no deprecated
        // physical Device subdevice id. The requested address is never forged.
        return BufferImpl::create(
            physical.at(chip), bytes * selected.size(), bytes, BufferType::L1,
            sharding(selected, 1, mode), true);
    }

    Ranges physical_ranges(size_t chip, const CoreCoord& core) const {
        auto& owner = *physical.at(chip)->allocator_impl();
        const auto& ids = owner.get_bank_ids_from_logical_core(BufferType::L1, core);
        EXPECT_EQ(ids.size(), 1u);
        return owner.get_l1_allocated_ranges(L1BankId{ids.at(0)});
    }

    std::pair<DeviceAddr, DeviceAddr> aperture(SubDeviceId id = SubDeviceId{0}, size_t chip = 0) const {
        auto lease = mesh->impl().sub_device_l1_scope(id, coordinates.at(chip)).acquire();
        auto& owner = lease.allocator();
        return {owner.get_base_allocator_addr(HalMemType::L1), owner.get_worker_l1_size()};
    }

    static Ranges clip(const Ranges& ranges, DeviceAddr begin, DeviceAddr end) {
        Ranges result;
        for (const auto& [first, last] : ranges) {
            if (first < end && last > begin) {
                result.emplace_back(std::max(first, begin), std::min(last, end));
            }
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    std::vector<Snapshot> snapshot() const {
        std::vector<AllocatorImpl*> owners{mesh->allocator_impl().get()};
        for (uint8_t id = 0; id < groups.size(); ++id) {
            owners.push_back(mesh->allocator_impl(SubDeviceId{id}).get());
            for (const auto& coordinate : coordinates) {
                auto lease = mesh->impl().sub_device_l1_scope(SubDeviceId{id}, coordinate).acquire();
                owners.push_back(&lease.allocator());
            }
        }
        for (auto* device : physical) {
            owners.push_back(device->allocator_impl().get());
        }
        std::vector<Snapshot> result;
        for (auto* owner : owners) {
            Snapshot entry{owner, owner->get_allocated_buffers(), owner->get_statistics(BufferType::L1),
                           owner->get_l1_allocated_ranges(), {}};
            for (const auto bank : owner->l1_bank_ids()) {
                entry.ranges.emplace_back(bank, owner->get_l1_allocated_ranges(bank));
            }
            result.push_back(std::move(entry));
        }
        return result;
    }

    void expect_unchanged(const std::vector<Snapshot>& before) const {
        for (const auto& entry : before) {
            SCOPED_TRACE(entry.owner);
            EXPECT_EQ(entry.owner->get_allocated_buffers(), entry.buffers);
            const auto now = entry.owner->get_statistics(BufferType::L1);
            EXPECT_EQ(now.total_allocatable_size_bytes, entry.statistics.total_allocatable_size_bytes);
            EXPECT_EQ(now.total_allocated_bytes, entry.statistics.total_allocated_bytes);
            EXPECT_EQ(now.total_free_bytes, entry.statistics.total_free_bytes);
            EXPECT_EQ(now.largest_free_block_bytes, entry.statistics.largest_free_block_bytes);
            EXPECT_EQ(entry.owner->get_l1_allocated_ranges(), entry.all_ranges);
            for (const auto& [key, ranges] : entry.ranges) {
                EXPECT_EQ(entry.owner->get_l1_allocated_ranges(key), ranges);
            }
        }
    }

    void expect_projection(
        const std::shared_ptr<MeshBuffer>& allocation, const std::vector<CoreCoord>& selected,
        SubDeviceId id = SubDeviceId{0}) const {
        ASSERT_NE(allocation, nullptr);
        ASSERT_TRUE(allocation->is_allocated());
        for (size_t chip = 0; chip < coordinates.size(); ++chip) {
            const auto [begin, end] = aperture(id, chip);
            auto* child = allocation->get_device_buffer(coordinates[chip]);
            ASSERT_NE(child, nullptr);
            EXPECT_EQ(child->device(), physical[chip]);
            EXPECT_TRUE(child->is_allocated());
            EXPECT_EQ(per_core::get_address_mode(*child), AddressMode::Common);
            const auto& addresses = per_core::get_per_core_addresses(*child);
            ASSERT_EQ(addresses.size(), selected.size());
            const auto base = per_core::get_per_core_address(*allocation, coordinates[chip], selected.front());
            EXPECT_GE(base, begin);
            EXPECT_LE(base + child->aligned_size_per_bank(), end);
            for (const auto& core : selected) {
                EXPECT_EQ(per_core::get_per_core_address(*allocation, coordinates[chip], core), base);
            }
            for (const auto& core : cores) {
                if (std::find(selected.begin(), selected.end(), core) == selected.end()) {
                    EXPECT_FALSE(addresses.contains(core));
                }
            }
        }
        // This public manager behavior proves that the real scoped owner knows
        // about the allocation, without dictating a scalar backing layout.
        bool rejected = false;
        try {
            mesh->load_sub_device_manager(*alternate);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        // Restore after a buggy acceptance so its recorded assertion failure
        // does not turn into unrelated cleanup against another active manager.
        if (!rejected) {
            EXPECT_NO_THROW(mesh->load_sub_device_manager(*manager));
        }
        EXPECT_TRUE(rejected) << "Live Common allocation was absent from manager ownership";
        EXPECT_EQ(mesh->get_active_sub_device_manager_id(), *manager);
    }

    void expect_switchable() const {
        ASSERT_NO_THROW(mesh->load_sub_device_manager(*alternate));
        EXPECT_EQ(mesh->get_active_sub_device_manager_id(), *alternate);
        ASSERT_NO_THROW(mesh->load_sub_device_manager(*manager));
        EXPECT_EQ(mesh->get_active_sub_device_manager_id(), *manager);
    }

    void require_supported() {
        std::shared_ptr<MeshBuffer> probe;
        ASSERT_NO_THROW(probe = common({cores[0], cores[1]}));
        ASSERT_TRUE(probe->is_allocated());
        ASSERT_NO_THROW(probe->deallocate());
    }

    // Real owning allocations preceding the scoped aperture remain live. This
    // allows physical allocator placement to reach the actual subdevice base;
    // it never shrinks or edits a free list to imitate scoped capacity.
    void reach_aperture(size_t chip, const std::vector<CoreCoord>& selected) {
        const auto [begin, end] = aperture();
        const auto physical_base = physical.at(chip)->allocator_impl()->get_base_allocator_addr(HalMemType::L1);
        ASSERT_GE(begin, physical_base);
        ASSERT_LE(end, physical.at(chip)->allocator_impl()->get_worker_l1_size());
        if (begin > physical_base) {
            auto prefix = physical_allocation(chip, selected, begin - physical_base);
            ASSERT_EQ(prefix->aligned_size_per_bank(), begin - physical_base);
            for (const auto& core : selected) {
                ASSERT_EQ(per_core::get_per_core_address(*prefix, core), physical_base);
            }
            prefixes.push_back(std::move(prefix));
        }
    }

    // Keep env alive longer than all meshes/allocations. No submesh or queue
    // ownership is fabricated, and each test uses only one real parent mesh.
    HybridMode hybrid;
    std::unique_ptr<MetalEnv> env;
    std::shared_ptr<distributed::MeshDevice> mesh;
    std::vector<std::shared_ptr<Buffer>> prefixes;
    std::vector<IDevice*> physical;
    std::vector<Coordinate> coordinates;
    std::vector<CoreCoord> cores;
    std::vector<std::vector<CoreCoord>> groups;
    std::optional<SubDeviceManagerId> manager;
    std::optional<SubDeviceManagerId> alternate;
};

TEST_F(CommonSubDeviceAllocation, SparseBanksUseActualSubdeviceOwnerOnUnitMesh) {
    ASSERT_NO_FATAL_FAILURE(initialize());
    const auto before = snapshot();
    std::shared_ptr<MeshBuffer> allocation;
    ASSERT_NO_THROW(allocation = common({cores[0], cores[1]}));
    expect_projection(allocation, {cores[0], cores[1]});
    ASSERT_NO_THROW(allocation->deallocate());
    expect_unchanged(before);
    expect_switchable();
}

TEST_F(CommonSubDeviceAllocation, SparseBanksUseActualSubdeviceOwnerOnTwoLocalChips) {
    ASSERT_NO_FATAL_FAILURE(initialize(2, false, 2 * kPage));
    const std::vector<CoreCoord> selected{cores[0], cores[1]};
    const auto [begin, end] = aperture();
    ASSERT_EQ(end - begin, 2 * kPage);
    ASSERT_NO_FATAL_FAILURE(reach_aperture(0, selected));
    ASSERT_NO_FATAL_FAILURE(reach_aperture(1, selected));
    auto first_prefix = physical_allocation(0, selected, kPage);
    auto blocker_b = physical_allocation(0, selected, kPage);
    auto blocker_a = physical_allocation(1, selected, kPage);
    for (const auto& core : selected) {
        ASSERT_EQ(per_core::get_per_core_address(*first_prefix, core), begin);
        ASSERT_EQ(per_core::get_per_core_address(*blocker_b, core), begin + kPage);
        ASSERT_EQ(per_core::get_per_core_address(*blocker_a, core), begin);
    }
    first_prefix->impl().deallocate(*first_prefix);
    for (const auto& core : selected) {
        // These are the actual physical reservations clipped to the real
        // SubDeviceManager aperture: chip 0 has only A, chip 1 only B free.
        ASSERT_EQ(clip(physical_ranges(0, core), begin, end), (Ranges{{begin + kPage, end}}));
        ASSERT_EQ(clip(physical_ranges(1, core), begin, end), (Ranges{{begin, begin + kPage}}));
    }
    const auto before = snapshot();
    std::shared_ptr<MeshBuffer> allocation;
    ASSERT_NO_THROW(allocation = common(selected));
    expect_projection(allocation, selected);
    for (const auto& core : selected) {
        EXPECT_EQ(per_core::get_per_core_address(*allocation, coordinates[0], core), begin);
        EXPECT_EQ(per_core::get_per_core_address(*allocation, coordinates[1], core), begin + kPage);
    }
    ASSERT_NO_THROW(allocation->deallocate());
    expect_unchanged(before);
    EXPECT_TRUE(blocker_a->is_allocated());
    EXPECT_TRUE(blocker_b->is_allocated());
    expect_switchable();
}

TEST_F(CommonSubDeviceAllocation, DisjointGroupsInsideOneSubdeviceReuseCapacity) {
    ASSERT_NO_FATAL_FAILURE(initialize());
    const auto before = snapshot();
    std::shared_ptr<MeshBuffer> first, second;
    ASSERT_NO_THROW(first = common({cores[0], cores[1]}, 4));
    ASSERT_NO_THROW(second = common({cores[2], cores[3]}, 4));
    expect_projection(first, {cores[0], cores[1]});
    expect_projection(second, {cores[2], cores[3]});
    const auto base = per_core::get_per_core_address(*first, coordinates[0], cores[0]);
    EXPECT_EQ(per_core::get_per_core_address(*second, coordinates[0], cores[2]), base);
    const auto full = snapshot();
    EXPECT_THROW(common({cores[1], cores[2]}), std::runtime_error);
    expect_unchanged(full);
    first->deallocate();
    ASSERT_NO_THROW(first = common({cores[0], cores[1]}, 4));
    EXPECT_EQ(per_core::get_per_core_address(*first, coordinates[0], cores[0]), base);
    EXPECT_EQ(per_core::get_per_core_address(*second, coordinates[0], cores[2]), base);
    first->deallocate();
    second->deallocate();
    expect_unchanged(before);
}

TEST_F(CommonSubDeviceAllocation, DisjointSubdevicesPreserveOtherReservationAfterFirstRelease) {
    ASSERT_NO_FATAL_FAILURE(initialize(1, true, 2 * kPage));
    const auto before = snapshot();
    std::shared_ptr<MeshBuffer> first, second;
    ASSERT_NO_THROW(first = common(groups[0], 2, SubDeviceId{0}));
    ASSERT_NO_THROW(second = common(groups[1], 2, SubDeviceId{1}));
    expect_projection(first, groups[0], SubDeviceId{0});
    expect_projection(second, groups[1], SubDeviceId{1});
    const auto base = per_core::get_per_core_address(*second, coordinates[0], groups[1][0]);
    EXPECT_EQ(per_core::get_per_core_address(*first, coordinates[0], groups[0][0]), base);
    first->deallocate();
    EXPECT_TRUE(second->is_allocated());
    EXPECT_EQ(per_core::get_per_core_address(*second, coordinates[0], groups[1][0]), base);
    const auto surviving = snapshot();
    EXPECT_THROW(common(groups[1], 1, SubDeviceId{1}), std::runtime_error);
    expect_unchanged(surviving);
    ASSERT_NO_THROW(first = common(groups[0], 2, SubDeviceId{0}));
    EXPECT_EQ(per_core::get_per_core_address(*first, coordinates[0], groups[0][0]), base);
    second->deallocate();
    first->deallocate();
    expect_unchanged(before);
}

TEST_F(CommonSubDeviceAllocation, DisjointSubdevicesPreserveOtherReservationAfterSecondRelease) {
    ASSERT_NO_FATAL_FAILURE(initialize(1, true, 2 * kPage));
    const auto before = snapshot();
    std::shared_ptr<MeshBuffer> first, second;
    ASSERT_NO_THROW(first = common(groups[0], 2, SubDeviceId{0}));
    ASSERT_NO_THROW(second = common(groups[1], 2, SubDeviceId{1}));
    expect_projection(first, groups[0], SubDeviceId{0});
    expect_projection(second, groups[1], SubDeviceId{1});
    const auto base = per_core::get_per_core_address(*first, coordinates[0], groups[0][0]);
    EXPECT_EQ(per_core::get_per_core_address(*second, coordinates[0], groups[1][0]), base);
    second->deallocate();
    EXPECT_TRUE(first->is_allocated());
    EXPECT_EQ(per_core::get_per_core_address(*first, coordinates[0], groups[0][0]), base);
    const auto surviving = snapshot();
    EXPECT_THROW(common(groups[0], 1, SubDeviceId{0}), std::runtime_error);
    expect_unchanged(surviving);
    ASSERT_NO_THROW(second = common(groups[1], 2, SubDeviceId{1}));
    EXPECT_EQ(per_core::get_per_core_address(*second, coordinates[0], groups[1][0]), base);
    first->deallocate();
    second->deallocate();
    expect_unchanged(before);
}

TEST_F(CommonSubDeviceAllocation, RejectsCoreOutsideSelectedSubdeviceWithoutMutation) {
    ASSERT_NO_FATAL_FAILURE(initialize());
    ASSERT_NO_FATAL_FAILURE(require_supported());
    const auto before = snapshot();
    EXPECT_THROW(common({cores[0], cores[4]}), std::runtime_error);
    expect_unchanged(before);
    expect_switchable();
}

TEST_F(CommonSubDeviceAllocation, RejectsInvalidSubdeviceIdWithoutMutation) {
    ASSERT_NO_FATAL_FAILURE(initialize());
    ASSERT_NO_FATAL_FAILURE(require_supported());
    const auto before = snapshot();
    EXPECT_THROW(common({cores[0], cores[1]}, 1, SubDeviceId{7}), std::runtime_error);
    expect_unchanged(before);
    expect_switchable();
}

TEST_F(CommonSubDeviceAllocation, IndependentSubdeviceRemainsExplicitlyUnsupported) {
    ASSERT_NO_FATAL_FAILURE(initialize());
    const auto before = snapshot();
    std::optional<std::string> diagnostic;
    try {
        auto rejected = common({cores[0], cores[1]}, 1, SubDeviceId{0}, AddressMode::Independent);
        ADD_FAILURE() << "Independent per-core subdevice allocation was accepted";
    } catch (const std::runtime_error& error) {
        diagnostic = error.what();
    }
    ASSERT_TRUE(diagnostic.has_value());
    EXPECT_NE(diagnostic->find("unsupported"), std::string::npos);
    expect_unchanged(before);
    const distributed::DeviceLocalBufferConfig local{
        .page_size = kPage,
        .buffer_type = BufferType::L1,
        .sharding_args = sharding({cores[0], cores[1]}, 1, AddressMode::Independent),
        .bottom_up = true,
        .sub_device_id = SubDeviceId{0},
    };
    EXPECT_THROW(
        per_core::create_on_single_device(
            distributed::ReplicatedBufferConfig{2 * kPage}, local, mesh.get(), coordinates[0]),
        std::runtime_error);
    expect_unchanged(before);
    expect_switchable();
}

TEST_F(CommonSubDeviceAllocation, CommonIntersectionFailureLeavesNoReservationAndRetries) {
    ASSERT_NO_FATAL_FAILURE(initialize(1, false, 2 * kPage));
    ASSERT_NO_FATAL_FAILURE(require_supported());
    const auto [begin, end] = aperture();
    ASSERT_NO_FATAL_FAILURE(reach_aperture(0, {cores[0], cores[1]}));
    auto blocker_a = physical_allocation(0, {cores[0]}, kPage);
    auto prefix = physical_allocation(0, {cores[1]}, kPage);
    auto blocker_b = physical_allocation(0, {cores[1]}, kPage);
    prefix->impl().deallocate(*prefix);
    ASSERT_EQ(clip(physical_ranges(0, cores[0]), begin, end), (Ranges{{begin, begin + kPage}}));
    ASSERT_EQ(clip(physical_ranges(0, cores[1]), begin, end), (Ranges{{begin + kPage, end}}));
    const auto before = snapshot();
    EXPECT_THROW(common({cores[0], cores[1]}), std::runtime_error);
    expect_unchanged(before);
    blocker_b->impl().deallocate(*blocker_b);
    std::shared_ptr<MeshBuffer> retry;
    ASSERT_NO_THROW(retry = common({cores[0], cores[1]}));
    expect_projection(retry, {cores[0], cores[1]});
    EXPECT_EQ(per_core::get_per_core_address(*retry, coordinates[0], cores[0]), begin + kPage);
    retry->deallocate();
    EXPECT_TRUE(blocker_a->is_allocated());
}

TEST_F(CommonSubDeviceAllocation, LaterPhysicalChipFailureRollsBackEarlierReservation) {
    ASSERT_NO_FATAL_FAILURE(initialize(2, false, 2 * kPage));
    ASSERT_NO_FATAL_FAILURE(require_supported());
    const auto [begin, end] = aperture();
    ASSERT_NO_FATAL_FAILURE(reach_aperture(1, {cores[0], cores[1]}));
    auto blocker = physical_allocation(1, {cores[0], cores[1]}, 2 * kPage);
    for (const auto& core : {cores[0], cores[1]}) {
        ASSERT_EQ(clip(physical_ranges(1, core), begin, end), (Ranges{{begin, end}}));
        ASSERT_TRUE(clip(physical_ranges(0, core), begin, end).empty());
    }
    const auto before = snapshot();
    EXPECT_THROW(common({cores[0], cores[1]}), std::runtime_error);
    expect_unchanged(before);
    expect_switchable();
    blocker->impl().deallocate(*blocker);
    const auto released = snapshot();
    std::shared_ptr<MeshBuffer> retry;
    ASSERT_NO_THROW(retry = common({cores[0], cores[1]}));
    expect_projection(retry, {cores[0], cores[1]});
    retry->deallocate();
    expect_unchanged(released);
}

TEST_F(CommonSubDeviceAllocation, EarlierPhysicalOccupancyConstrainsScopedCommon) {
    ASSERT_NO_FATAL_FAILURE(initialize(1, false, 2 * kPage));
    ASSERT_NO_FATAL_FAILURE(reach_aperture(0, {cores[0]}));
    const auto [begin, end] = aperture();
    auto blocker = physical_allocation(0, {cores[0]}, kPage);
    ASSERT_EQ(clip(physical_ranges(0, cores[0]), begin, end), (Ranges{{begin, begin + kPage}}));
    const auto before = snapshot();
    std::shared_ptr<MeshBuffer> allocation, disjoint;
    ASSERT_NO_THROW(allocation = common({cores[0], cores[1]}));
    expect_projection(allocation, {cores[0], cores[1]});
    EXPECT_EQ(per_core::get_per_core_address(*allocation, coordinates[0], cores[0]), begin + kPage);
    ASSERT_NO_THROW(disjoint = common({cores[2], cores[3]}, 2));
    EXPECT_EQ(per_core::get_per_core_address(*disjoint, coordinates[0], cores[2]), begin);
    allocation->deallocate();
    disjoint->deallocate();
    expect_unchanged(before);
}

TEST_F(CommonSubDeviceAllocation, LaterPhysicalLockstepAvoidsScopedCommon) {
    ASSERT_NO_FATAL_FAILURE(initialize(1, false, 2 * kPage));
    std::shared_ptr<MeshBuffer> allocation;
    ASSERT_NO_THROW(allocation = common({cores[0], cores[1]}));
    expect_projection(allocation, {cores[0], cores[1]});
    const auto base = per_core::get_per_core_address(*allocation, coordinates[0], cores[0]);
    ASSERT_EQ(base, physical[0]->allocator_impl()->get_base_allocator_addr(HalMemType::L1));
    auto nonmember = physical_allocation(0, {cores[4]}, kPage);
    EXPECT_EQ(per_core::get_per_core_address(*nonmember, cores[4]), base);
    nonmember->impl().deallocate(*nonmember);
    auto ordinary = physical_allocation(0, {cores[0]}, kPage, std::nullopt);
    EXPECT_GE(ordinary->address(), base + kPage);
    EXPECT_TRUE(allocation->is_allocated());
    EXPECT_EQ(per_core::get_per_core_address(*allocation, coordinates[0], cores[0]), base);
}

TEST_F(CommonSubDeviceAllocation, ScopedCommonPreservesAlignmentAndPadding) {
    ASSERT_NO_FATAL_FAILURE(initialize());
    const auto before = snapshot();
    std::shared_ptr<MeshBuffer> first, second;
    ASSERT_NO_THROW(first = common({cores[0], cores[1]}, 1, SubDeviceId{0}, AddressMode::Common, 1000));
    ASSERT_NO_THROW(second = common({cores[0], cores[1]}, 1, SubDeviceId{0}, AddressMode::Common, 1000));
    expect_projection(first, {cores[0], cores[1]});
    expect_projection(second, {cores[0], cores[1]});
    auto* child = first->get_device_buffer(coordinates[0]);
    const auto alignment = std::max(mesh->allocator(SubDeviceId{0})->get_alignment(BufferType::L1),
                                    mesh->allocator(SubDeviceId{0})->get_alignment(BufferType::DRAM));
    ASSERT_EQ(child->aligned_size_per_bank(), 1008u);
    const auto reservation = ((child->aligned_size_per_bank() + alignment - 1) / alignment) * alignment;
    const auto base = per_core::get_per_core_address(*first, coordinates[0], cores[0]);
    EXPECT_EQ(base % alignment, 0u);
    EXPECT_EQ(per_core::get_per_core_address(*second, coordinates[0], cores[0]), base + reservation);
    for (const auto& core : {cores[0], cores[1]}) {
        const auto ranges = clip(physical_ranges(0, core), base, base + 2 * reservation);
        DeviceAddr occupied = 0;
        for (const auto& [begin, end] : ranges) {
            occupied += end - begin;
        }
        EXPECT_EQ(occupied, 2 * reservation);
    }
    first->deallocate();
    second->deallocate();
    expect_unchanged(before);
}

}  // namespace common_subdevice_allocation_tests
