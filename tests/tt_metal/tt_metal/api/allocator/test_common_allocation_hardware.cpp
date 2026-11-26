// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_config.hpp>
#include <tt-metalium/mesh_device_view.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/sub_device.hpp>
#include <tt-metalium/tt_metal.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"

namespace common_allocation_hardware_tests {
using namespace tt::tt_metal;
namespace dist = distributed;
namespace per_core = experimental::per_core_allocation;
using Pin = AllocatorImpl::L1AllocationPin;
using MeshBuffer = dist::MeshBuffer;
constexpr uint32_t kPage = 1024;
constexpr uint32_t kOffset = 64;
constexpr uint32_t kPayloadBytes = 64;

// This standalone failure path must not return to GTest, unwind L1 pins or
// backing allocations, close the mesh, or execute another test. The external
// controller records exit 86 as a failed launch and must recover the board.
[[noreturn]] void exit_uncertain_hardware_completion() noexcept {
    std::fputs(
        "COMMON_HARDWARE_RECOVERY_REQUIRED: command completion is uncertain; "
        "terminating without L1 restore, resource unwinding or mesh close. "
        "Do not launch again before controller recovery.\n",
        stderr);
    std::fflush(nullptr);
    std::_Exit(86);
}

// Save every test-owned physical reservation before overwriting it. Restore
// while allocation pins are still alive, including after assertion failure.
// An uncertain command completion must be recovered by the controller first.
class PhysicalL1Restores {
public:
    bool capture(IDevice* device, CoreCoord core, uint32_t address) {
        Snapshot snapshot{device, core, address, {}};
        if (!detail::ReadFromDeviceL1(device, core, address, kPage, snapshot.words)) {
            return false;
        }
        saved.push_back(std::move(snapshot));
        return true;
    }
    ~PhysicalL1Restores() {
        if (uncertain_completion) {
            exit_uncertain_hardware_completion();
        }
        for (auto& snapshot : saved) {
            try {
                EXPECT_TRUE(detail::WriteToDeviceL1(snapshot.device, snapshot.core, snapshot.address, snapshot.words));
                std::vector<uint32_t> actual;
                EXPECT_TRUE(detail::ReadFromDeviceL1(snapshot.device, snapshot.core, snapshot.address, kPage, actual));
                EXPECT_EQ(actual, snapshot.words);
            } catch (const std::exception& error) {
                ADD_FAILURE() << "L1 restoration failed; recovery required: " << error.what();
            }
        }
    }
    bool uncertain_completion = false;

private:
    struct Snapshot {
        IDevice* device;
        CoreCoord core;
        uint32_t address;
        std::vector<uint32_t> words;
    };
    std::vector<Snapshot> saved;
};

// A later local destructor represents pin/backing release or fixture cleanup.
// Reaching it must fail differently from the required immediate process exit.
struct UnexpectedHardwareUnwind {
    ~UnexpectedHardwareUnwind() { std::_Exit(87); }
};

TEST(CommonHardwareFailureDeathTest, UncertainCompletionDoesNotUnwindLaterResources) {
    EXPECT_EXIT(
        {
            UnexpectedHardwareUnwind would_release_backing;
            PhysicalL1Restores restores;
            restores.uncertain_completion = true;
        },
        ::testing::ExitedWithCode(86),
        "COMMON_HARDWARE_RECOVERY_REQUIRED");
}

TEST(CommonHardwareFailureDeathTest, UncertainExceptionDoesNotReachCatchOrFixtureCleanup) {
    EXPECT_EXIT(
        {
            UnexpectedHardwareUnwind would_close_mesh;
            try {
                PhysicalL1Restores restores;
                restores.uncertain_completion = true;
                throw std::runtime_error("simulated incomplete Finish");
            } catch (...) {
                std::_Exit(88);
            }
        },
        ::testing::ExitedWithCode(86),
        "COMMON_HARDWARE_RECOVERY_REQUIRED");
}

// Standalone executable only: no implicit hardware discovery through software
// CTest. The controller must first bind the explicit chip IDs to a healthy idle
// board by stable identity/BDF, and retain that preflight with this XML result.
class CommonAllocationHardware : public ::testing::Test {
protected:
    void initialize() {
        ASSERT_EQ(std::getenv("TT_METAL_SLOW_DISPATCH_MODE"), nullptr);
        const auto* hybrid = std::getenv("TT_METAL_ALLOCATOR_MODE_HYBRID");
        ASSERT_NE(hybrid, nullptr);
        ASSERT_STREQ(hybrid, "1");
        const auto* raw_ids = std::getenv("TT_METAL_COMMON_HARDWARE_CHIPS");
        const auto* raw_arch = std::getenv("TT_METAL_COMMON_HARDWARE_ARCH");
        ASSERT_NE(raw_ids, nullptr) << "Explicit preflight-verified chip IDs required";
        ASSERT_NE(raw_arch, nullptr);
        std::istringstream input(raw_ids);
        std::string token;
        while (std::getline(input, token, ',')) {
            size_t used = 0;
            const auto id = std::stoi(token, &used);
            ASSERT_EQ(used, token.size());
            ASSERT_GE(id, 0);
            ids.push_back(id);
        }
        ASSERT_TRUE(ids.size() == 1 || ids.size() == 2);
        ASSERT_EQ(std::set<int>(ids.begin(), ids.end()).size(), ids.size());
        const std::string architecture(raw_arch);
        ASSERT_TRUE(architecture == "blackhole" || architecture == "wormhole");
        const auto expected = architecture == "blackhole" ? tt::ARCH::BLACKHOLE : tt::ARCH::WORMHOLE_B0;
        MetalEnvDescriptor descriptor;
        ASSERT_FALSE(descriptor.is_mock_device());
        env = std::make_unique<MetalEnv>(descriptor);
        ASSERT_EQ(env->get_device_properties().arch(), expected);
        mesh = env->create_mesh_device(
            dist::MeshDeviceConfig(dist::MeshShape{1, static_cast<uint32_t>(ids.size())}, std::nullopt, ids));
        ASSERT_EQ(mesh->num_devices(), ids.size());
        ASSERT_EQ(mesh->impl().metal_context().get_cluster().get_target_device_type(), tt::TargetDevice::Silicon);
        std::set<int> actual_ids;
        for (const auto& coordinate : dist::MeshCoordinateRange(mesh->shape())) {
            ASSERT_TRUE(mesh->impl().is_local(coordinate));
            auto* device = mesh->impl().get_device(coordinate);
            ASSERT_NE(device, nullptr);
            ASSERT_EQ(device->arch(), expected);
            coordinates.push_back(coordinate);
            physical.push_back(device);
            actual_ids.insert(device->id());
        }
        ASSERT_EQ(actual_ids, std::set<int>(ids.begin(), ids.end()));
        cores = corerange_to_cores(mesh->allocator_impl()->get_config().compute_grid, std::nullopt, true);
        ASSERT_GE(cores.size(), 5u);
        RecordProperty("physical_chip_ids", raw_ids);
        RecordProperty("architecture", architecture);
        RecordProperty("evidence_scope", "SDK silicon allocator/pin/raw-NOC only; no NativeImage Retired");
    }

    static CoreRangeSet grid(const std::vector<CoreCoord>& selected) {
        std::vector<CoreRange> result;
        for (const auto& core : selected) {
            result.emplace_back(core);
        }
        return CoreRangeSet(std::move(result));
    }

    std::shared_ptr<MeshBuffer> allocate(
        const std::vector<CoreCoord>& selected, bool common, std::optional<SubDeviceId> id = std::nullopt) {
        BufferShardingArgs sharding(
            ShardSpecBuffer(
                grid(selected),
                std::array<uint32_t, 2>{1, 1},
                ShardOrientation::ROW_MAJOR,
                std::array<uint32_t, 2>{1, 1},
                std::array<uint32_t, 2>{static_cast<uint32_t>(selected.size()), 1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
        if (common) {
            per_core::set_per_core_allocation(sharding, per_core::AddressMode::Common);
        }
        return MeshBuffer::create(
            dist::ReplicatedBufferConfig{kPage * selected.size()},
            dist::DeviceLocalBufferConfig{
                .page_size = kPage,
                .buffer_type = BufferType::L1,
                .sharding_args = std::move(sharding),
                .bottom_up = true,
                .sub_device_id = id},
            mesh.get());
    }

    void expect_words(IDevice* device, CoreCoord core, uint32_t address, const std::vector<uint32_t>& expected) {
        std::vector<uint32_t> actual;
        ASSERT_TRUE(detail::ReadFromDeviceL1(device, core, address, expected.size() * sizeof(uint32_t), actual));
        EXPECT_EQ(actual, expected);
    }

    void scoped_pin(bool common, size_t required_chips) {
        ASSERT_NO_FATAL_FAILURE(initialize());
        ASSERT_EQ(physical.size(), required_chips);
        const std::vector<CoreCoord> selected{cores[0], cores[2]};
        const std::array definitions{SubDevice(std::array{grid(selected)})};
        const auto manager = mesh->create_sub_device_manager(definitions, 4 * kPage);
        const auto alternate = mesh->create_sub_device_manager(definitions, 4 * kPage);
        mesh->load_sub_device_manager(manager);
        auto allocation = allocate(selected, common, SubDeviceId{0});
        std::weak_ptr<MeshBuffer> retained = allocation;
        std::vector<Pin> pins;
        std::vector<Pin::View> views;
        std::vector<AllocatorImpl*> owners;
        std::vector<uint32_t> bases;
        for (size_t chip = 0; chip < coordinates.size(); ++chip) {
            auto* child = allocation->get_device_buffer(coordinates[chip]);
            ASSERT_NE(child, nullptr);
            ASSERT_EQ(child->device(), physical[chip]);
            auto* owner = common ? child->impl().allocator_ : mesh->allocator_impl(SubDeviceId{0}).get();
            ASSERT_NE(owner, nullptr);
            if (common) {
                auto lease = mesh->impl().sub_device_l1_scope(SubDeviceId{0}, coordinates[chip]).acquire();
                ASSERT_EQ(owner, &lease.allocator());
                ASSERT_EQ(per_core::get_per_core_addresses(*child).size(), selected.size());
            }
            owners.push_back(owner);
            const auto base = per_core::get_shard_base_address(*child, selected.front());
            bases.push_back(base);
            RecordProperty("chip_" + std::to_string(physical[chip]->id()) + "_base", std::to_string(base));
            for (const auto& core : selected) {
                ASSERT_EQ(per_core::get_shard_base_address(*child, core), base);
                pins.push_back(owner->pin_l1(allocation, coordinates[chip], core, BufferRegion{0, kPage}));
                auto& pin = pins.back();
                EXPECT_EQ(&pin.buffer(), child);
                EXPECT_EQ(pin.device(), physical[chip]);
                EXPECT_EQ(pin.core(), core);
                EXPECT_EQ(pin.begin(), base);
                EXPECT_EQ(pin.end(), base + kPage);
                EXPECT_TRUE(pin.live());
                views.push_back(pin.view());
                std::vector<uint32_t> sentinel(kPage / 4, 0x10000000u + static_cast<uint32_t>(chip));
                ASSERT_TRUE(detail::WriteToDeviceL1(physical[chip], core, base, sentinel));
                ASSERT_NO_FATAL_FAILURE(expect_words(physical[chip], core, base, sentinel));
            }
            EXPECT_ANY_THROW(owner->pin_l1(allocation, coordinates[chip], cores[4], BufferRegion{0, 4}));
            EXPECT_ANY_THROW(owner->pin_l1(allocation, coordinates[chip], selected[0], BufferRegion{kPage, 4}));
        }
        if (common && owners.size() == 2) {
            EXPECT_NE(owners[0], owners[1]);
            EXPECT_ANY_THROW(owners[0]->pin_l1(allocation, coordinates[1], selected[0], BufferRegion{0, 4}));
        }
        EXPECT_ANY_THROW(allocation->deallocate());
        allocation.reset();
        ASSERT_FALSE(retained.expired());
        EXPECT_ANY_THROW(mesh->load_sub_device_manager(alternate));
        // The data must still reside on each actual chip after caller release.
        for (size_t chip = 0; chip < physical.size(); ++chip) {
            const std::vector<uint32_t> sentinel(kPage / 4, 0x10000000u + static_cast<uint32_t>(chip));
            for (const auto& core : selected) {
                ASSERT_NO_FATAL_FAILURE(expect_words(physical[chip], core, bases[chip], sentinel));
            }
        }
        while (pins.size() > 1) {
            pins.pop_back();
            EXPECT_FALSE(retained.expired());
        }
        pins.clear();
        EXPECT_TRUE(retained.expired());
        for (const auto& view : views) {
            EXPECT_FALSE(view.inspect().has_value());
        }
        EXPECT_NO_THROW(mesh->load_sub_device_manager(alternate));
        RecordProperty("retirement_scope", "manual allocator pin release; not silicon Retired");
    }

    void TearDown() override {
        if (mesh) {
            EXPECT_TRUE(mesh->close());
            mesh.reset();
        }
        env.reset();
    }

    std::vector<int> ids;
    std::vector<dist::MeshCoordinate> coordinates;
    std::vector<IDevice*> physical;
    std::vector<CoreCoord> cores;
    std::unique_ptr<MetalEnv> env;
    std::shared_ptr<dist::MeshDevice> mesh;
};

TEST_F(CommonAllocationHardware, OrdinaryScopedBackingPinsOnOneChip) { scoped_pin(false, 1); }
TEST_F(CommonAllocationHardware, CommonScopedPinsOnOneChip) { scoped_pin(true, 1); }
TEST_F(CommonAllocationHardware, OrdinaryScopedBackingPinsOnTwoChips) { scoped_pin(false, 2); }
TEST_F(CommonAllocationHardware, CommonScopedPinsOnTwoChips) { scoped_pin(true, 2); }

// Negative control: arbitrary raw SDK multicast has no managed sparse-footprint
// receiver. The foreign hole reservation must be observed as overwritten. This
// PASS would prove physical reach, NEVER product hole protection.
TEST_F(CommonAllocationHardware, RawRectangleReachesForeignHoleReservation) {
    ASSERT_NO_FATAL_FAILURE(initialize());
    std::vector<CoreCoord> rectangle;
    for (const auto& left : cores) {
        const auto start = physical.front()->worker_core_from_logical_core(left);
        std::vector<CoreCoord> trial{left};
        for (uint32_t step : {1u, 2u}) {
            const auto found = std::find_if(cores.begin(), cores.end(), [&](const auto& core) {
                const auto p = physical.front()->worker_core_from_logical_core(core);
                return p.y == start.y && p.x == start.x + step;
            });
            if (found != cores.end()) {
                trial.push_back(*found);
            }
        }
        if (trial.size() == 3) {
            rectangle = std::move(trial);
            break;
        }
    }
    ASSERT_EQ(rectangle.size(), 3u) << "Need exactly three adjacent translated device worker coordinates";
    const auto source_it = std::find_if(cores.begin(), cores.end(), [&](const auto& core) {
        return std::find(rectangle.begin(), rectangle.end(), core) == rectangle.end();
    });
    ASSERT_NE(source_it, cores.end());
    const CoreCoord source = *source_it;
    const std::vector<CoreCoord> selected{rectangle[0], rectangle[2]};
    auto target = allocate(selected, true);
    auto hole_guard = allocate({rectangle[1]}, true);
    auto source_buffer = allocate({source}, true);
    struct Probe {
        Buffer* child;
        Buffer* hole;
        Buffer* source;
        uint32_t base;
        uint32_t source_base;
        CoreCoord first;
        CoreCoord last;
    };
    std::vector<Probe> probes;
    // Validate all chips before touching any test-owned L1 bytes. In particular,
    // a later chip cannot silently substitute a forged or fixed victim address.
    for (size_t chip = 0; chip < coordinates.size(); ++chip) {
        auto* child = target->get_device_buffer(coordinates[chip]);
        auto* hole = hole_guard->get_device_buffer(coordinates[chip]);
        auto* src = source_buffer->get_device_buffer(coordinates[chip]);
        ASSERT_NE(child, nullptr);
        ASSERT_NE(hole, nullptr);
        ASSERT_NE(src, nullptr);
        for (auto* buffer : {child, hole, src}) {
            ASSERT_EQ(buffer->device(), physical[chip]);
            ASSERT_TRUE(buffer->is_allocated());
            ASSERT_GE(buffer->aligned_size_per_bank(), kPage);
        }
        ASSERT_EQ(per_core::get_per_core_addresses(*child).size(), 2u);
        EXPECT_FALSE(per_core::get_per_core_addresses(*child).contains(rectangle[1]));
        ASSERT_NE(child->unique_id(), hole->unique_id());
        const auto base = per_core::get_per_core_address(*child, selected[0]);
        ASSERT_EQ(per_core::get_per_core_address(*child, selected[1]), base);
        const auto hole_base = per_core::get_per_core_address(*hole, rectangle[1]);
        ASSERT_EQ(hole_base, base) << "Require independent owning guard at actual "
                                      "target address; do not forge one";
        const auto src_base = per_core::get_per_core_address(*src, source);
        const auto first = physical[chip]->worker_core_from_logical_core(rectangle[0]);
        const auto middle = physical[chip]->worker_core_from_logical_core(rectangle[1]);
        const auto last = physical[chip]->worker_core_from_logical_core(rectangle[2]);
        ASSERT_EQ(middle.y, first.y);
        ASSERT_EQ(last.y, first.y);
        ASSERT_EQ(middle.x, first.x + 1);
        ASSERT_EQ(last.x, first.x + 2);
        const auto issuer = physical[chip]->worker_core_from_logical_core(source);
        ASSERT_FALSE(issuer.y == first.y && issuer.x >= first.x && issuer.x <= last.x)
            << "Raw sender must be outside rectangle; no unproved loopback count";
        const auto property = "chip_" + std::to_string(physical[chip]->id());
        RecordProperty(property + "_raw_target_base", std::to_string(base));
        RecordProperty(property + "_raw_hole_base", std::to_string(hole_base));
        RecordProperty(property + "_raw_hole_allocation_id", std::to_string(hole->unique_id()));
        RecordProperty(property + "_raw_source_base", std::to_string(src_base));
        RecordProperty(
            property + "_raw_rectangle",
            std::to_string(first.x) + "," + std::to_string(first.y) + ":" + std::to_string(last.x) + "," +
                std::to_string(last.y));
        probes.push_back(
            Probe{child, hole, src, static_cast<uint32_t>(base), static_cast<uint32_t>(src_base), first, last});
    }
    dist::MeshWorkload workload;
    std::vector<Pin> pins;
    PhysicalL1Restores restores;
    for (size_t chip = 0; chip < coordinates.size(); ++chip) {
        const auto& probe = probes[chip];
        auto* src = probe.source;
        const auto base = probe.base;
        const auto src_base = probe.source_base;
        const auto first = probe.first;
        const auto last = probe.last;
        std::vector<uint32_t> before(kPage / 4, 0xDA7A0000u + static_cast<uint32_t>(chip));
        auto payload = before;
        for (size_t word = kOffset / 4; word < (kOffset + kPayloadBytes) / 4; ++word) {
            payload[word] = 0x12340000u + static_cast<uint32_t>(chip * 32 + word);
        }
        for (const auto& core : rectangle) {
            auto owner = core == rectangle[1] ? hole_guard : target;
            auto* buffer = owner->get_device_buffer(coordinates[chip]);
            pins.push_back(buffer->impl().allocator_->pin_l1(owner, coordinates[chip], core, BufferRegion{0, kPage}));
            ASSERT_TRUE(restores.capture(physical[chip], core, base));
            ASSERT_TRUE(detail::WriteToDeviceL1(physical[chip], core, base, before));
            ASSERT_NO_FATAL_FAILURE(expect_words(physical[chip], core, base, before));
        }
        pins.push_back(
            src->impl().allocator_->pin_l1(source_buffer, coordinates[chip], source, BufferRegion{0, kPage}));
        ASSERT_TRUE(restores.capture(physical[chip], source, src_base));
        ASSERT_TRUE(detail::WriteToDeviceL1(physical[chip], source, src_base, payload));
        ASSERT_NO_FATAL_FAILURE(expect_words(physical[chip], source, src_base, payload));
        Program program = CreateProgram();
        auto kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/"
            "common_allocation_probe.cpp",
            source,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        // worker_core_from_logical_core returns translated device coordinates.
        // Device::get_noc_multicast_encoding(1, ...) reverses end/start in this
        // same coordinate space; the BH/WH kernel endpoint does not swap them.
        SetRuntimeArgs(
            program,
            kernel,
            source,
            {static_cast<uint32_t>(src_base + kOffset),
             static_cast<uint32_t>(base + kOffset),
             kPayloadBytes,
             static_cast<uint32_t>(last.x),
             static_cast<uint32_t>(last.y),
             static_cast<uint32_t>(first.x),
             static_cast<uint32_t>(first.y),
             3});
        workload.add_program(dist::MeshCoordinateRange(coordinates[chip], coordinates[chip]), std::move(program));
    }
    restores.uncertain_completion = true;
    dist::EnqueueMeshWorkload(mesh->mesh_command_queue(), workload, false);
    dist::Finish(mesh->mesh_command_queue());
    restores.uncertain_completion = false;
    for (size_t chip = 0; chip < coordinates.size(); ++chip) {
        auto* child = target->get_device_buffer(coordinates[chip]);
        const auto base = per_core::get_per_core_address(*child, selected[0]);
        std::vector<uint32_t> expected(kPage / 4, 0xDA7A0000u + static_cast<uint32_t>(chip));
        for (size_t word = kOffset / 4; word < (kOffset + kPayloadBytes) / 4; ++word) {
            expected[word] = 0x12340000u + static_cast<uint32_t>(chip * 32 + word);
        }
        // Full-page comparison includes unchanged leading/trailing guards and
        // the actual foreign hole payload slice, which raw rectangle reaches.
        for (const auto& core : rectangle) {
            ASSERT_NO_FATAL_FAILURE(expect_words(physical[chip], core, base, expected));
        }
        auto* src = source_buffer->get_device_buffer(coordinates[chip]);
        ASSERT_NO_FATAL_FAILURE(
            expect_words(physical[chip], source, per_core::get_per_core_address(*src, source), expected));
    }
    RecordProperty("raw_rectangle_foreign_hole_overwritten", "expected negative control");
    RecordProperty("managed_multicast_hole_protection", "OPEN; no qualification inferred");
}
}  // namespace common_allocation_hardware_tests
