// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "common_subdevice_allocation_fixture.hpp"

#include "distributed/mesh_command_queue_base.hpp"
#include "distributed/host_region.hpp"
#include "distributed/fd_mesh_command_queue.hpp"
#include "impl/device/device_manager.hpp"
#include "impl/context/metal_env_accessor.hpp"

#include <algorithm>
#include <functional>
#include <type_traits>
#include <utility>

namespace tt::tt_metal {
class CommonDeviceRetirementTestPeer {
public:
    struct FirmwareSnapshot {
        std::shared_ptr<const void> identity;
        bool retired;
        bool failed;
        size_t pending;
        size_t initializers;
        size_t host_owners;
    };
    static FirmwareSnapshot firmware(const DeviceManager& manager) {
        return {
            .identity = manager.firmware_generation_,
            .retired = manager.firmware_generation_ &&
                       manager.firmware_generation_->phase == DeviceManager::FirmwarePhase::Retired,
            .failed = manager.firmware_generation_ &&
                      manager.firmware_generation_->phase == DeviceManager::FirmwarePhase::Failed,
            .pending = manager.init_done_.size(),
            .initializers = manager.initializers_.size(),
            .host_owners = manager.firmware_generation_ ? static_cast<size_t>(std::count_if(
                                                              manager.firmware_generation_->host_owners.begin(),
                                                              manager.firmware_generation_->host_owners.end(),
                                                              [](const auto& owner) { return !owner.expired(); }))
                                                        : 0u};
    }
    static std::shared_ptr<MeshHostResources> host_resources(const distributed::MeshDeviceImpl& mesh) {
        return mesh.host_resources_;
    }
    static void refresh_host_resources(distributed::MeshDeviceImpl& mesh) { mesh.refresh_host_device_access(); }
    static void retain_region_use(
        experimental::HostRegion& region, std::shared_ptr<const MeshDeviceUse> use) {
        region.device_use_ = std::move(use);
    }
    static size_t queues(const distributed::MeshDeviceImpl& mesh) { return mesh.mesh_command_queues_.size(); }
    static std::function<bool()> event_owner(distributed::MeshCommandQueueBase& queue) {
        auto& fd = dynamic_cast<distributed::FDMeshCommandQueue&>(queue);
        return [owner = fd.event_owner_]() {
            std::lock_guard lock(owner->mutex);
            return owner->queue != nullptr;
        };
    }
};
}  // namespace tt::tt_metal

namespace common_subdevice_allocation_tests {
class CommonSubDeviceGeneration : public CommonSubDeviceAllocation {
protected:
    void drain_queues() {
        for (uint8_t cq = 0; cq < mesh->num_hw_cqs(); ++cq) {
            auto& queue = mesh->impl().mesh_command_queue_base(cq);
            queue.wait_for_completion(false);
        }
        for (uint8_t cq = 0; cq < mesh->num_hw_cqs(); ++cq) {
            auto& queue = mesh->impl().mesh_command_queue_base(cq);
            queue.finish_and_reset_in_use();
            ASSERT_FALSE(queue.in_use());
        }
    }
};

TEST_F(CommonSubDeviceGeneration, PhysicalReopenKeepsOldPinsInvalidAtSameAddress) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    const std::vector<CoreCoord> selected{cores[0], cores[1]};
    std::shared_ptr<MeshBuffer> old_allocation;
    ASSERT_NO_THROW(old_allocation = common(selected));
    ASSERT_NO_FATAL_FAILURE(expect_projection(old_allocation, selected));
    auto* const original_device = physical.front();
    const auto original_chip = original_device->id();
    auto& device_manager =
        *MetalContext::instance(static_cast<Device*>(original_device)->get_context_id()).device_manager();
    const auto original_handle = static_cast<Device*>(original_device)->generation_handle();
    const auto original_firmware = CommonDeviceRetirementTestPeer::firmware(device_manager);
    ASSERT_NE(original_firmware.identity, nullptr);
    ASSERT_FALSE(original_firmware.retired);
    ASSERT_GT(original_firmware.initializers, 0u);
    const auto event_owner = CommonDeviceRetirementTestPeer::event_owner(mesh->impl().mesh_command_queue_base(0));
    ASSERT_TRUE(event_owner());
    auto* const old_child = old_allocation->get_device_buffer(coordinates.front());
    ASSERT_NE(old_child, nullptr);
    auto* const old_owner = old_child->impl().allocator_;
    ASSERT_NE(old_owner, nullptr);
    const auto old_id = old_child->unique_id();
    const auto old_base = per_core::get_per_core_address(*old_child, selected.front());
    std::optional<AllocatorImpl::L1AllocationPin> old_pin;
    ASSERT_NO_THROW(old_pin.emplace(
        old_owner->pin_l1(old_allocation, coordinates.front(), selected.front(), BufferRegion{32, 64})));
    const auto old_view = old_pin->view();
    auto old_inspection = old_view.inspect();
    ASSERT_TRUE(old_inspection.has_value());
    std::weak_ptr<MeshBuffer> old_allocation_weak = old_allocation;
    std::weak_ptr<Buffer> old_child_weak = old_child->shared_from_this();

    ASSERT_NO_FATAL_FAILURE(drain_queues());
    // Close the actual physical generation first, while the old owning child,
    // pin and inspection are strong. Then retire its real mesh/manager state.
    ASSERT_TRUE(original_device->close());
    const auto retired_firmware = CommonDeviceRetirementTestPeer::firmware(device_manager);
    EXPECT_EQ(retired_firmware.identity, original_firmware.identity);
    EXPECT_TRUE(retired_firmware.retired);
    EXPECT_EQ(retired_firmware.pending, 0u);
    EXPECT_EQ(retired_firmware.initializers, 0u);
    EXPECT_FALSE(old_pin->live());
    EXPECT_FALSE(old_inspection->live());
    EXPECT_FALSE(old_view.inspect().has_value());
    EXPECT_FALSE(old_child->is_allocated());
    ASSERT_TRUE(mesh->close());
    EXPECT_EQ(CommonDeviceRetirementTestPeer::queues(mesh->impl()), 0u);
    EXPECT_FALSE(event_owner());
    ASSERT_TRUE(mesh->close());
    ASSERT_NO_THROW(device_manager.retire_firmware(original_handle));
    auto old_mesh = std::move(mesh);

    // initialize() called get_system_mesh(), so this same environment owns the
    // context. create_mesh_device follows DeviceManager::activate_device's real
    // closed-Device reinitialize path; a second mock environment is insufficient.
    ASSERT_NO_THROW(mesh = env->create_mesh_device(distributed::MeshDeviceConfig(env->get_system_mesh().shape())));
    ASSERT_EQ(mesh->impl().get_device(coordinates.front()), original_device);
    ASSERT_EQ(mesh->impl().get_device(coordinates.front())->id(), original_chip);
    ASSERT_TRUE(original_device->is_initialized());
    EXPECT_NE(static_cast<Device*>(original_device)->generation_handle().generation, original_handle.generation);
    const auto current_firmware = CommonDeviceRetirementTestPeer::firmware(device_manager);
    ASSERT_NE(current_firmware.identity, original_firmware.identity);
    ASSERT_FALSE(current_firmware.retired);
    ASSERT_GT(current_firmware.initializers, 0u);
    ASSERT_NO_THROW(device_manager.retire_firmware(original_handle));
    ASSERT_TRUE(device_manager.close_devices(std::vector<PhysicalDeviceHandle>{original_handle}));
    ASSERT_NO_THROW(device_manager.fail_device_generation(original_handle));
    ASSERT_TRUE(original_device->is_initialized());
    const auto after_stale_release = CommonDeviceRetirementTestPeer::firmware(device_manager);
    EXPECT_EQ(after_stale_release.identity, current_firmware.identity);
    EXPECT_EQ(after_stale_release.initializers, current_firmware.initializers);
    EXPECT_EQ(after_stale_release.pending, current_firmware.pending);
    EXPECT_FALSE(after_stale_release.retired);
    EXPECT_FALSE(after_stale_release.failed);
    const std::array definitions{SubDevice(std::array{grid(groups.front())})};
    ASSERT_NO_THROW(manager = mesh->create_sub_device_manager(definitions, 4 * kPage));
    ASSERT_NO_THROW(alternate = mesh->create_sub_device_manager(definitions, 4 * kPage));
    ASSERT_NO_THROW(mesh->load_sub_device_manager(*manager));

    std::shared_ptr<MeshBuffer> current;
    ASSERT_NO_THROW(current = common(selected));
    ASSERT_NO_FATAL_FAILURE(expect_projection(current, selected));
    auto* const current_child = current->get_device_buffer(coordinates.front());
    ASSERT_NE(current_child, nullptr);
    auto* const current_owner = current_child->impl().allocator_;
    ASSERT_NE(current_owner, nullptr);
    EXPECT_NE(current_child->unique_id(), old_id);
    ASSERT_EQ(per_core::get_per_core_address(*current_child, selected.front()), old_base);
    std::optional<AllocatorImpl::L1AllocationPin> current_pin;
    ASSERT_NO_THROW(current_pin.emplace(
        current_owner->pin_l1(current, coordinates.front(), selected.front(), BufferRegion{32, 64})));
    ASSERT_TRUE(current_pin->live());
    const auto current_view = current_pin->view();
    ASSERT_TRUE(current_view.inspect().has_value());
    const auto before = snapshot();
    const auto current_ranges = current_owner->get_l1_allocated_ranges();
    const auto current_buffers = current_owner->get_allocated_buffers();
    const auto physical_ranges_before = physical_ranges(0, selected.front());

    EXPECT_FALSE(old_pin->live());
    EXPECT_FALSE(old_inspection->live());
    EXPECT_FALSE(old_view.inspect().has_value());
    EXPECT_EQ(old_pin->allocation_id(), old_id);
    old_allocation.reset();
    EXPECT_NO_THROW(old_pin.reset());
    EXPECT_NO_THROW(old_inspection.reset());
    EXPECT_TRUE(old_allocation_weak.expired());
    EXPECT_TRUE(old_child_weak.expired());
    ASSERT_TRUE(old_mesh->close());
    old_mesh.reset();
    EXPECT_EQ(CommonDeviceRetirementTestPeer::firmware(device_manager).identity, current_firmware.identity);
    EXPECT_FALSE(event_owner());

    // Late old-generation release must not erase the reopened generation's
    // same-address registration, reservation or physical mirror.
    expect_unchanged(before);
    EXPECT_EQ(current_owner->get_l1_allocated_ranges(), current_ranges);
    EXPECT_EQ(current_owner->get_allocated_buffers(), current_buffers);
    EXPECT_EQ(physical_ranges(0, selected.front()), physical_ranges_before);
    EXPECT_TRUE(current_pin->live());
    EXPECT_TRUE(current_view.inspect().has_value());
    EXPECT_FALSE(old_view.inspect().has_value());
    EXPECT_ANY_THROW(current->deallocate());
    current_pin.reset();
    ASSERT_NO_THROW(current->deallocate());
    current.reset();
    expect_switchable();
    ::testing::Test::RecordProperty("same_physical_object_reopened", "true");
    ::testing::Test::RecordProperty("same_physical_address_reused", "true");
    ::testing::Test::RecordProperty("old_pin_invalid_after_late_release", "true");
}

TEST_F(CommonSubDeviceGeneration, NormalMeshCloseRetiresOriginalFirmwareAndHostOwnersOnce) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    auto* device = static_cast<Device*>(physical.front());
    auto& owner = *MetalContext::instance(device->get_context_id()).device_manager();
    const auto original = device->generation_handle();
    const auto before = CommonDeviceRetirementTestPeer::firmware(owner);
    const auto event_owner = CommonDeviceRetirementTestPeer::event_owner(mesh->impl().mesh_command_queue_base(0));
    ASSERT_TRUE(event_owner());
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    ASSERT_TRUE(mesh->close());
    EXPECT_FALSE(device->is_initialized());
    EXPECT_FALSE(event_owner());
    EXPECT_EQ(CommonDeviceRetirementTestPeer::queues(mesh->impl()), 0u);
    const auto after = CommonDeviceRetirementTestPeer::firmware(owner);
    EXPECT_EQ(after.identity, before.identity);
    EXPECT_TRUE(after.retired);
    EXPECT_EQ(after.pending, 0u);
    EXPECT_EQ(after.initializers, 0u);
    ASSERT_TRUE(mesh->close());
    ASSERT_NO_THROW(owner.retire_firmware(original));
    ASSERT_TRUE(owner.close_devices(std::vector<PhysicalDeviceHandle>{original}));
    EXPECT_EQ(CommonDeviceRetirementTestPeer::firmware(owner).identity, before.identity);
}

TEST_F(CommonSubDeviceGeneration, UndrainedQueueRejectsDetachedHostRetirement) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    auto& queue = mesh->impl().mesh_command_queue_base(0);
    // A failed actual replay attempt leaves this queue in-use before trace
    // lookup rejects the unknown ID. Mock event records alone do not mark it.
    EXPECT_ANY_THROW(queue.enqueue_trace(distributed::MeshTraceId{0xffffffffu}, false));
    ASSERT_TRUE(queue.in_use());
    const auto event_owner = CommonDeviceRetirementTestPeer::event_owner(queue);
    const auto count = CommonDeviceRetirementTestPeer::queues(mesh->impl());
    EXPECT_ANY_THROW(queue.validate_detached_retirement());
    EXPECT_TRUE(queue.in_use());
    EXPECT_TRUE(event_owner());
    EXPECT_EQ(CommonDeviceRetirementTestPeer::queues(mesh->impl()), count);
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    ASSERT_FALSE(queue.in_use());
    EXPECT_NO_THROW(queue.validate_detached_retirement());
}
TEST_F(CommonSubDeviceGeneration, PhysicalReopenWaitsForOriginalHostResources) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    auto* const device = static_cast<Device*>(physical.front());
    auto& manager = *MetalContext::instance(device->get_context_id()).device_manager();
    const auto original = device->generation_handle();
    const auto event_owner = CommonDeviceRetirementTestPeer::event_owner(mesh->impl().mesh_command_queue_base(0));
    ASSERT_TRUE(device->close());
    const auto before = CommonDeviceRetirementTestPeer::firmware(manager);
    ASSERT_TRUE(before.retired);
    ASSERT_GT(before.host_owners, 0u);
    EXPECT_ANY_THROW(env->create_mesh_device(distributed::MeshDeviceConfig(env->get_system_mesh().shape())));
    const auto rejected = CommonDeviceRetirementTestPeer::firmware(manager);
    EXPECT_EQ(rejected.identity, before.identity);
    EXPECT_TRUE(rejected.retired);
    EXPECT_FALSE(rejected.failed);
    EXPECT_EQ(rejected.host_owners, before.host_owners);
    EXPECT_EQ(device->generation_handle().generation, original.generation);
    EXPECT_FALSE(device->is_initialized());
    EXPECT_TRUE(event_owner());
    ASSERT_TRUE(mesh->close());
    EXPECT_FALSE(event_owner());
    EXPECT_EQ(CommonDeviceRetirementTestPeer::firmware(manager).host_owners, 0u);
    auto old_mesh = std::move(mesh);
    ASSERT_NO_THROW(mesh = env->create_mesh_device(distributed::MeshDeviceConfig(env->get_system_mesh().shape())));
    EXPECT_EQ(mesh->impl().get_device(coordinates.front()), device);
    EXPECT_NE(device->generation_handle().generation, original.generation);
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    ASSERT_TRUE(mesh->close());
}

TEST_F(CommonSubDeviceGeneration, PublicRepeatedCloseAfterContextDetachment) {
    ASSERT_TRUE(hybrid.valid());
    ASSERT_EQ(std::getenv("TT_METAL_SLOW_DISPATCH_MODE"), nullptr);
    const auto descriptor = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1);
    ASSERT_TRUE(descriptor.has_value());
    auto environment = std::make_unique<MetalEnv>(MetalEnvDescriptor(*descriptor));
    // No prior system-mesh access: this mesh owns and actually destroys its context.
    auto device_mesh = environment->create_unit_mesh_device(0);
    const auto context_id = device_mesh->impl().get_context_id();
    ASSERT_NE(context_id, DEFAULT_CONTEXT_ID);
    for (uint8_t cq = 0; cq < device_mesh->num_hw_cqs(); ++cq) {
        device_mesh->impl().mesh_command_queue_base(cq).wait_for_completion(false);
    }
    for (uint8_t cq = 0; cq < device_mesh->num_hw_cqs(); ++cq) {
        device_mesh->impl().mesh_command_queue_base(cq).finish_and_reset_in_use();
    }
    const auto event_owner =
        CommonDeviceRetirementTestPeer::event_owner(device_mesh->impl().mesh_command_queue_base(0));
    ASSERT_TRUE(device_mesh->close());
    EXPECT_FALSE(event_owner());
    EXPECT_ANY_THROW(MetalContext::instance(context_id));
    EXPECT_TRUE(device_mesh->close());
    EXPECT_ANY_THROW(MetalContext::instance(context_id));
}

TEST_F(CommonSubDeviceGeneration, PartialFirmwareSetupRetiresOnlyInitializedOwners) {
    ASSERT_TRUE(hybrid.valid());
    ASSERT_EQ(std::getenv("TT_METAL_SLOW_DISPATCH_MODE"), nullptr);
    const auto descriptor = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1);
    ASSERT_TRUE(descriptor.has_value());
    env = std::make_unique<MetalEnv>(MetalEnvDescriptor(*descriptor));
    env->get_system_mesh();
    const auto mesh_context = MetalEnvAccessor(*env).impl().acquire_mesh_context(*env);
    auto& context = MetalContext::instance(ContextId{mesh_context.context_id});
    // This is the real pre-Mesh second-phase boundary: only CQ init is done;
    // Dispatch topology exists but no profiler/fabric/dispatch firmware is live.
    ASSERT_NO_THROW(context.initialize_device_manager(
        {0}, 1, 0, 0, DispatchCoreConfig{}, {}, DEFAULT_WORKER_L1_SIZE, false, false));
    auto& owner = *context.device_manager();
    auto* device = static_cast<Device*>(owner.get_active_device(0));
    const auto original = device->generation_handle();
    const auto before = CommonDeviceRetirementTestPeer::firmware(owner);
    ASSERT_EQ(before.pending, 1u);
    ASSERT_EQ(before.initializers, 2u);
    ASSERT_TRUE(device->close());
    const auto after = CommonDeviceRetirementTestPeer::firmware(owner);
    EXPECT_EQ(after.identity, before.identity);
    EXPECT_TRUE(after.retired);
    EXPECT_EQ(after.pending, 0u);
    EXPECT_EQ(after.initializers, 0u);
    EXPECT_NO_THROW(owner.retire_firmware(original));
    EXPECT_TRUE(owner.close_devices(std::vector<PhysicalDeviceHandle>{original}));
}

TEST_F(CommonSubDeviceGeneration, DetachedUndrainedClosePoisonsOriginalGeneration) {
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    ASSERT_EXIT(
        {
            // All SDK construction is in the child, before any CQ thread starts.
            HybridMode mode;
            if (!mode.valid() || std::getenv("TT_METAL_SLOW_DISPATCH_MODE")) {
                std::_Exit(10);
            }
            const auto descriptor = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1);
            if (!descriptor) {
                std::_Exit(11);
            }
            auto environment = std::make_unique<MetalEnv>(MetalEnvDescriptor(*descriptor));
            auto device_mesh =
                environment->create_mesh_device(distributed::MeshDeviceConfig(environment->get_system_mesh().shape()));
            auto* device = static_cast<Device*>(device_mesh->get_devices().front());
            auto& owner = *MetalContext::instance(device->get_context_id()).device_manager();
            auto& queue = device_mesh->impl().mesh_command_queue_base(0);
            try {
                queue.enqueue_trace(distributed::MeshTraceId{0xffffffffu}, false);
                std::_Exit(12);
            } catch (const std::exception&) {
            }
            if (!queue.in_use()) {
                std::_Exit(13);
            }
            const auto event_owner = CommonDeviceRetirementTestPeer::event_owner(queue);
            if (!device->close()) {
                std::_Exit(14);
            }
            // The original in-use Host CQ still owns this retired generation.
            // Reopening must fail before old mesh close can discover its poison.
            const auto physically_retired = CommonDeviceRetirementTestPeer::firmware(owner);
            bool early_reopen_rejected = false;
            try {
                environment->create_mesh_device(distributed::MeshDeviceConfig(environment->get_system_mesh().shape()));
            } catch (const std::exception&) {
                early_reopen_rejected = true;
            }
            const auto after_early_reopen = CommonDeviceRetirementTestPeer::firmware(owner);
            if (!early_reopen_rejected || device->is_initialized() || !queue.in_use() || !event_owner() ||
                physically_retired.identity != after_early_reopen.identity || !after_early_reopen.retired ||
                after_early_reopen.failed || after_early_reopen.host_owners == 0) {
                std::_Exit(18);
            }
            bool rejected = false;
            try {
                device_mesh->close();
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected || !event_owner() || CommonDeviceRetirementTestPeer::queues(device_mesh->impl()) == 0) {
                std::_Exit(15);
            }
            if (!CommonDeviceRetirementTestPeer::firmware(owner).failed) {
                std::_Exit(16);
            }
            bool reopen_rejected = false;
            try {
                environment->create_mesh_device(distributed::MeshDeviceConfig(environment->get_system_mesh().shape()));
            } catch (const std::exception&) {
                reopen_rejected = true;
            }
            if (!reopen_rejected || device->is_initialized()) {
                std::_Exit(17);
            }
            // The real failure requires recovery; do not clear a private flag or
            // destroy poisoned SDK owners merely to make this negative test exit.
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

// These exercise the real managed lifecycle and lease ownership. They do not
// manufacture a successful device pin on Mock or claim HostRegion hardware coverage.
static_assert(!std::is_copy_constructible_v<MeshDeviceUse>);
static_assert(!std::is_copy_assignable_v<MeshDeviceUse>);
static_assert(!std::is_constructible_v<MeshDeviceUse, std::shared_ptr<MeshHostResources>>);

TEST_F(CommonSubDeviceGeneration, MappingOnlyHostRegionAllowsPhysicalFirstRetirement) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    const auto region = mesh->impl().host_region();
    ASSERT_NE(region->reserved_base(1), nullptr);
    ASSERT_FALSE(region->is_provisioned());
    const auto owner = CommonDeviceRetirementTestPeer::host_resources(mesh->impl());
    ASSERT_NE(owner, nullptr);
    EXPECT_FALSE(owner->requires_device());
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    EXPECT_TRUE(physical.front()->close());
    EXPECT_TRUE(mesh->close());
    EXPECT_NO_THROW(region->release());
    EXPECT_NO_THROW(region->release());
}

TEST_F(CommonSubDeviceGeneration, DeviceUseSurvivesHostOnlyRefreshUntilLastLeaseRelease) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    auto* const device = static_cast<Device*>(physical.front());
    auto& manager = *MetalContext::instance(device->get_context_id()).device_manager();
    const auto owner = CommonDeviceRetirementTestPeer::host_resources(mesh->impl());
    auto first = mesh->impl().acquire_device_use(owner);
    auto second = mesh->impl().acquire_device_use(owner);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    ASSERT_TRUE(owner->requires_device());
    CommonDeviceRetirementTestPeer::refresh_host_resources(mesh->impl());
    EXPECT_EQ(owner->device_access, MeshHostResources::DeviceAccess::HostOnly);
    EXPECT_TRUE(owner->requires_device());
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    const auto before = CommonDeviceRetirementTestPeer::firmware(manager);
    EXPECT_ANY_THROW(device->close());
    EXPECT_TRUE(device->is_initialized());
    const auto rejected = CommonDeviceRetirementTestPeer::firmware(manager);
    EXPECT_EQ(rejected.identity, before.identity);
    EXPECT_EQ(rejected.pending, before.pending);
    EXPECT_EQ(rejected.initializers, before.initializers);
    EXPECT_FALSE(rejected.retired);
    EXPECT_FALSE(rejected.failed);
    first.reset();
    EXPECT_TRUE(owner->requires_device());
    EXPECT_ANY_THROW(device->close());
    second.reset();
    EXPECT_FALSE(owner->requires_device());
    EXPECT_TRUE(device->close());
    EXPECT_TRUE(mesh->close());
}

TEST_F(CommonSubDeviceGeneration, ProvisionValidationFailureRollsBackItsDeviceUse) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    const auto region = mesh->impl().host_region();
    ASSERT_NE(region->reserved_base(1), nullptr);
    const auto owner = CommonDeviceRetirementTestPeer::host_resources(mesh->impl());
    // Shape-valid chip 1 is absent from this one-device mesh. Provision must
    // acquire protection before consulting devices and unwind it on this error.
    EXPECT_THROW(
        region->provision(mesh, 1, 1, experimental::HostTopology{.ident = 0, .num = 1, .chips_per_host = 2}, {1, 1}),
        std::runtime_error);
    EXPECT_FALSE(region->is_provisioned());
    EXPECT_FALSE(owner->requires_device());
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    EXPECT_TRUE(physical.front()->close());
    EXPECT_TRUE(mesh->close());
}

TEST_F(CommonSubDeviceGeneration, DeviceUseRejectsForeignHostOwnerWithoutMutation) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    auto* const device = static_cast<Device*>(physical.front());
    auto& manager = *MetalContext::instance(device->get_context_id()).device_manager();
    const auto owner = CommonDeviceRetirementTestPeer::host_resources(mesh->impl());
    const auto foreign = std::make_shared<MeshHostResources>();
    const auto before = CommonDeviceRetirementTestPeer::firmware(manager);
    EXPECT_ANY_THROW(mesh->impl().acquire_device_use(foreign));
    EXPECT_ANY_THROW(manager.acquire_mesh_device_use(foreign, {device->generation_handle()}));
    EXPECT_FALSE(owner->requires_device());
    EXPECT_FALSE(foreign->requires_device());
    EXPECT_TRUE(device->is_initialized());
    const auto after = CommonDeviceRetirementTestPeer::firmware(manager);
    EXPECT_EQ(after.identity, before.identity);
    EXPECT_EQ(after.pending, before.pending);
    EXPECT_EQ(after.initializers, before.initializers);
}

TEST_F(CommonSubDeviceGeneration, DeviceUseRejectsWrongPhysicalGenerationWithoutMutation) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    auto* const device = static_cast<Device*>(physical.front());
    auto& manager = *MetalContext::instance(device->get_context_id()).device_manager();
    const auto owner = CommonDeviceRetirementTestPeer::host_resources(mesh->impl());
    const auto original = device->generation_handle();
    const PhysicalDeviceHandle foreign{device, std::make_shared<DeviceGeneration>()};
    EXPECT_ANY_THROW(manager.acquire_mesh_device_use(owner, {foreign}));
    EXPECT_ANY_THROW(manager.acquire_mesh_device_use(owner, {}));
    EXPECT_FALSE(owner->requires_device());
    EXPECT_EQ(device->generation_handle().generation, original.generation);
    EXPECT_TRUE(device->is_initialized());
}

TEST_F(CommonSubDeviceGeneration, DeviceUseRejectsAnAlreadyRetiredFirmwareGeneration) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    auto* const device = static_cast<Device*>(physical.front());
    auto& manager = *MetalContext::instance(device->get_context_id()).device_manager();
    auto owner = CommonDeviceRetirementTestPeer::host_resources(mesh->impl());
    const auto original = device->generation_handle();
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    ASSERT_TRUE(device->close());
    EXPECT_ANY_THROW(manager.acquire_mesh_device_use(owner, {original}));
    EXPECT_ANY_THROW(mesh->impl().acquire_device_use(owner));
    EXPECT_FALSE(owner->requires_device());
    owner.reset();
    EXPECT_TRUE(mesh->close());
}

TEST_F(CommonSubDeviceGeneration, OldRegionCannotProvisionAgainstAReplacementMeshGeneration) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    auto* const device = static_cast<Device*>(physical.front());
    const auto original = device->generation_handle();
    const auto region = mesh->impl().host_region();
    ASSERT_NE(region->reserved_base(1), nullptr);
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    ASSERT_TRUE(mesh->close());
    ASSERT_NO_THROW(mesh = env->create_mesh_device(distributed::MeshDeviceConfig(env->get_system_mesh().shape())));
    ASSERT_NE(device->generation_handle().generation, original.generation);
    EXPECT_ANY_THROW(region->provision(mesh, 0, 1, experimental::HostTopology{.ident = 0, .num = 1, .chips_per_host = 1}, {1, 1}));
    const auto owner = CommonDeviceRetirementTestPeer::host_resources(mesh->impl());
    EXPECT_FALSE(owner->requires_device());
    EXPECT_FALSE(region->is_provisioned());
    EXPECT_TRUE(device->is_initialized());
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    EXPECT_TRUE(mesh->close());
}

TEST_F(CommonSubDeviceGeneration, MeshCloseReleasesHostRegionUseBeforePhysicalRetirement) {
    ASSERT_NO_FATAL_FAILURE(initialize(1));
    const auto region = mesh->impl().host_region();
    std::weak_ptr<MeshHostResources> owner;
    {
        const auto resources = CommonDeviceRetirementTestPeer::host_resources(mesh->impl());
        owner = resources;
        // Retain a real managed lease to isolate the release/close ordering
        // from Mock's unsupported physical pin operation.
        CommonDeviceRetirementTestPeer::retain_region_use(*region, mesh->impl().acquire_device_use(resources));
        ASSERT_TRUE(resources->requires_device());
    }
    ASSERT_NO_FATAL_FAILURE(drain_queues());
    EXPECT_TRUE(mesh->close());
    EXPECT_TRUE(owner.expired());
    EXPECT_FALSE(physical.front()->is_initialized());
    EXPECT_NO_THROW(region->release());
    EXPECT_NO_THROW(region->release());
    EXPECT_TRUE(mesh->close());
}

}  // namespace common_subdevice_allocation_tests
