// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "common_subdevice_allocation_fixture.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <thread>

#include <tt-metalium/graph_tracking.hpp>
#include "distributed/mesh_command_queue_base.hpp"
#include "impl/device/device_impl.hpp"

namespace common_subdevice_allocation_tests {
using Pin = AllocatorImpl::L1AllocationPin;

// This observes the real destructor; it neither intercepts deallocation nor
// changes the allocation's owner. GraphTracker processors are thread-local.
class ScopedReleaseObserver final : public IGraphProcessor {
    Buffer* target_;
    std::promise<void> entered_promise_;
    std::promise<void> resume_promise_;

public:
    explicit ScopedReleaseObserver(Buffer* target) :
        target_(target), entered(entered_promise_.get_future().share()),
        resume_(resume_promise_.get_future().share()) {}
    bool is_capture_processor() const override { return false; }
    void track_deallocate(Buffer* buffer) override {
        if (buffer != target_ || observed_.exchange(true)) {
            return;
        }
        entered_promise_.set_value();
        timed_out = resume_.wait_for(std::chrono::seconds(10)) != std::future_status::ready;
    }
    void release() { std::call_once(released_, [&] { resume_promise_.set_value(); }); }
    const std::shared_future<void> entered;
    std::atomic<bool> timed_out{false};

private:
    const std::shared_future<void> resume_;
    std::once_flag released_;
    std::atomic<bool> observed_{false};
};

class ScopedProcessor final {
public:
    explicit ScopedProcessor(const std::shared_ptr<IGraphProcessor>& observer) {
        GraphTracker::instance().push_processor(observer);
    }
    ~ScopedProcessor() { GraphTracker::instance().pop_processor(); }
};

// The destructor body opens the gate before future members join, including on
// a fatal test assertion. A controller process timeout still bounds deadlock.
struct ScopedReleaseTasks {
    ~ScopedReleaseTasks() { observer->release(); }
    std::shared_ptr<ScopedReleaseObserver> observer;
    std::future<void> release;
    std::future<bool> close;
};

class CommonSubDeviceLifetime : public CommonSubDeviceAllocation {
protected:
    void initialize_child() {
        ASSERT_NO_FATAL_FAILURE(initialize(2));
        parent = mesh;
        // The parent manager load used these real shared physical queues.
        // Finish that owner before handing dispatch state to the child.
        for (uint8_t cq = 0; cq < parent->num_hw_cqs(); ++cq) {
            auto& queue = parent->impl().mesh_command_queue_base(cq);
            queue.wait_for_completion(false);
            queue.finish_and_reset_in_use();
            EXPECT_FALSE(queue.in_use());
        }
        mesh = parent->create_submesh(parent->shape());
        const std::array definitions{SubDevice(std::array{grid(groups[0])})};
        manager = mesh->create_sub_device_manager(definitions, 4 * kPage);
        alternate = mesh->create_sub_device_manager(definitions, 4 * kPage);
        mesh->load_sub_device_manager(*manager);
    }

    void quiesce() {
        std::vector<distributed::MeshCommandQueueBase*> queues;
        for (const auto& owner : {parent, mesh}) {
            if (!owner || !owner->is_initialized()) {
                continue;
            }
            for (uint8_t cq = 0; cq < owner->num_hw_cqs(); ++cq) {
                queues.push_back(&owner->impl().mesh_command_queue_base(cq));
            }
        }
        // Drain all owners before resetting any shared physical event epoch.
        for (auto* queue : queues) {
            queue->wait_for_completion(false);
        }
        for (auto* queue : queues) {
            queue->finish_and_reset_in_use();
            EXPECT_FALSE(queue->in_use());
        }
    }

    void TearDown() override {
        const bool any_closed = std::any_of(physical.begin(), physical.end(), [](auto* device) {
            return !device->is_initialized();
        });
        if (any_closed) {
            // Mesh initialization queries reject a mixture of closed and open
            // physical devices. Close the remaining real devices first.
            for (auto* device : physical) {
                if (device->is_initialized()) {
                    EXPECT_TRUE(device->close());
                }
            }
        } else {
            quiesce();
        }
        if (mesh) {
            EXPECT_TRUE(mesh->close());
            mesh.reset();
        }
        if (parent) {
            EXPECT_TRUE(parent->close());
            parent.reset();
        }
    }
    std::shared_ptr<distributed::MeshDevice> parent;
};

TEST_F(CommonSubDeviceAllocation, MultipleCoordinatePinsRetainExactScopedOwner) {
    ASSERT_NO_FATAL_FAILURE(initialize(2));
    const auto before = snapshot();
    std::shared_ptr<MeshBuffer> allocation;
    ASSERT_NO_THROW(allocation = common({cores[0], cores[1]}));
    ASSERT_NO_FATAL_FAILURE(expect_projection(allocation, {cores[0], cores[1]}));
    std::weak_ptr<MeshBuffer> retained_allocation = allocation;
    std::array<std::weak_ptr<Buffer>, 2> retained_children;
    std::array<std::optional<Pin>, 2> pins;
    std::array<AllocatorImpl*, 2> actual_owners{};
    for (size_t chip = 0; chip < coordinates.size(); ++chip) {
        auto* child = allocation->get_device_buffer(coordinates[chip]);
        ASSERT_NE(child, nullptr);
        retained_children[chip] = child->shared_from_this();
        actual_owners[chip] = child->impl().allocator_;
        ASSERT_NE(actual_owners[chip], nullptr);
        ASSERT_NE(child->impl().lifetime_->registration, nullptr);
        {
            auto ticket = child->impl().lifetime_->registration->acquire_release();
            ASSERT_EQ(ticket.allocator(), actual_owners[chip]);
            ASSERT_TRUE(ticket.device_access());
        }
        ASSERT_NO_THROW(pins[chip].emplace(actual_owners[chip]->pin_l1(
            allocation, coordinates[chip], cores[chip], BufferRegion{32, 64})));
        const auto base = per_core::get_per_core_address(*allocation, coordinates[chip], cores[chip]);
        EXPECT_EQ(&pins[chip]->buffer(), child);
        EXPECT_EQ(pins[chip]->allocation_id(), child->unique_id());
        EXPECT_EQ(pins[chip]->device(), physical[chip]);
        EXPECT_EQ(pins[chip]->core(), cores[chip]);
        EXPECT_EQ(pins[chip]->begin(), base + 32);
        EXPECT_EQ(pins[chip]->end(), base + 96);
        EXPECT_TRUE(pins[chip]->live());
        EXPECT_TRUE(pins[chip]->view().inspect().has_value());
        EXPECT_ANY_THROW(actual_owners[chip]->pin_l1(allocation, coordinates[chip], cores[4], BufferRegion{0, 32}));
        EXPECT_ANY_THROW(actual_owners[chip]->pin_l1(allocation, coordinates[chip], cores[chip], BufferRegion{kPage, 1}));
    }
    ASSERT_NE(actual_owners[0], actual_owners[1]);
    EXPECT_ANY_THROW(actual_owners[0]->pin_l1(allocation, coordinates[1], cores[1], BufferRegion{0, 32}));
    EXPECT_ANY_THROW(actual_owners[1]->pin_l1(allocation, coordinates[0], cores[0], BufferRegion{0, 32}));
    EXPECT_ANY_THROW(allocation->deallocate());
    const auto first_view = pins[0]->view();
    const auto second_view = pins[1]->view();
    allocation.reset();
    EXPECT_FALSE(retained_allocation.expired());
    pins[0].reset();
    EXPECT_FALSE(first_view.inspect().has_value());
    EXPECT_TRUE(second_view.inspect().has_value());
    EXPECT_FALSE(retained_allocation.expired());
    for (const auto& child : retained_children) {
        EXPECT_FALSE(child.expired());
    }
    pins[1].reset();
    EXPECT_FALSE(second_view.inspect().has_value());
    EXPECT_TRUE(retained_allocation.expired());
    for (const auto& child : retained_children) {
        EXPECT_TRUE(child.expired());
    }
    expect_unchanged(before);
    expect_switchable();
}

TEST_F(CommonSubDeviceLifetime, ManagerWithdrawalInvalidatesScopedPinsAndDrainsRelease) {
    ASSERT_NO_FATAL_FAILURE(initialize_child());
    std::shared_ptr<MeshBuffer> allocation;
    ASSERT_NO_THROW(allocation = common({cores[0], cores[1]}));
    ASSERT_NO_FATAL_FAILURE(expect_projection(allocation, {cores[0], cores[1]}));
    auto* child = allocation->get_device_buffer(coordinates[1]);
    ASSERT_NE(child, nullptr);
    auto* owner = child->impl().allocator_;
    ASSERT_NE(owner, nullptr);
    std::weak_ptr<MeshBuffer> weak_allocation = allocation;
    std::weak_ptr<Buffer> weak_child = child->shared_from_this();
    std::optional<Pin> pin;
    ASSERT_NO_THROW(pin.emplace(owner->pin_l1(allocation, coordinates[1], cores[0], BufferRegion{0, 32})));

    // A separate real allocation's pin stays strong while close revokes it.
    // View expiration therefore proves withdrawal rather than State destruction.
    auto witness = common({cores[0], cores[1]});
    auto* witness_child = witness->get_device_buffer(coordinates[1]);
    std::optional<Pin> witness_pin;
    ASSERT_NO_THROW(witness_pin.emplace(witness_child->impl().allocator_->pin_l1(
        witness, coordinates[1], cores[1], BufferRegion{64, 32})));
    const auto witness_view = witness_pin->view();
    auto witness_inspection = witness_view.inspect();
    ASSERT_TRUE(witness_inspection.has_value());
    quiesce();

    auto observer = std::make_shared<ScopedReleaseObserver>(child);
    ScopedReleaseTasks tasks{observer, {}, {}};
    allocation.reset();
    tasks.release = std::async(std::launch::async, [pin = std::move(pin), observer]() mutable {
        ScopedProcessor processor(observer);
        pin.reset();
    });
    const auto entered = observer->entered.wait_for(std::chrono::seconds(5));
    EXPECT_EQ(entered, std::future_status::ready);
    if (entered != std::future_status::ready) {
        return;
    }
    tasks.close = std::async(std::launch::async, [child_owner = mesh] { return child_owner->close(); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    bool withdrawn = false;
    do {
        if (!witness_view.inspect().has_value()) {
            withdrawn = true;
            break;
        }
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_TRUE(withdrawn);
    EXPECT_FALSE(witness_pin->live());
    EXPECT_FALSE(witness_inspection->live());
    EXPECT_EQ(tasks.close.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
    EXPECT_FALSE(observer->timed_out.load());
    observer->release();
    EXPECT_EQ(tasks.release.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_NO_THROW(tasks.release.get());
    EXPECT_EQ(tasks.close.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_TRUE(tasks.close.get());
    EXPECT_FALSE(observer->timed_out.load());
    EXPECT_TRUE(weak_allocation.expired());
    EXPECT_TRUE(weak_child.expired());
    EXPECT_FALSE(witness_view.inspect().has_value());
    EXPECT_NO_THROW(witness_pin.reset());
    EXPECT_NO_THROW(witness_inspection.reset());
    EXPECT_NO_THROW(witness.reset());
    for (auto* device : physical) {
        EXPECT_TRUE(device->is_initialized());
    }
}

TEST_F(CommonSubDeviceLifetime, PhysicalWithdrawalInvalidatesScopedPinsAndPreservesReuse) {
    ASSERT_NO_FATAL_FAILURE(initialize_child());
    std::shared_ptr<MeshBuffer> allocation;
    ASSERT_NO_THROW(allocation = common({cores[0], cores[1]}));
    ASSERT_NO_FATAL_FAILURE(expect_projection(allocation, {cores[0], cores[1]}));
    auto* child = allocation->get_device_buffer(coordinates[1]);
    auto* device = dynamic_cast<Device*>(physical[1]);
    ASSERT_NE(child, nullptr);
    ASSERT_NE(device, nullptr);
    auto* owner = child->impl().allocator_;
    ASSERT_NE(owner, nullptr);
    std::optional<Pin> pin;
    ASSERT_NO_THROW(pin.emplace(owner->pin_l1(allocation, coordinates[1], cores[0], BufferRegion{32, 64})));
    const auto view = pin->view();
    auto inspection = view.inspect();
    ASSERT_TRUE(inspection.has_value());
    const auto original_id = child->unique_id();
    const auto original_base = pin->begin() - 32;
    const auto original_device = device->id();
    std::weak_ptr<MeshBuffer> weak_allocation = allocation;
    std::weak_ptr<Buffer> weak_child = child->shared_from_this();
    quiesce();
    ASSERT_TRUE(device->close());
    EXPECT_FALSE(pin->live());
    EXPECT_FALSE(inspection->live());
    EXPECT_FALSE(view.inspect().has_value());
    EXPECT_FALSE(child->is_allocated());
    EXPECT_EQ(pin->allocation_id(), original_id);
    EXPECT_EQ(pin->begin(), original_base + 32);
    EXPECT_EQ(pin->end(), original_base + 96);
    // Do not dereference the withdrawn allocator or close a mixed-state mesh.
    for (auto* member : physical) {
        if (member->is_initialized()) {
            EXPECT_TRUE(member->close());
        }
    }
    EXPECT_TRUE(mesh->close());
    allocation.reset();
    EXPECT_NO_THROW(pin.reset());
    EXPECT_NO_THROW(inspection.reset());
    EXPECT_TRUE(weak_allocation.expired());
    EXPECT_TRUE(weak_child.expired());
    EXPECT_FALSE(view.inspect().has_value());
    ::testing::Test::RecordProperty("withdrawn_physical_id", std::to_string(original_device));
    ::testing::Test::RecordProperty("withdrawn_base", std::to_string(original_base));
    // No frozen existing production API has been accepted for reopening this
    // physical Device generation together with its mesh/manager dispatch state.
    // This body proves withdrawal and late release only. The original same-
    // physical/address reuse obligation stays OPEN in source-manifest.json.
    ::testing::Test::RecordProperty("same_physical_generation_reuse", "not-covered");
}

TEST_F(CommonSubDeviceAllocation, RemoteOrMixedViewRejectsBeforeAllocation) {
    ASSERT_NO_FATAL_FAILURE(initialize(2));
    ASSERT_NO_FATAL_FAILURE(require_supported());
    const auto before = snapshot();
    const auto original_shape = mesh->shape();
    const auto original_fabric = mesh->get_view().get_fabric_node_ids();
    struct ScopedView {
        std::shared_ptr<distributed::MeshDevice> owner;
        distributed::MeshDeviceView& view;
        distributed::MeshDeviceView saved;
        ScopedView(const std::shared_ptr<distributed::MeshDevice>& mesh, bool mixed) :
            owner(mesh), view(const_cast<distributed::MeshDeviceView&>(owner->get_view())), saved(view) {
            std::vector<distributed::MaybeRemote<IDevice*>> devices;
            size_t index = 0;
            for (const auto& member : saved) {
                devices.push_back(mixed && index++ == 0 ? member : distributed::MaybeRemote<IDevice*>::remote());
            }
            view = distributed::MeshDeviceView(saved.shape(), devices, saved.get_fabric_node_ids());
        }
        ~ScopedView() { view = std::move(saved); }
    };
    for (const bool mixed : {false, true}) {
        SCOPED_TRACE(mixed ? "mixed-local-remote" : "remote-only");
        {
            ScopedView changed(mesh, mixed);
            ASSERT_EQ(mesh->get_view().num_devices(), 2u);
            ASSERT_EQ(mesh->get_view().get_devices().size(), mixed ? 1u : 0u);
            for (const auto mode : {AddressMode::Common, AddressMode::Independent}) {
                EXPECT_ANY_THROW(common({cores[0], cores[1]}, 1, SubDeviceId{0}, mode));
            }
        }
        EXPECT_EQ(mesh->shape(), original_shape);
        EXPECT_EQ(mesh->get_view().get_fabric_node_ids(), original_fabric);
        EXPECT_EQ(mesh->impl().get_devices(), physical);
        expect_unchanged(before);
        expect_switchable();
    }
    auto retry = common({cores[0], cores[1]});
    expect_projection(retry, {cores[0], cores[1]});
    retry->deallocate();
    expect_unchanged(before);
}
}  // namespace common_subdevice_allocation_tests
