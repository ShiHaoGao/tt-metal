// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <memory>
#include <limits>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/allocator.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/buffer.hpp>
#include "allocator_state.hpp"
#include <tt-metalium/experimental/allocation_context.hpp>
#include "allocator_types.hpp"
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "impl/device/device_impl.hpp"
#include <enchantum/enchantum.hpp>
#include <functional>
#include <algorithm>
#include <string>
#include <mutex>
#include <condition_variable>
#include <utility>
#include <set>

#include <tt_stl/assert.hpp>
#include "buffer_types.hpp"
#include "impl/allocator/bank_manager.hpp"
#include "impl/allocator/allocator_types.hpp"
#include "impl/trace/trace_buffer.hpp"
#include <tt-metalium/math.hpp>
#include <tt-logger/tt-logger.hpp>
#include <umd/device/types/xy_pair.hpp>
#include "impl/allocator/allocator.hpp"

namespace tt::tt_metal {

namespace {
void append_ranges(L1Ranges& destination, const L1Ranges& source);
std::vector<CoreCoord> data_cores(const Buffer& buffer);
}  // namespace

struct AllocatorImpl::L1PinOwner {
    enum class Phase { Live, Withdrawing, Withdrawn };
    explicit L1PinOwner(AllocatorImpl* allocator) : allocator(allocator) {}
    std::mutex mutex;
    std::condition_variable releases_finished;
    AllocatorImpl* allocator;
    std::unordered_map<Buffer*, size_t> pins;
    std::unordered_map<size_t, std::shared_ptr<AllocationRegistration::State>> registrations;
    struct MirrorEntry {
        std::shared_ptr<MirrorReservation::State> state;
        PersistentL1Arena::Seal seal;
    };
    std::unordered_map<size_t, MirrorEntry> mirrors;
    size_t next_mirror_id = 0;
    size_t active_releases = 0;
    Phase phase = Phase::Live;
};

struct AllocatorImpl::MirrorReservation::State {
    std::weak_ptr<L1PinOwner> owner;
    size_t id;
    size_t backing_id;
    std::weak_ptr<L1PinOwner> backing_owner;
    std::weak_ptr<BufferImpl::Lifetime> child_lifetime;
    DeviceAddr begin;
    DeviceAddr end;
    std::vector<CoreCoord> cores;
};

struct AllocatorImpl::AllocationRegistration::State {
    std::weak_ptr<L1PinOwner> owner;
    std::weak_ptr<BufferImpl::Lifetime> lifetime;
    Buffer* buffer;
    size_t allocation_id;
    bool owning;
    bool retired = false;  // protected by owner mutex
    // Frozen before publication. Weak reverse references prevent ownership
    // cycles; admitted tickets keep each allocator alive until it drains them.
    std::vector<std::weak_ptr<L1PinOwner>> device_domains;
    std::vector<MirrorReservation> mirrors;
};

struct SubDeviceL1Scope::State {
    std::weak_ptr<AllocatorImpl::L1PinOwner> primary;
    std::weak_ptr<AllocatorImpl::L1PinOwner> physical;
    IDevice* device;
    SubDeviceManagerId manager;
    SubDeviceId subdevice;
    CoreRangeSet cores;
    std::mutex admission_mutex;
    std::condition_variable leases_finished;
    size_t leases = 0;
    bool active = false;
    bool withdrawn = false;
    State(AllocatorImpl& allocator, IDevice& device, SubDeviceManagerId manager,
          SubDeviceId subdevice, const CoreRangeSet& cores) :
        primary(allocator.l1_pin_owner_), physical(device.allocator_impl()->l1_pin_owner_),
        device(&device), manager(manager), subdevice(subdevice), cores(cores) {}
};

struct SubDeviceL1Scope::Lease::State {
    std::shared_ptr<SubDeviceL1Scope::State> scope;
    std::shared_ptr<AllocatorImpl::L1PinOwner> primary;
    std::shared_ptr<AllocatorImpl::L1PinOwner> physical;
    AllocatorImpl* allocator = nullptr;
    AllocatorImpl* physical_allocator = nullptr;
};

SubDeviceL1Scope::SubDeviceL1Scope(std::shared_ptr<State> state) : state_(std::move(state)) {}
SubDeviceL1Scope SubDeviceL1Scope::create(
    AllocatorImpl& allocator, IDevice& physical, SubDeviceManagerId manager,
    SubDeviceId subdevice, const CoreRangeSet& cores) {
    TT_FATAL(physical.allocator_impl() && &allocator != physical.allocator_impl().get(),
             "Scoped allocation requires distinct original primary and physical owners");
    return SubDeviceL1Scope(std::make_shared<State>(allocator, physical, manager, subdevice, cores));
}
SubDeviceL1Scope::Lease::Lease(std::unique_ptr<State> state) noexcept : state_(std::move(state)) {}
SubDeviceL1Scope::Lease::Lease(Lease&&) noexcept = default;
SubDeviceL1Scope::Lease& SubDeviceL1Scope::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) { reset(); state_ = std::move(other.state_); }
    return *this;
}
void SubDeviceL1Scope::Lease::reset() noexcept {
    if (!state_) { return; }
    // Never hold one domain mutex while entering another domain or waiting.
    for (const auto& owner : {state_->primary, state_->physical}) {
        { std::lock_guard lock(owner->mutex); --owner->active_releases; }
        owner->releases_finished.notify_all();
    }
    {
        std::lock_guard lock(state_->scope->admission_mutex);
        --state_->scope->leases;
    }
    state_->scope->leases_finished.notify_all();
    state_.reset();
}
SubDeviceL1Scope::Lease::~Lease() noexcept { reset(); }
AllocatorImpl& SubDeviceL1Scope::Lease::allocator() const { return *state_->allocator; }
IDevice& SubDeviceL1Scope::Lease::device() const { return *state_->scope->device; }
SubDeviceManagerId SubDeviceL1Scope::Lease::manager_id() const { return state_->scope->manager; }
SubDeviceId SubDeviceL1Scope::Lease::sub_device_id() const { return state_->scope->subdevice; }
const CoreRangeSet& SubDeviceL1Scope::Lease::cores() const { return state_->scope->cores; }
SubDeviceL1Scope::Lease SubDeviceL1Scope::acquire() const {
    auto ticket = std::make_unique<Lease::State>();
    ticket->scope = state_;
    ticket->primary = state_->primary.lock();
    ticket->physical = state_->physical.lock();
    TT_FATAL(ticket->primary && ticket->physical && ticket->primary != ticket->physical,
             "Scoped allocation owner generation has expired");
    std::scoped_lock lock(state_->admission_mutex, ticket->primary->mutex, ticket->physical->mutex);
    TT_FATAL(state_->active && !state_->withdrawn && ticket->primary->allocator && ticket->physical->allocator &&
                 ticket->primary->phase == AllocatorImpl::L1PinOwner::Phase::Live &&
                 ticket->physical->phase == AllocatorImpl::L1PinOwner::Phase::Live,
             "Scoped allocation requires its active manager and two Live original owners");
    ticket->allocator = ticket->primary->allocator;
    ticket->physical_allocator = ticket->physical->allocator;
    ++ticket->primary->active_releases;
    ++ticket->physical->active_releases;
    ++state_->leases;
    return Lease(std::move(ticket));
}
void SubDeviceL1Scope::set_active(bool active) const noexcept {
    std::unique_lock lock(state_->admission_mutex);
    state_->active = active && !state_->withdrawn;
    if (!active) { state_->leases_finished.wait(lock, [&] { return state_->leases == 0; }); }
}
void SubDeviceL1Scope::withdraw() const noexcept {
    std::unique_lock lock(state_->admission_mutex);
    state_->active = false;
    state_->withdrawn = true;
    state_->leases_finished.wait(lock, [&] { return state_->leases == 0; });
}

AllocatorImpl::AllocationRegistration::AllocationRegistration(std::shared_ptr<State> state) :
    state_(std::move(state)) {}

AllocatorImpl::AllocationRegistration::Release::Release(
    std::shared_ptr<L1PinOwner> owner, std::shared_ptr<State> registration) noexcept :
    owner_(std::move(owner)), registration_(std::move(registration)) {
    if (!owner_) {
        return;
    }
    {
        std::lock_guard lock(owner_->mutex);
        if (owner_->allocator && owner_->phase != L1PinOwner::Phase::Withdrawn &&
            (!registration_ ||
             (!registration_->retired && owner_->registrations.contains(registration_->allocation_id) &&
              owner_->registrations.at(registration_->allocation_id) == registration_))) {
            ++owner_->active_releases;
            allocator_ = owner_->allocator;
        }
    }
    if (!allocator_) {
        return;
    }
    device_access_ = true;
    if (!registration_) {
        return;
    }
    // Admission never waits for another domain to finish withdrawal and never
    // holds two domain mutexes. A detached member rejects the whole live-device
    // path; release the admitted prefix and retain only logical bank authority.
    for (const auto& weak_domain : registration_->device_domains) {
        const auto domain = weak_domain.lock();
        bool admitted = false;
        if (domain) {
            std::lock_guard lock(domain->mutex);
            if (domain->allocator && domain->phase != L1PinOwner::Phase::Withdrawn) {
                ++domain->active_releases;
                ++device_ticket_count_;
                admitted = true;
            }
        }
        if (!admitted) {
            device_access_ = false;
            release_device_tickets();
            return;
        }
    }
}
AllocatorImpl::AllocationRegistration::Release::Release(Release&& other) noexcept :
    owner_(std::move(other.owner_)),
    registration_(std::move(other.registration_)),
    device_ticket_count_(std::exchange(other.device_ticket_count_, 0)),
    allocator_(std::exchange(other.allocator_, nullptr)),
    device_access_(std::exchange(other.device_access_, false)) {}
AllocatorImpl::AllocationRegistration::Release& AllocatorImpl::AllocationRegistration::Release::operator=(
    Release&& other) noexcept {
    if (this != &other) {
        reset();
        owner_ = std::move(other.owner_);
        registration_ = std::move(other.registration_);
        device_ticket_count_ = std::exchange(other.device_ticket_count_, 0);
        allocator_ = std::exchange(other.allocator_, nullptr);
        device_access_ = std::exchange(other.device_access_, false);
    }
    return *this;
}
bool AllocatorImpl::AllocationRegistration::Release::owns_allocation() const noexcept {
    if (!allocator_ || !registration_) { return false; }
    std::lock_guard lock(owner_->mutex);
    const auto found = owner_->registrations.find(registration_->allocation_id);
    return owner_->allocator == allocator_ && !registration_->retired && registration_->owning &&
           found != owner_->registrations.end() && found->second == registration_ &&
           allocator_->allocated_buffers_.contains(registration_->buffer);
}
void AllocatorImpl::AllocationRegistration::Release::release_device_tickets() noexcept {
    while (device_ticket_count_ != 0) {
        // Every counted domain still has an allocator waiting to drain it, so
        // weak promotion cannot fail before this ticket is removed.
        const auto domain = registration_->device_domains[--device_ticket_count_].lock();
        if (domain) {
            {
                std::lock_guard lock(domain->mutex);
                --domain->active_releases;
            }
            domain->releases_finished.notify_all();
        }
    }
}
void AllocatorImpl::AllocationRegistration::Release::reset() noexcept {
    release_device_tickets();
    if (allocator_) {
        {
            std::lock_guard lock(owner_->mutex);
            --owner_->active_releases;
        }
        owner_->releases_finished.notify_all();
        allocator_ = nullptr;
    }
    device_access_ = false;
    registration_.reset();
    owner_.reset();
}
AllocatorImpl::AllocationRegistration::Release::~Release() noexcept { reset(); }
AllocatorImpl::AllocationRegistration::Release AllocatorImpl::AllocationRegistration::acquire_release() const noexcept {
    return Release(state_->owner.lock(), state_);
}
bool AllocatorImpl::AllocationRegistration::live() const noexcept {
    const auto owner = state_->owner.lock();
    if (!owner) {
        return false;
    }
    std::lock_guard lock(owner->mutex);
    return owner->allocator && owner->phase == L1PinOwner::Phase::Live && !state_->retired;
}
void AllocatorImpl::AllocationRegistration::retire() noexcept {
    std::vector<MirrorReservation> mirrors;
    if (const auto owner = state_->owner.lock()) {
        std::lock_guard lock(owner->mutex);
        if (owner->allocator && !state_->retired) {
            state_->retired = true;
            mirrors.swap(state_->mirrors);
            owner->registrations.erase(state_->allocation_id);
        }
    }
    // A physical domain is never entered while the backing domain is locked.
}

AllocatorImpl::MirrorReservation::MirrorReservation(std::shared_ptr<State> state) : state_(std::move(state)) {}
AllocatorImpl::MirrorReservation::MirrorReservation(MirrorReservation&&) noexcept = default;
AllocatorImpl::MirrorReservation& AllocatorImpl::MirrorReservation::operator=(MirrorReservation&& other) noexcept {
    if (this != &other) {
        reset();
        state_ = std::move(other.state_);
    }
    return *this;
}
void AllocatorImpl::MirrorReservation::reset() noexcept {
    if (state_) {
        if (auto lifetime = state_->child_lifetime.lock()) {
            lifetime->allocation_status = BufferImpl::AllocationStatus::DEALLOCATED;
        }
        if (const auto owner = state_->owner.lock()) {
            std::lock_guard lock(owner->mutex);
            const auto found = owner->mirrors.find(state_->id);
            if (found != owner->mirrors.end() && found->second.state.get() == state_.get()) {
                owner->mirrors.erase(found);
            }
        }
        state_.reset();
    }
}
AllocatorImpl::MirrorReservation::~MirrorReservation() noexcept { reset(); }

void AllocatorImpl::register_buffer(Buffer& buffer) {
    auto& impl = buffer.impl();
    auto state = std::make_shared<AllocationRegistration::State>();
    state->owner = l1_pin_owner_;
    state->lifetime = impl.lifetime_;
    state->buffer = &buffer;
    state->allocation_id = buffer.unique_id();
    state->owning = impl.owns_data_;
    if (impl.owns_data_) {
        const auto add_device_domain = [&](IDevice* device) {
            const auto& allocator = device->allocator_impl();
            TT_FATAL(allocator, "Buffer registration requires a live device allocator");
            const auto& domain = allocator->l1_pin_owner_;
            if (domain == l1_pin_owner_) {
                return;
            }
            for (const auto& existing : state->device_domains) {
                if (existing.lock() == domain) {
                    return;
                }
            }
            state->device_domains.push_back(domain);
        };
        // Include the facade's default allocator for a subdevice backing and
        // every physical device reached by SHM observers.
        // Discovery happens only during creation, never during late cleanup.
        if (impl.l1_scope_) {
            const auto physical = impl.l1_scope_->state_->physical.lock();
            TT_FATAL(physical && impl.l1_scope_->state_->primary.lock() == l1_pin_owner_,
                     "Scoped registration requires its frozen original domains");
            state->device_domains.push_back(physical);
        } else {
            add_device_domain(impl.device_);
        }
        if (!impl.l1_scope_) {
          if (const auto* mesh = dynamic_cast<const distributed::MeshDevice*>(impl.device_)) {
            for (auto* device : mesh->get_devices()) {
                add_device_domain(device);
            }
          }
        }
    }
    auto registration = std::shared_ptr<AllocationRegistration>(new AllocationRegistration(state));
    std::lock_guard lock(mutex_);
    TT_FATAL(
        l1_pin_owner_->phase == L1PinOwner::Phase::Live && impl.allocator_ == this && !impl.lifetime_->registration,
        "Buffer registration requires its live original allocator");
    TT_FATAL(
        l1_pin_owner_->registrations.emplace(state->allocation_id, state).second,
        "Buffer identity is already registered");
    impl.lifetime_->registration = std::move(registration);
}

struct AllocatorImpl::L1AllocationPin::State {
    State(
        std::shared_ptr<L1PinOwner> owner,
        std::shared_ptr<Buffer> buffer,
        CoreCoord core,
        DeviceAddr begin,
        DeviceAddr end) :
        owner(std::move(owner)),
        physical_owner(this->owner),
        buffer(std::move(buffer)),
        backing(this->buffer.get()),
        allocation_id(this->buffer->unique_id()),
        backing_id(this->backing->unique_id()),
        device(this->buffer->device()),
        core(core),
        begin(begin),
        end(end) {}
    ~State() noexcept {
        if (!counted) {
            return;
        }
        // These leases precede removal of any pin count and outlive every final
        // strong-reference release, including reentrant backing destruction.
        AllocationRegistration::Release owner_release(owner);
        AllocationRegistration::Release physical_release(physical_owner == owner ? nullptr : physical_owner);
        auto unpin = [](const std::shared_ptr<L1PinOwner>& domain, Buffer* allocation) {
            std::lock_guard lock(domain->mutex);
            const auto found = domain->pins.find(allocation);
            if (found != domain->pins.end() && --found->second == 0) {
                domain->pins.erase(found);
            }
        };
        unpin(owner, backing);
        backing->impl().lifetime_->l1_pins.fetch_sub(1, std::memory_order_release);
        if (physical_owner != owner) { unpin(physical_owner, buffer.get()); }
        if (buffer.get() != backing) {
            buffer->impl().lifetime_->l1_pins.fetch_sub(1, std::memory_order_release);
        }
        if (mesh_buffer) {
            std::lock_guard lock(mesh_buffer->lifetime_mutex_);
            --mesh_buffer->l1_pins_;
        }
        mesh_buffer.reset();
        buffer.reset();
        backing_owner.reset();
    }
    bool live() const noexcept {
        auto valid = [&] {
            return counted && owner->allocator && physical_owner->allocator &&
                   owner->phase == L1PinOwner::Phase::Live && physical_owner->phase == L1PinOwner::Phase::Live &&
                   backing->is_allocated() && buffer->is_allocated() && backing->unique_id() == backing_id &&
                   buffer->unique_id() == allocation_id && owner->pins.contains(backing) &&
                   physical_owner->pins.contains(buffer.get());
        };
        if (owner == physical_owner) {
            std::lock_guard lock(owner->mutex);
            return valid();
        }
        std::scoped_lock lock(owner->mutex, physical_owner->mutex);
        return valid();
    }
    std::shared_ptr<L1PinOwner> owner;
    std::shared_ptr<L1PinOwner> physical_owner;
    std::shared_ptr<Buffer> buffer;
    // The child owns the direct case. Retain a second strong owner only when
    // an ordinary MeshBuffer has a distinct owning backing.
    Buffer* backing;
    std::shared_ptr<Buffer> backing_owner;
    std::shared_ptr<distributed::MeshBuffer> mesh_buffer;
    const size_t allocation_id;
    size_t backing_id;
    IDevice* const device;
    const CoreCoord core;
    const DeviceAddr begin;
    const DeviceAddr end;
    bool counted = false;
};

AllocatorImpl::L1AllocationPin::L1AllocationPin(std::shared_ptr<State> state) : state_(std::move(state)) {}
AllocatorImpl::L1AllocationPin::L1AllocationPin(L1AllocationPin&&) noexcept = default;
AllocatorImpl::L1AllocationPin& AllocatorImpl::L1AllocationPin::operator=(L1AllocationPin&&) noexcept = default;
AllocatorImpl::L1AllocationPin::~L1AllocationPin() noexcept = default;
const Buffer& AllocatorImpl::L1AllocationPin::buffer() const {
    TT_FATAL(state_, "L1 allocation pin is moved-from");
    return *state_->buffer;
}
size_t AllocatorImpl::L1AllocationPin::allocation_id() const {
    TT_FATAL(state_, "L1 allocation pin is moved-from");
    return state_->allocation_id;
}
IDevice* AllocatorImpl::L1AllocationPin::device() const {
    TT_FATAL(state_, "L1 allocation pin is moved-from");
    return state_->device;
}
CoreCoord AllocatorImpl::L1AllocationPin::core() const {
    TT_FATAL(state_, "L1 allocation pin is moved-from");
    return state_->core;
}
DeviceAddr AllocatorImpl::L1AllocationPin::begin() const {
    TT_FATAL(state_, "L1 allocation pin is moved-from");
    return state_->begin;
}
DeviceAddr AllocatorImpl::L1AllocationPin::end() const {
    TT_FATAL(state_, "L1 allocation pin is moved-from");
    return state_->end;
}
bool AllocatorImpl::L1AllocationPin::live() const noexcept {
    return state_ && state_->live();
}
AllocatorImpl::L1AllocationPin::View AllocatorImpl::L1AllocationPin::view() const noexcept {
    return View(state_);
}

AllocatorImpl::L1AllocationPin::Inspection::Inspection(std::shared_ptr<State> state) noexcept :
    state_(std::move(state)) {}
AllocatorImpl::L1AllocationPin::Inspection::Inspection(Inspection&&) noexcept = default;
AllocatorImpl::L1AllocationPin::Inspection& AllocatorImpl::L1AllocationPin::Inspection::operator=(
    Inspection&&) noexcept = default;
AllocatorImpl::L1AllocationPin::Inspection::~Inspection() noexcept = default;
const Buffer& AllocatorImpl::L1AllocationPin::Inspection::buffer() const {
    TT_FATAL(state_, "L1 allocation pin inspection is moved-from");
    return *state_->buffer;
}
size_t AllocatorImpl::L1AllocationPin::Inspection::allocation_id() const {
    TT_FATAL(state_, "L1 allocation pin inspection is moved-from");
    return state_->allocation_id;
}
IDevice* AllocatorImpl::L1AllocationPin::Inspection::device() const {
    TT_FATAL(state_, "L1 allocation pin inspection is moved-from");
    return state_->device;
}
CoreCoord AllocatorImpl::L1AllocationPin::Inspection::core() const {
    TT_FATAL(state_, "L1 allocation pin inspection is moved-from");
    return state_->core;
}
DeviceAddr AllocatorImpl::L1AllocationPin::Inspection::begin() const {
    TT_FATAL(state_, "L1 allocation pin inspection is moved-from");
    return state_->begin;
}
DeviceAddr AllocatorImpl::L1AllocationPin::Inspection::end() const {
    TT_FATAL(state_, "L1 allocation pin inspection is moved-from");
    return state_->end;
}
bool AllocatorImpl::L1AllocationPin::Inspection::live() const noexcept {
    return state_ && state_->live();
}

AllocatorImpl::L1AllocationPin::View::View(std::weak_ptr<State> state) noexcept : state_(std::move(state)) {}
std::optional<AllocatorImpl::L1AllocationPin::Inspection> AllocatorImpl::L1AllocationPin::View::inspect() const noexcept {
    auto state = state_.lock();
    if (!state || !state->live()) {
        // live() has released the allocator lock before this temporary can
        // destroy the final State and its original allocation owners.
        return std::nullopt;
    }
    return Inspection(std::move(state));
}

AllocatorImpl::L1AllocationPin AllocatorImpl::pin_l1(
    std::shared_ptr<Buffer> buffer, CoreCoord core, BufferRegion region) {
    TT_FATAL(buffer, "L1 pin requires the original live Buffer");
    buffer = buffer->shared_from_this();
    auto& original = buffer->impl();
    std::lock_guard lifetime_lock(original.lifetime_->mutex);
    const auto registration = original.lifetime_->registration;
    TT_FATAL(registration, "L1 pin requires its original registration");
    const auto source = registration->state_;
    auto physical = l1_pin_owner_;
    if (original.l1_scope_) {
        TT_FATAL(original.l1_scope_->state_->primary.lock() == l1_pin_owner_ &&
                     source->device_domains.size() == 1,
                 "Scoped pin requires its original primary domain");
        physical = original.l1_scope_->state_->physical.lock();
        TT_FATAL(physical && physical != l1_pin_owner_ && source->device_domains.front().lock() == physical,
                 "Scoped pin requires its original physical generation");
    }
    std::unique_lock primary_lock(mutex_, std::defer_lock);
    std::unique_lock physical_lock(physical->mutex, std::defer_lock);
    if (physical == l1_pin_owner_) { primary_lock.lock(); }
    else { std::lock(primary_lock, physical_lock); }
    TT_FATAL(l1_pin_owner_->allocator == this && l1_pin_owner_->phase == L1PinOwner::Phase::Live &&
                 physical->allocator && physical->phase == L1PinOwner::Phase::Live &&
                 source->owner.lock() == l1_pin_owner_ && !source->retired &&
                 l1_pin_owner_->registrations.contains(buffer->unique_id()) &&
                 l1_pin_owner_->registrations.at(buffer->unique_id()) == source &&
                 allocated_buffers_.contains(buffer.get()) && original.allocator_ == this && original.owns_data_ &&
                 original.is_allocated() && original.buffer_type_ == BufferType::L1 &&
                 original.per_core_allocation_ && !original.hooked_allocation_,
             "L1 pin requires its actual registered owning per-core allocation");
    if (original.l1_scope_) {
        TT_FATAL(original.l1_scope_->state_->device == original.device_ &&
                     original.l1_scope_->state_->cores.contains(core),
                 "Scoped pin has the wrong physical device or core");
    } else {
        TT_FATAL(dynamic_cast<Device*>(original.device_) && original.device_->is_initialized() &&
                     original.device_->allocator_impl().get() == this,
                 "Direct L1 pin requires the original physical default allocator");
    }
    const auto found = original.per_core_addresses_.find(core);
    TT_FATAL(found != original.per_core_addresses_.end() && has_bank(BufferType::L1, core),
             "L1 pin requires an exact allocated Worker core");
    const auto base = found->second;
    const auto bytes = buffer->aligned_size_per_bank();
    TT_FATAL(region.size && region.offset <= bytes && region.size <= bytes - region.offset &&
                 base <= std::numeric_limits<DeviceAddr>::max() - bytes && base >= config_->l1_unreserved_base &&
                 base + bytes <= config_->worker_l1_size,
             "L1 pin subrange exceeds its actual per-core reservation");
    if (physical != l1_pin_owner_) {
        const auto* banks = find_bank_ids(BufferType::L1, core);
        TT_FATAL(banks && banks->size() == 1, "Scoped pin requires one actual physical bank");
        const auto reserved_bytes = l1_manager_->allocation_size(base, l1_allocator_id(L1BankId{banks->front()}));
        TT_FATAL(reserved_bytes && *reserved_bytes >= bytes &&
                     base <= std::numeric_limits<DeviceAddr>::max() - *reserved_bytes,
                 "Scoped pin lost its original complete bank reservation");
        const bool mirrored = std::any_of(physical->mirrors.begin(), physical->mirrors.end(), [&](const auto& entry) {
            const auto& mirror = *entry.second.state;
            return mirror.backing_id == buffer->unique_id() && mirror.backing_owner.lock() == l1_pin_owner_ &&
                   mirror.child_lifetime.lock() == original.lifetime_ && mirror.begin == base &&
                   mirror.end == base + *reserved_bytes &&
                   std::find(mirror.cores.begin(), mirror.cores.end(), core) != mirror.cores.end();
        });
        TT_FATAL(mirrored, "Scoped pin requires its exact original physical reservation");
    }
    for (const auto& owner : {l1_pin_owner_, physical}) {
        const auto previous = owner->pins.find(buffer.get());
        TT_FATAL(previous == owner->pins.end() || previous->second != std::numeric_limits<size_t>::max(),
                 "L1 allocation pin count is exhausted");
    }
    auto state = std::make_shared<L1AllocationPin::State>(
        l1_pin_owner_, buffer, core, base + region.offset, base + region.offset + region.size);
    state->physical_owner = physical;
    const auto [primary_count, inserted] = l1_pin_owner_->pins.try_emplace(buffer.get(), 0);
    if (physical != l1_pin_owner_) {
        try {
            auto physical_count = physical->pins.try_emplace(buffer.get(), 0).first;
            ++physical_count->second;
        } catch (...) {
            if (inserted) { l1_pin_owner_->pins.erase(primary_count); }
            throw;
        }
    }
    ++primary_count->second;
    original.lifetime_->l1_pins.fetch_add(1, std::memory_order_release);
    state->counted = true;
    return L1AllocationPin(std::move(state));
}

AllocatorImpl::L1AllocationPin AllocatorImpl::pin_l1(
    std::shared_ptr<distributed::MeshBuffer> buffer,
    const distributed::MeshCoordinate& coordinate,
    CoreCoord core,
    BufferRegion region) {
    TT_FATAL(buffer, "L1 pin requires the original live MeshBuffer");
    auto original_owner = buffer->lifetime_owner_.lock();
    TT_FATAL(
        original_owner && original_owner.get() == buffer.get(),
        "L1 pin requires the original SDK factory MeshBuffer owner");
    buffer = std::move(original_owner);
    std::lock_guard mesh_lock(buffer->lifetime_mutex_);
    TT_FATAL(
        buffer->is_allocated() && buffer->buffers_.is_local(coordinate) &&
            buffer->l1_pins_ != std::numeric_limits<size_t>::max(),
        "L1 pin requires its original allocated local mesh device");
    auto child = buffer->buffers_.at(coordinate).value();
    TT_FATAL(
        child && child->impl().lifetime_->registration && child->impl().lifetime_->registration->live(),
        "L1 pin requires its live original physical child");
    auto* owned = std::get_if<distributed::MeshBuffer::OwnedBufferState>(&buffer->state_);
    if (!owned) {
        // The existing per-core MeshBuffer arm owns each physical child directly.
        TT_FATAL(child->device() == buffer->device()->impl().get_device(coordinate),
                 "L1 pin requires the exact original physical child coordinate");
        auto pin = pin_l1(std::move(child), core, region);
        pin.state_->mesh_buffer = std::move(buffer);
        ++pin.state_->mesh_buffer->l1_pins_;
        return pin;
    }
    auto backing = owned->backing_buffer;
    TT_FATAL(
        backing && backing != child && backing->impl().lifetime_->registration,
        "L1 pin requires its original owning mesh backing");
    auto& source = backing->impl();
    auto& projection = child->impl();
    const auto source_registration = source.lifetime_->registration->state_;
    const auto child_registration = projection.lifetime_->registration->state_;
    const auto physical_owner = child_registration->owner.lock();
    TT_FATAL(physical_owner && physical_owner != l1_pin_owner_, "L1 pin requires distinct backing and physical owners");
    std::scoped_lock lifetime_locks(source.lifetime_->mutex, projection.lifetime_->mutex);
    std::scoped_lock owner_locks(mutex_, physical_owner->mutex);
    TT_FATAL(
        l1_pin_owner_->allocator == this && l1_pin_owner_->phase == L1PinOwner::Phase::Live &&
            physical_owner->allocator && physical_owner->phase == L1PinOwner::Phase::Live &&
            source_registration->owner.lock() == l1_pin_owner_ && !source_registration->retired &&
            !child_registration->retired && source.allocator_ == this && allocated_buffers_.contains(backing.get()) &&
            source.owns_data_ && !projection.owns_data_ && source.is_allocated() && projection.is_allocated() &&
            source.buffer_type_ == BufferType::L1 && projection.buffer_type_ == BufferType::L1 &&
            !source.per_core_allocation_ && !source.hooked_allocation_ &&
            projection.allocator_ == physical_owner->allocator && source.device_ == buffer->device() &&
            projection.device_ == buffer->device()->impl().get_device(coordinate) &&
            dynamic_cast<Device*>(projection.device_) && projection.device_->is_initialized() &&
            projection.device_->allocator_impl().get() == physical_owner->allocator &&
            source.address_ == projection.address_,
        "L1 pin requires its actual registered backing and exact local physical child");
    const auto cores = data_cores(*child);
    TT_FATAL(
        std::find(cores.begin(), cores.end(), core) != cores.end() && has_bank(BufferType::L1, core) &&
            physical_owner->allocator->has_bank(BufferType::L1, core),
        "L1 pin requires an exact allocated Worker core");
    const auto bytes = backing->aligned_size_per_bank();
    const auto base = DeviceAddr{source.address_};
    TT_FATAL(
        bytes == child->aligned_size_per_bank() && region.size && region.offset <= bytes &&
            region.size <= bytes - region.offset && base <= std::numeric_limits<DeviceAddr>::max() - bytes &&
            base >= config_->l1_unreserved_base && base + bytes <= config_->worker_l1_size &&
            base >= physical_owner->allocator->config_->l1_unreserved_base &&
            base + bytes <= physical_owner->allocator->config_->worker_l1_size,
        "L1 pin subrange exceeds its actual backing reservation");
    // HYBRID children must still have the exact reservation issued for this
    // backing identity; equal numerical addresses alone cannot authorize a pin.
    if (physical_owner->allocator->config_->allocator_mode == AllocatorMode::HYBRID) {
        const bool reserved =
            std::any_of(physical_owner->mirrors.begin(), physical_owner->mirrors.end(), [&](const auto& entry) {
                const auto& mirror = *entry.second.state;
                return mirror.backing_id == backing->unique_id() && mirror.backing_owner.lock() == l1_pin_owner_ &&
                       mirror.child_lifetime.lock() == projection.lifetime_ && mirror.begin == base &&
                       mirror.end == base + bytes &&
                       std::find(mirror.cores.begin(), mirror.cores.end(), core) != mirror.cores.end();
            });
        TT_FATAL(reserved, "L1 pin requires its actual physical mirror reservation");
    }
    for (const auto& [owner, allocation] :
         {std::pair{l1_pin_owner_, backing.get()}, std::pair{physical_owner, child.get()}}) {
        const auto previous = owner->pins.find(allocation);
        TT_FATAL(
            previous == owner->pins.end() || previous->second != std::numeric_limits<size_t>::max(),
            "L1 allocation pin count is exhausted");
    }
    auto state = std::make_shared<L1AllocationPin::State>(
        physical_owner, child, core, base + region.offset, base + region.offset + region.size);
    state->owner = l1_pin_owner_;
    state->backing = backing.get();
    state->backing_owner = backing;
    state->backing_id = backing->unique_id();
    state->mesh_buffer = buffer;
    const auto [source_count, inserted] = l1_pin_owner_->pins.try_emplace(backing.get(), 0);
    try {
        auto child_count = physical_owner->pins.try_emplace(child.get(), 0).first;
        ++source_count->second;
        ++child_count->second;
    } catch (...) {
        if (inserted) {
            l1_pin_owner_->pins.erase(source_count);
        }
        throw;
    }
    source.lifetime_->l1_pins.fetch_add(1, std::memory_order_release);
    projection.lifetime_->l1_pins.fetch_add(1, std::memory_order_release);
    ++buffer->l1_pins_;
    state->counted = true;
    return L1AllocationPin(std::move(state));
}

AllocatorImpl::AllocatorImpl(const AllocatorConfig& alloc_config) :
    l1_pin_owner_(std::make_shared<L1PinOwner>(this)),
    mutex_(l1_pin_owner_->mutex),
    config_(std::make_unique<AllocatorConfig>(alloc_config)),
    persistent_l1_(
        alloc_config.l1_unreserved_base,
        alloc_config.worker_l1_size - alloc_config.l1_small_size,
        alloc_config.worker_grid),
    view_(std::make_unique<Allocator>(this)),
    tracking_enabled_(trace_allocation_tracking_enabled()),
    traceback_capture_enabled_(tracking_enabled_ && trace_allocation_diagnostics_enabled()),
    skip_program_cache_(trace_allocation_skip_program_cache_enabled()) {
    // Aggregate allocation queries need every tracking-enabled allocator, even
    // when traceback diagnostics are disabled.
    if (tracking_enabled_) {
        register_traceback_allocator(this);
    }
}

void AllocatorImpl::validate_bank_assignments() const {
    TT_ASSERT(not bank_id_to_dram_channel_.empty() and not dram_channel_to_bank_ids_.empty());
    TT_ASSERT(dram_channel_to_bank_ids_.size() == config_->num_dram_channels);
    TT_ASSERT(not bank_id_to_logical_core_.empty() and not logical_core_to_bank_ids_.empty());
}

void AllocatorImpl::init_one_bank_per_channel() {
    // DRAM bank is between unreserved start and trace_region start: UNRESERVED | DRAM BANK | TRACE REGION
    // trace_region_size is the TOTAL trace budget across all DRAM banks (not per-bank). Trace buffers are
    // interleaved evenly across banks, so each bank reserves ceil(trace_region_size / num_banks). This is
    // rounded up to a whole multiple of the max trace buffer page size (rather than just dram_alignment) so
    // that the per-bank reservation always holds a whole number of trace pages: a trace whose total size fits
    // the budget but whose pages skew onto a subset of banks (interleaving biases the leading pages toward the
    // low banks) still fits per-bank. The aggregate reserved capacity (per_bank_trace_size * num_banks) is
    // therefore >= trace_region_size.
    DeviceAddr per_bank_trace_size = 0;
    if (config_->trace_region_size > 0) {
        per_bank_trace_size = round_up(
            div_up(config_->trace_region_size, static_cast<size_t>(config_->num_dram_channels)), kMaxTraceBufPageSize);
    }
    DeviceAddr dram_bank_size = config_->dram_bank_size - config_->dram_unreserved_base - per_bank_trace_size;
    std::vector<int64_t> bank_offsets(config_->num_dram_channels);
    for (uint32_t channel_id = 0; channel_id < config_->num_dram_channels; channel_id++) {
        bank_offsets.at(channel_id) = static_cast<int32_t>(config_->dram_bank_offsets.at(channel_id));
    }
    dram_manager_ = std::make_unique<BankManager>(
        BufferType::DRAM,
        bank_offsets,
        dram_bank_size,
        config_->dram_alignment,
        config_->dram_alignment,
        config_->dram_unreserved_base,
        config_->disable_interleaved);
    for (uint32_t bank_id = 0; bank_id < config_->num_dram_channels; bank_id++) {
        CoreCoord logical_core = CoreCoord{bank_id, 0};
        bank_id_to_dram_channel_.insert({bank_id, bank_id});
        dram_channel_to_bank_ids_.insert({bank_id, {bank_id}});
        logical_core_to_bank_ids_[BufferType::DRAM].insert({logical_core, {bank_id}});
    }
    // Trace buffers are allocated in this region (top-down). Trace region is offset at dram_bank_size + UNRESERVED
    // offset
    trace_buffer_manager_ = std::make_unique<BankManager>(
        BufferType::TRACE,
        bank_offsets,
        per_bank_trace_size,
        config_->dram_alignment,
        config_->dram_alignment,
        dram_bank_size + config_->dram_unreserved_base,
        config_->disable_interleaved);
    for (uint32_t bank_id = 0; bank_id < config_->num_dram_channels; bank_id++) {
        CoreCoord logical_core = CoreCoord{bank_id, 0};
        bank_id_to_dram_channel_.insert({bank_id, bank_id});
        dram_channel_to_bank_ids_.insert({bank_id, {bank_id}});
        logical_core_to_bank_ids_[BufferType::TRACE].insert({logical_core, {bank_id}});
    }
}

void AllocatorImpl::init_one_bank_per_l1() {
    TT_ASSERT(config_->l1_small_size == 0);
    uint32_t num_l1_banks = config_->worker_grid.num_cores();
    // Space up to L1 unreserved base is reserved for risc binaries, kernel args, debug and perf monitoring tools
    DeviceAddr l1_bank_size = config_->worker_l1_size - config_->l1_unreserved_base;
    std::vector<int64_t> bank_offsets(num_l1_banks, 0);
    l1_manager_ = std::make_unique<BankManager>(
        BufferType::L1,
        bank_offsets,
        l1_bank_size,
        config_->l1_alignment,
        config_->dram_alignment,
        config_->l1_unreserved_base,
        config_->disable_interleaved);

    uint32_t bank_id = 0;
    const auto& cores = corerange_to_cores(config_->worker_grid, std::nullopt, true);
    for (const auto& logical_core : cores) {
        bank_id_to_logical_core_.insert({bank_id, logical_core});
        logical_core_to_bank_ids_[BufferType::L1].insert({logical_core, {bank_id}});
        l1_bank_ids_.push_back(L1BankId{bank_id});
        l1_allocator_ids_.emplace(bank_id, BankManager::AllocatorDependencies::AllocatorID{0});
        bank_id++;
    }
}

void AllocatorImpl::verify_safe_allocation() const {
    if (!allocations_unsafe_ || allocation_context_contains("trace_storage")) {
        return;
    }

    // Emit at most once per host thread for the process lifetime, shared across all allocator instances.
    thread_local static bool warning_generated = false;
    if (!warning_generated) {
        log_warning(
            tt::LogMetal,
            "Allocating device buffers is potentially unsafe due to the existence of an active trace. These buffers "
            "may be corrupted once a trace is executed if they are not released before then. Use the trace allocation "
            "tracker to verify.");
        warning_generated = true;
    }
}

DeviceAddr AllocatorImpl::allocate_buffer(Buffer* buffer) {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_FATAL(l1_pin_owner_->phase == L1PinOwner::Phase::Live, "Cannot allocate after allocator withdrawal");
    DeviceAddr address = 0;
    auto size = buffer->aligned_size();
    auto page_size = buffer->aligned_page_size();
    auto buffer_type = buffer->buffer_type();
    auto bottom_up = buffer->impl().bottom_up();
    auto num_cores = buffer->num_cores();
    this->verify_safe_allocation();
    if (config_->disable_interleaved) {
        TT_FATAL(num_cores.has_value(), "Interleaved allocation is disabled, see validate_num_banks");
    }

    // Per-core ownership: independent addresses or one address on selected banks
    if (buffer->impl().per_core_allocation_) {
        TT_FATAL(
            config_->allocator_mode == AllocatorMode::HYBRID,
            "Per-core allocation requires AllocatorMode::HYBRID when opening the device");
        TT_FATAL(buffer_type == BufferType::L1, "per_core_allocation is only supported for L1 buffers");
        using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
        TT_FATAL(buffer->has_shard_spec(), "per_core_allocation requires a shard_spec with core grid");
        const auto& grid = buffer->shard_spec().tensor_shard_spec.grid;
        bool row_major = buffer->shard_spec().tensor_shard_spec.orientation == ShardOrientation::ROW_MAJOR;
        auto cores = corerange_to_cores(grid, std::nullopt, row_major);
        TT_FATAL(!cores.empty(), "per_core_allocation: shard grid resolved to zero cores");
        DeviceAddr alloc_size = buffer->aligned_size_per_bank();

        if (buffer->impl().per_core_address_mode_ ==
            experimental::per_core_allocation::AddressMode::Common) {
            TT_FATAL(allocated_buffers_.count(buffer) == 0 && buffer->impl().per_core_addresses_.empty(),
                     "Common-core buffer already owns an allocation");
            // Resolve every core and prepare all host storage before touching
            // any bank. A missing/service core or duplicate bank must fail
            // before the first reservation, never be silently omitted.
            std::vector<AllocatorID> banks;
            banks.reserve(cores.size());
            std::unordered_set<uint32_t> selected;
            selected.reserve(cores.size());
            std::unordered_map<CoreCoord, DeviceAddr> addrs;
            addrs.reserve(cores.size());
            std::vector<std::pair<DeviceAddr, DeviceAddr>> persistent_ranges;
            for (const auto& core : cores) {
                const auto& ids = logical_core_to_bank_ids_.at(BufferType::L1).at(core);
                TT_FATAL(ids.size() == 1 && selected.insert(ids.front()).second,
                         "Common-core allocation requires one distinct L1 bank per core");
                banks.push_back(l1_allocator_id(L1BankId{ids.front()}));
                TT_FATAL(addrs.emplace(core, 0).second, "Common-core allocation repeats a core");
                const auto occupied = persistent_l1_.occupied_ranges(core);
                persistent_ranges.insert(persistent_ranges.end(), occupied.begin(), occupied.end());
                append_ranges(persistent_ranges, mirror_ranges_locked(core));
            }
            const DeviceAddr common = l1_manager_->allocate_buffer_on_banks(
                alloc_size, page_size, bottom_up, config_->compute_grid, banks, persistent_ranges);
            try {
                for (auto& [core, addr] : addrs) {
                    addr = common;
                }
                TT_FATAL(allocated_buffers_.insert(buffer).second,
                         "Common-core buffer is already registered with this allocator");
                if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
                    this->record_allocation_if_unsafe(buffer);
                }
                // Publish only after every bank and owner record succeeded.
                buffer->impl().per_core_addresses_.swap(addrs);
            } catch (...) {
                for (const auto bank : banks) {
                    l1_manager_->deallocate_buffer(common, bank);
                }
                allocated_buffers_.erase(buffer);
                this->record_deallocation(buffer->unique_id());
                throw;
            }
            return common;
        }
        TT_FATAL(buffer->impl().per_core_address_mode_ ==
                     experimental::per_core_allocation::AddressMode::Independent,
                 "Unknown per-core address mode");

        // Prepare records before the first bank mutation. Each successful bank
        // has a counted slot even if a later placement or owner publication fails.
        std::unordered_map<CoreCoord, DeviceAddr> addrs;
        addrs.reserve(cores.size());
        std::vector<AllocatorID> banks;
        banks.reserve(cores.size());
        for (const auto& core : cores) {
            const auto bank_id = logical_core_to_bank_ids_.at(BufferType::L1).at(core).at(0);
            banks.push_back(l1_allocator_id(L1BankId{bank_id}));
            TT_FATAL(addrs.emplace(core, 0).second, "Independent allocation repeats a core");
        }
        size_t allocated_count = 0;
        try {
            for (size_t index = 0; index < cores.size(); ++index) {
                const auto& core = cores[index];
                auto occupied = persistent_l1_.occupied_ranges(core);
                append_ranges(occupied, mirror_ranges_locked(core));
                addrs.at(core) = l1_manager_->allocate_buffer(
                    alloc_size, page_size, bottom_up, config_->compute_grid, 1, banks[index], occupied);
                ++allocated_count;
            }
            TT_FATAL(
                allocated_buffers_.insert(buffer).second,
                "Independent buffer is already registered with this allocator");
            if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
                this->record_allocation_if_unsafe(buffer);
            }
            buffer->impl().per_core_addresses_.swap(addrs);
        } catch (...) {
            for (size_t index = 0; index < allocated_count; ++index) {
                l1_manager_->deallocate_buffer(addrs.at(cores[index]), banks[index]);
            }
            allocated_buffers_.erase(buffer);
            this->record_deallocation(buffer->unique_id());
            throw;
        }
        return buffer->impl().per_core_addresses_.at(cores[0]);
    }

    switch (buffer_type) {
        case BufferType::DRAM:
            address = dram_manager_->allocate_buffer(size, page_size, bottom_up, config_->compute_grid, num_cores);
            break;
        case BufferType::L1: {
            // In HYBRID mode the per-core allocators hand out addresses this one cannot see, so
            // gather their occupied ranges and keep the lockstep address clear of them.
            //
            // By default that means every bank, since an op may reach the buffer on a core outside
            // its own shard grid; experimental/range_lockstep_allocation/buffer.hpp covers when a
            // buffer may instead be scanned against just the cores it occupies.
            //
            // Either way the scan spans devices: a mesh buffer holds the same address on all of them.
            std::vector<CoreCoord> cores_to_scan;
            const bool scope_to_own_cores =
                experimental::range_lockstep_allocation::is_range_lockstep_allocation(*buffer) ||
                buffer->impl().sub_device_id_.has_value();
            // A tensor carries both specs, so the order matters: the distribution spec wins, as it
            // does in Buffer::num_cores(). Its cores_with_data() is the set that actually gets an
            // allocation, which the shard grid overstates when the data does not fill it.
            if (buffer->impl().sub_device_id_) {
                cores_to_scan = corerange_to_cores(config_->worker_grid);
            } else if (
                const auto& distribution_spec = buffer->buffer_distribution_spec();
                scope_to_own_cores && distribution_spec.has_value()) {
                cores_to_scan = distribution_spec->cores_with_data();
            } else if (scope_to_own_cores && buffer->has_shard_spec()) {
                const auto& grid = buffer->shard_spec().tensor_shard_spec.grid;
                bool row_major = buffer->shard_spec().tensor_shard_spec.orientation == ShardOrientation::ROW_MAJOR;
                cores_to_scan = corerange_to_cores(grid, std::nullopt, row_major);
            }

            // Scanning nothing is not a safe fallback -- it would place the buffer without avoiding
            // anything. set_range_lockstep_allocation() requires one of the two specs and Buffer
            // carries both through, so this cannot fire, but that invariant now lives in another
            // file and this is where it is relied on.
            TT_FATAL(
                !scope_to_own_cores || !cores_to_scan.empty(),
                "range lockstep resolved to zero cores to scan; the buffer must carry a shard spec or a "
                "distribution spec naming the cores it occupies");

            // PrefetcherPipe / persistent L1 regions sit outside BankManager, so lockstep must avoid
            // them too. They stay unscoped under range lockstep: they are reservations this allocator
            // cannot attribute to a core, so there is no smaller set to narrow them to.
            std::vector<std::pair<DeviceAddr, DeviceAddr>> additional_ranges = persistent_l1_.occupied_ranges();
            if (scope_to_own_cores) {
                for (const auto& core : cores_to_scan) {
                    append_ranges(additional_ranges, mirror_ranges_locked(core));
                }
            } else {
                append_ranges(additional_ranges, mirror_ranges_locked());
            }
            if (!hybrid_device_allocators_.empty()) {
                auto gather_from = [&](const AllocatorImpl* dev_alloc, uint32_t bank_id) {
                    auto ranges = dev_alloc->get_l1_allocated_ranges(L1BankId{bank_id});
                    additional_ranges.insert(additional_ranges.end(), ranges.begin(), ranges.end());
                };

                for (auto* dev_alloc : hybrid_device_allocators_) {
                    if (!scope_to_own_cores) {
                        // Each device's own bank count: harvesting varies across a mesh, so the
                        // reference device's count would leave the extra banks of a less-harvested
                        // device unscanned. Pre-existing, kept in step with the narrowed branch.
                        for (const auto bank : dev_alloc->l1_bank_ids()) {
                            gather_from(dev_alloc, *bank);
                        }
                        continue;
                    }
                    for (const auto& core : cores_to_scan) {
                        // Resolve the core in this device's own mapping. L1 bank ids are handed out
                        // per device, in worker-grid order over that device's ComputeAndStore cores,
                        // so a core's bank id here is not necessarily its bank id there once the
                        // compute/dispatch split or the harvesting differs across the mesh.
                        //
                        // A core with no bank contributes nothing: a service core claimed by fast
                        // dispatch is a legal shard core with real L1, but the allocator gives it no
                        // bank, so it holds no per-core ranges to avoid.
                        if (const auto* bank_ids = dev_alloc->find_bank_ids(BufferType::L1, core)) {
                            gather_from(dev_alloc, bank_ids->front());
                        }
                    }
                }
            }
            // The scan above only covers device allocators reachable from a mesh allocator. This
            // allocator's own per-core allocators are subtracted separately, through the dependency
            // graph, and that path is the only one a direct Buffer::create takes. Narrow it the same
            // way, or the same request would be range lockstep through a mesh and full lockstep
            // through a device.
            std::optional<std::unordered_set<uint32_t>> scoped_dependent_allocators;
            if (scope_to_own_cores) {
                scoped_dependent_allocators.emplace();
                for (const auto& core : cores_to_scan) {
                    if (const auto* bank_ids = this->find_bank_ids(BufferType::L1, core)) {
                        scoped_dependent_allocators->insert(l1_allocator_id(L1BankId{bank_ids->front()}).get());
                    }
                }
            }
            // The loop above reaches only local devices; co-owning ranks' per-bank reservations
            // arrive here. compute_available_addresses() sorts and coalesces the combined list,
            // so unsorted and overlapping ranges are fine.
            additional_ranges.insert(
                additional_ranges.end(), hybrid_remote_occupied_ranges_.begin(), hybrid_remote_occupied_ranges_.end());
            address = l1_manager_->allocate_buffer(
                size,
                page_size,
                bottom_up,
                config_->compute_grid,
                num_cores,
                BankManager::AllocatorDependencies::AllocatorID{0},
                additional_ranges,
                scoped_dependent_allocators);
            break;
        }
        case BufferType::L1_SMALL: {
            TT_FATAL(num_cores.has_value(), "L1_SMALL only supports sharded allocations, see validate_num_banks");
            address = l1_small_manager_->allocate_buffer(size, page_size, bottom_up, config_->compute_grid, num_cores);
            break;
        }
        case BufferType::TRACE:
            address =
                trace_buffer_manager_->allocate_buffer(size, page_size, bottom_up, config_->compute_grid, num_cores);
            break;
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
    try {
        TT_FATAL(allocated_buffers_.insert(buffer).second, "Buffer is already registered with this allocator");
        if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
            this->record_allocation_if_unsafe(buffer);
        }
    } catch (...) {
        // BufferImpl has not published address_ yet: roll back the exact address
        // returned by the bank directly, without public Buffer deallocation.
        switch (buffer_type) {
            case BufferType::DRAM: dram_manager_->deallocate_buffer(address); break;
            case BufferType::L1: l1_manager_->deallocate_buffer(address); break;
            case BufferType::L1_SMALL: l1_small_manager_->deallocate_buffer(address); break;
            case BufferType::TRACE: trace_buffer_manager_->deallocate_buffer(address); break;
            default: break;
        }
        allocated_buffers_.erase(buffer);
        this->record_deallocation(buffer->unique_id());
        throw;
    }
    return address;
}

void AllocatorImpl::deallocate_buffer(Buffer* buffer) {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_FATAL(!l1_pin_owner_->pins.contains(buffer), "Cannot deallocate an L1 allocation with live pins");
    auto address = buffer->address();
    auto buffer_type = buffer->buffer_type();

    // Per-core deallocation path
    if (buffer->impl().per_core_allocation_) {
        TT_FATAL(buffer_type == BufferType::L1, "per_core_allocation is only supported for L1 buffers");
        using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
        for (const auto& [core, addr] : buffer->impl().per_core_addresses_) {
            auto bank_id = logical_core_to_bank_ids_.at(BufferType::L1).at(core).at(0);
            l1_manager_->deallocate_buffer(addr, l1_allocator_id(L1BankId{bank_id}));
        }
        allocated_buffers_.erase(buffer);
        if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
            this->record_deallocation(buffer->unique_id());
        }
        return;
    }

    switch (buffer_type) {
        case BufferType::DRAM: dram_manager_->deallocate_buffer(address); break;
        case BufferType::L1: l1_manager_->deallocate_buffer(address); break;
        case BufferType::L1_SMALL: l1_small_manager_->deallocate_buffer(address); break;
        case BufferType::TRACE: trace_buffer_manager_->deallocate_buffer(address); break;
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
    allocated_buffers_.erase(buffer);
    if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
        this->record_deallocation(buffer->unique_id());
    }
}

void AllocatorImpl::deallocate_buffers() {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_FATAL(l1_pin_owner_->mirrors.empty(), "Cannot replace live borrowed L1 reservations");
    for (const auto& [id, registration] : l1_pin_owner_->registrations) {
        TT_FATAL(registration->mirrors.empty(), "Cannot replace allocations with live physical mirrors");
    }
    TT_FATAL(
        l1_pin_owner_->pins.empty() && l1_pin_owner_->active_releases == 0,
        "Cannot release allocator buffers with live L1 pins or pending pin releases");
    dram_manager_->deallocate_all();
    l1_manager_->deallocate_all();
    l1_small_manager_->deallocate_all();
    trace_buffer_manager_->deallocate_all();
    if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
        this->record_all_deallocations();
    }
}

void AllocatorImpl::set_hybrid_device_allocators(const std::vector<AllocatorImpl*>& device_allocators) {
    std::lock_guard<std::mutex> lock(mutex_);
    hybrid_device_allocators_ = device_allocators;
}

void AllocatorImpl::clear_hybrid_device_allocators() {
    std::lock_guard<std::mutex> lock(mutex_);
    hybrid_device_allocators_.clear();
}

void AllocatorImpl::set_hybrid_remote_occupied_ranges(std::vector<std::pair<DeviceAddr, DeviceAddr>> ranges) {
    std::lock_guard<std::mutex> lock(mutex_);
    hybrid_remote_occupied_ranges_ = std::move(ranges);
}

void AllocatorImpl::clear_hybrid_remote_occupied_ranges() {
    std::lock_guard<std::mutex> lock(mutex_);
    hybrid_remote_occupied_ranges_.clear();
}

bool AllocatorImpl::try_begin_hybrid_allocation(const std::vector<AllocatorImpl*>& device_allocators) {
    bool expected = false;
    if (!hybrid_allocation_in_progress_.compare_exchange_strong(expected, true)) {
        return false;
    }
    set_hybrid_device_allocators(device_allocators);
    return true;
}

void AllocatorImpl::end_hybrid_allocation() {
    clear_hybrid_remote_occupied_ranges();
    clear_hybrid_device_allocators();
    hybrid_allocation_in_progress_.store(false);
}

namespace {
void append_ranges(L1Ranges& destination, const L1Ranges& source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

void normalize_ranges(L1Ranges& ranges) {
    std::sort(ranges.begin(), ranges.end());
    size_t used = 0;
    for (const auto& range : ranges) {
        if (range.first >= range.second) {
            continue;
        }
        if (used && range.first <= ranges[used - 1].second) {
            ranges[used - 1].second = std::max(ranges[used - 1].second, range.second);
        } else {
            ranges[used++] = range;
        }
    }
    ranges.resize(used);
}

bool overlaps(const L1Ranges& ranges, DeviceAddr begin, DeviceAddr end) {
    return std::any_of(
        ranges.begin(), ranges.end(), [&](const auto& range) { return begin < range.second && range.first < end; });
}

std::vector<CoreCoord> data_cores(const Buffer& buffer) {
    if (const auto& distribution = buffer.buffer_distribution_spec(); distribution) {
        return distribution->cores_with_data();
    }
    TT_FATAL(buffer.has_shard_spec(), "L1 pin requires a typed sharded core domain");
    const auto& spec = buffer.shard_spec().tensor_shard_spec;
    return corerange_to_cores(spec.grid, std::nullopt, spec.orientation == ShardOrientation::ROW_MAJOR);
}

struct L1Block {
    DeviceAddr begin;
    DeviceAddr end;
    bool occupied;
};
std::vector<L1Block> projected_blocks(std::pair<DeviceAddr, DeviceAddr> bounds, L1Ranges ranges) {
    normalize_ranges(ranges);
    std::vector<L1Block> blocks;
    auto cursor = bounds.first;
    for (auto [begin, end] : ranges) {
        begin = std::max(begin, bounds.first);
        end = std::min(end, bounds.second);
        if (begin >= end) {
            continue;
        }
        if (cursor < begin) {
            blocks.push_back({cursor, begin, false});
        }
        blocks.push_back({begin, end, true});
        cursor = end;
    }
    if (cursor < bounds.second) {
        blocks.push_back({cursor, bounds.second, false});
    }
    return blocks;
}
MemoryBlockTable block_table(const std::vector<L1Block>& blocks, DeviceAddr offset) {
    MemoryBlockTable table;
    table.reserve(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& block = blocks[i];
        table.push_back(
            {{"blockID", std::to_string(i)},
             {"address", std::to_string(block.begin - offset)},
             {"size", std::to_string(block.end - block.begin)},
             {"prevID", i ? std::to_string(i - 1) : "-1"},
             {"nextID", i + 1 < blocks.size() ? std::to_string(i + 1) : "-1"},
             {"allocated", block.occupied ? "yes" : "no"}});
    }
    return table;
}
}  // namespace

std::vector<std::pair<DeviceAddr, DeviceAddr>> AllocatorImpl::mirror_ranges_locked(
    std::optional<CoreCoord> core) const {
    L1Ranges ranges;
    ranges.reserve(l1_pin_owner_->mirrors.size());
    for (const auto& [id, entry] : l1_pin_owner_->mirrors) {
        const auto& mirror = *entry.state;
        if (!core || std::find(mirror.cores.begin(), mirror.cores.end(), *core) != mirror.cores.end()) {
            ranges.emplace_back(mirror.begin, mirror.end);
        }
    }
    normalize_ranges(ranges);
    return ranges;
}

BankManager::AllocatorDependencies::AllocatorID AllocatorImpl::l1_allocator_id(L1BankId bank) const {
    const auto slot = l1_allocator_ids_.find(*bank);
    TT_FATAL(slot != l1_allocator_ids_.end(), "Unknown physical L1 bank {}", *bank);
    return slot->second;
}

L1Ranges AllocatorImpl::l1_ranges_locked(std::optional<L1BankId> bank) const {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    auto ranges = l1_manager_->allocated_ranges(AllocatorID{0});
    if (!bank) {
        if (config_->allocator_mode == AllocatorMode::HYBRID) {
            for (const auto actual_bank : l1_bank_ids_) {
                append_ranges(ranges, l1_manager_->allocated_ranges(l1_allocator_id(actual_bank)));
            }
        }
        append_ranges(ranges, mirror_ranges_locked());
    } else {
        const auto slot = l1_allocator_id(*bank);
        const auto core = bank_id_to_logical_core_.at(**bank);
        if (config_->allocator_mode == AllocatorMode::HYBRID) {
            append_ranges(ranges, l1_manager_->allocated_ranges(slot));
        }
        append_ranges(ranges, mirror_ranges_locked(core));
    }
    normalize_ranges(ranges);
    return ranges;
}

L1Ranges AllocatorImpl::get_l1_allocated_ranges() const {
    std::lock_guard lock(mutex_);
    return l1_ranges_locked();
}

L1Ranges AllocatorImpl::get_l1_allocated_ranges(L1BankId bank) const {
    std::lock_guard lock(mutex_);
    return l1_ranges_locked(bank);
}

DeviceAddr AllocatorImpl::allocate_scoped_l1(Buffer& buffer, const SubDeviceL1Scope::Lease& lease) {
    auto& impl = buffer.impl();
    TT_FATAL(lease.state_ && impl.l1_scope_ &&
                 impl.l1_scope_->state_ == lease.state_->scope && &lease.allocator() == this &&
                 impl.device_ == &lease.device(),
             "Scoped allocation requires its original same-generation lease");
    const auto& primary = lease.state_->primary;
    const auto& physical = lease.state_->physical;
    auto registration = impl.lifetime_->registration;
    TT_FATAL(primary == l1_pin_owner_ && physical != primary && registration,
             "Scoped allocation requires distinct original registered domains");
    auto record = registration->state_;
    const auto& grid = buffer.shard_spec().tensor_shard_spec.grid;
    auto cores = corerange_to_cores(grid, std::nullopt,
                                  buffer.shard_spec().tensor_shard_spec.orientation == ShardOrientation::ROW_MAJOR);
    TT_FATAL(!cores.empty() && lease.cores().contains(grid), "Scoped allocation leaves its Tensix group");
    const auto bytes = buffer.aligned_size_per_bank();
    std::vector<BankManager::AllocatorDependencies::AllocatorID> banks;
    std::unordered_map<CoreCoord, DeviceAddr> addresses;
    banks.reserve(cores.size());
    addresses.reserve(cores.size());
    std::unordered_set<uint32_t> selected;
    selected.reserve(cores.size());
    for (const auto& core : cores) {
        const auto* actual = find_bank_ids(BufferType::L1, core);
        TT_FATAL(actual && actual->size() == 1 && selected.insert(actual->front()).second,
                 "Scoped Common requires one distinct actual bank per selected core");
        banks.push_back(l1_allocator_id(L1BankId{actual->front()}));
        addresses.emplace(core, 0);
    }
    auto mirror = std::make_shared<MirrorReservation::State>();
    mirror->owner = physical;
    mirror->backing_id = buffer.unique_id();
    mirror->backing_owner = primary;
    mirror->child_lifetime = impl.lifetime_;
    mirror->cores = cores;
    // Its owning handle is prepared before physical publication. If node
    // insertion fails, that handle must never destroy under either owner lock.
    std::optional<MirrorReservation> mirror_handle;
    mirror_handle.emplace(MirrorReservation(mirror));
    auto seal = lease.state_->physical_allocator->persistent_l1_.seal(grid);
    std::scoped_lock lock(primary->mutex, physical->mutex);
    auto* device_allocator = physical->allocator;
    TT_FATAL(primary->allocator == this && device_allocator == lease.state_->physical_allocator && primary->phase == L1PinOwner::Phase::Live &&
                 physical->phase == L1PinOwner::Phase::Live && impl.owns_data_ &&
                 impl.per_core_allocation_ && !impl.hooked_allocation_ && impl.buffer_type_ == BufferType::L1 &&
                 impl.per_core_address_mode_ == experimental::per_core_allocation::AddressMode::Common &&
                 record->owner.lock() == primary && !record->retired &&
                 primary->registrations.contains(buffer.unique_id()) &&
                 primary->registrations.at(buffer.unique_id()) == record &&
                 record->device_domains.size() == 1 && record->device_domains.front().lock() == physical &&
                 allocated_buffers_.count(&buffer) == 0 && impl.per_core_addresses_.empty(),
             "Scoped allocation lost original live owner/registration authority");
    verify_safe_allocation();
    record->mirrors.reserve(record->mirrors.size() + 1);
    L1Ranges occupied;
    for (const auto& core : cores) {
        const auto* physical_banks = device_allocator->find_bank_ids(BufferType::L1, core);
        const auto* primary_banks = find_bank_ids(BufferType::L1, core);
        TT_FATAL(physical_banks && physical_banks->size() == 1 && *physical_banks == *primary_banks,
                 "Scoped bank identity differs from the original physical mapping");
        append_ranges(occupied, device_allocator->l1_ranges_locked(L1BankId{physical_banks->front()}));
        append_ranges(occupied, device_allocator->persistent_l1_.occupied_ranges(core));
        append_ranges(occupied, persistent_l1_.occupied_ranges(core));
    }
    TT_FATAL(physical->next_mirror_id != std::numeric_limits<size_t>::max(), "Physical mirror identity exhausted");
    mirror->id = physical->next_mirror_id + 1;
    const DeviceAddr common = l1_manager_->allocate_buffer_on_banks(
        bytes, buffer.aligned_page_size(), impl.bottom_up(), config_->compute_grid, banks, occupied);
    bool mirror_published = false;
    try {
        // Page padding and algorithm minimum/alignment belong to the real
        // reservation. The Buffer's logical extent only bounds accessible data.
        const auto reserved_bytes = l1_manager_->allocation_size(common, banks.front());
        TT_FATAL(reserved_bytes && *reserved_bytes >= bytes &&
                     common <= std::numeric_limits<DeviceAddr>::max() - *reserved_bytes,
                 "Scoped allocation has no complete primary bank reservation");
        for (const auto bank : banks) {
            TT_FATAL(l1_manager_->allocation_size(common, bank) == reserved_bytes,
                     "Scoped Common banks disagree on their actual reservation extent");
        }
        const auto bounds = device_allocator->l1_manager_->allocation_bounds();
        TT_FATAL(common >= bounds.first && common + *reserved_bytes <= bounds.second,
                 "Scoped reservation exceeds its physical aperture");
        mirror->begin = common;
        mirror->end = common + *reserved_bytes;
        for (auto& [core, address] : addresses) { address = common; }
        TT_FATAL(physical->mirrors.emplace(
                     mirror->id, L1PinOwner::MirrorEntry{mirror, std::move(seal)}).second,
                 "Scoped physical mirror identity is already present");
        mirror_published = true;
        TT_FATAL(allocated_buffers_.insert(&buffer).second, "Scoped allocation is already owned");
        if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
            record_allocation_if_unsafe(&buffer);
        }
        record->mirrors.push_back(std::move(*mirror_handle));
        impl.per_core_addresses_.swap(addresses);
        physical->next_mirror_id = mirror->id;
    } catch (...) {
        if (mirror_published) { physical->mirrors.erase(mirror->id); }
        for (const auto bank : banks) { l1_manager_->deallocate_buffer(common, bank); }
        allocated_buffers_.erase(&buffer);
        record_deallocation(buffer.unique_id());
        throw;
    }
    return common;
}

void AllocatorImpl::mirror_l1(const std::shared_ptr<Buffer>& backing, const std::shared_ptr<Buffer>& child) {
    TT_FATAL(backing && child && backing != child, "Mirror requires distinct backing and physical projection");
    auto& source = backing->impl();
    auto& projection = child->impl();
    TT_FATAL(
        source.lifetime_->registration && projection.lifetime_->registration,
        "Mirror requires original allocator registrations");
    const auto source_state = source.lifetime_->registration->state_;
    const auto source_owner = source_state->owner.lock();
    TT_FATAL(source_owner && source_owner != l1_pin_owner_, "Mirror requires its distinct live backing owner");
    std::scoped_lock lifetime_lock(source.lifetime_->mutex, projection.lifetime_->mutex);
    std::scoped_lock owner_lock(source_owner->mutex, mutex_);
    TT_FATAL(
        source_owner->allocator && source_owner->phase == L1PinOwner::Phase::Live && l1_pin_owner_->allocator == this &&
            l1_pin_owner_->phase == L1PinOwner::Phase::Live && !source_state->retired &&
            source_owner->registrations.contains(backing->unique_id()) &&
            source_owner->registrations.at(backing->unique_id()).get() == source_state.get() &&
            source_owner->allocator->allocated_buffers_.contains(backing.get()) && source.owns_data_ &&
            !projection.owns_data_ && projection.allocator_ == this && backing->is_allocated() &&
            child->is_allocated() && source.buffer_type_ == BufferType::L1 &&
            projection.buffer_type_ == BufferType::L1 && !source.per_core_allocation_ && !source.hooked_allocation_ &&
            backing->address() == child->address(),
        "Mirror requires its actual live backing and exact child allocation");
    const auto begin = DeviceAddr{child->address()};
    const auto bytes = backing->aligned_size_per_bank();
    TT_FATAL(
        bytes && child->aligned_size_per_bank() == bytes && begin <= std::numeric_limits<DeviceAddr>::max() - bytes,
        "Mirror extent is invalid");
    const auto end = begin + bytes;
    std::vector<CoreCoord> cores;
    if (source.range_lockstep_allocation_) {
        for (const auto& core : data_cores(*backing)) {
            // Service cores have their own allocator and no worker bank here.
            if (has_bank(BufferType::L1, core)) {
                cores.push_back(core);
            }
        }
    } else {
        // Ordinary lockstep spans each physical allocator's own banks. A local
        // subdevice narrows that domain to its group, never to its shard subset.
        for (const auto& [bank, core] : bank_id_to_logical_core_) {
            if (!source.sub_device_id_ || source_owner->allocator->config_->worker_grid.contains(core)) {
                cores.push_back(core);
            }
        }
    }
    if (cores.empty()) {
        return;  // A service-core-only projection creates no worker-bank mirror.
    }
    std::set<CoreRange> core_ranges;
    for (const auto& core : cores) {
        core_ranges.emplace(core, core);
    }
    // Seal first: arena allocations made before the seal are checked below;
    // later allocations on these cores are rejected by the same arena authority.
    auto seal = persistent_l1_.seal(CoreRangeSet(std::move(core_ranges)));
    const auto bounds = l1_manager_->allocation_bounds();
    TT_FATAL(begin >= bounds.first && end <= bounds.second, "Mirror exceeds physical L1 aperture");
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    TT_FATAL(
        !overlaps(l1_manager_->allocated_ranges(AllocatorID{0}), begin, end),
        "Mirror conflicts with a physical lockstep allocation");
    for (const auto& core : cores) {
        const auto bank = find_bank_ids(BufferType::L1, core)->front();
        TT_FATAL(
            !overlaps(l1_manager_->allocated_ranges(l1_allocator_id(L1BankId{bank})), begin, end) &&
                !overlaps(persistent_l1_.occupied_ranges(core), begin, end) &&
                !overlaps(mirror_ranges_locked(core), begin, end),
            "Mirror conflicts with live physical occupancy on core {}",
            core.str());
    }
    TT_FATAL(l1_pin_owner_->next_mirror_id != std::numeric_limits<size_t>::max(), "Mirror identity exhausted");
    const auto id = l1_pin_owner_->next_mirror_id + 1;
    auto state = std::make_shared<MirrorReservation::State>(MirrorReservation::State{
        l1_pin_owner_, id, backing->unique_id(), source_owner, projection.lifetime_, begin, end, std::move(cores)});
    // Reserve the owning handle slot before publishing physical identity. Failed
    // node insertion leaves seal and state local; appending its handle cannot allocate.
    source_state->mirrors.reserve(source_state->mirrors.size() + 1);
    TT_FATAL(
        l1_pin_owner_->mirrors.emplace(id, L1PinOwner::MirrorEntry{state, std::move(seal)}).second,
        "Mirror identity is already present");
    l1_pin_owner_->next_mirror_id = id;
    source_state->mirrors.push_back(MirrorReservation(std::move(state)));
}

std::unordered_set<Buffer*> AllocatorImpl::get_allocated_buffers() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocated_buffers_;
}

size_t AllocatorImpl::get_num_allocated_buffers() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocated_buffers_.size();
}

uint32_t AllocatorImpl::get_num_banks(const BufferType& buffer_type) const {
    // Don't lock mutex_ because the number of banks is a constant and does not change.
    switch (buffer_type) {
        case BufferType::DRAM: return dram_manager_->num_banks();
        case BufferType::L1: return l1_manager_->num_banks();
        case BufferType::L1_SMALL: return l1_small_manager_->num_banks();
        case BufferType::TRACE: return trace_buffer_manager_->num_banks();
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
    return 0;
}

DeviceAddr AllocatorImpl::get_bank_size(const BufferType& buffer_type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    switch (buffer_type) {
        case BufferType::DRAM: return dram_manager_->bank_size();
        case BufferType::L1: return l1_manager_->bank_size();
        case BufferType::L1_SMALL: return l1_small_manager_->bank_size();
        case BufferType::TRACE: return trace_buffer_manager_->bank_size();
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
    return 0;
}

uint32_t AllocatorImpl::get_dram_channel_from_bank_id(uint32_t bank_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_ASSERT(bank_id_to_dram_channel_.contains(bank_id));
    return bank_id_to_dram_channel_.at(bank_id);
}

CoreCoord AllocatorImpl::get_logical_core_from_bank_id(uint32_t bank_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_ASSERT(bank_id_to_logical_core_.contains(bank_id));
    return bank_id_to_logical_core_.at(bank_id);
}

int32_t AllocatorImpl::get_bank_offset(BufferType buffer_type, uint32_t bank_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    switch (buffer_type) {
        case BufferType::DRAM: return dram_manager_->bank_offset(bank_id);
        case BufferType::L1: return l1_manager_->bank_offset(bank_id);
        case BufferType::L1_SMALL: return l1_small_manager_->bank_offset(bank_id);
        case BufferType::TRACE: return trace_buffer_manager_->bank_offset(bank_id);
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
}

const std::vector<uint32_t>& AllocatorImpl::get_bank_ids_from_dram_channel(uint32_t dram_channel) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!dram_channel_to_bank_ids_.contains(dram_channel)) {
        TT_THROW("No DRAM bank exists for DRAM channel {}", dram_channel);
    }
    return dram_channel_to_bank_ids_.at(dram_channel);
}

const std::vector<uint32_t>& AllocatorImpl::get_bank_ids_from_logical_core(
    BufferType buffer_type, const CoreCoord& logical_core) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!logical_core_to_bank_ids_.at(buffer_type).contains(logical_core)) {
        TT_THROW("No {} bank exists for core {}", enchantum::to_string(buffer_type), logical_core.str());
    }
    return logical_core_to_bank_ids_.at(buffer_type).at(logical_core);
}

const std::vector<uint32_t>* AllocatorImpl::find_bank_ids(BufferType buffer_type, const CoreCoord& logical_core) const {
    // Don't lock mutex_ because logical_core_to_bank_ids_ is populated during init and is not
    // mutated afterwards, the same reasoning get_num_banks() relies on.
    auto banks = logical_core_to_bank_ids_.find(buffer_type);
    if (banks == logical_core_to_bank_ids_.end()) {
        return nullptr;
    }
    auto core_banks = banks->second.find(logical_core);
    return core_banks == banks->second.end() ? nullptr : &core_banks->second;
}

bool AllocatorImpl::has_bank(BufferType buffer_type, const CoreCoord& logical_core) const {
    return this->find_bank_ids(buffer_type, logical_core) != nullptr;
}

const AllocatorConfig& AllocatorImpl::get_config() const { return *config_; }

uint32_t AllocatorImpl::get_alignment(BufferType buffer_type) const {
    switch (buffer_type) {
        case BufferType::DRAM:
        case BufferType::TRACE: return config_->dram_alignment;
        case BufferType::L1:
        case BufferType::L1_SMALL: return config_->l1_alignment;
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
}

size_t AllocatorImpl::get_worker_l1_size() const { return config_->worker_l1_size; }

DeviceAddr AllocatorImpl::get_base_allocator_addr(const HalMemType& mem_type) const {
    switch (mem_type) {
        case HalMemType::DRAM: return config_->dram_unreserved_base;
        case HalMemType::L1: return config_->l1_unreserved_base;
        default: {
            TT_THROW("Allocator does not support allocating in {}", enchantum::to_string(mem_type));
        }
    }
    return 0;
}

Statistics AllocatorImpl::get_statistics(const BufferType& buffer_type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    Statistics stats;
    switch (buffer_type) {
        case BufferType::DRAM: return dram_manager_->get_statistics();
        case BufferType::L1: {
            const auto bounds = l1_manager_->allocation_bounds();
            Statistics result{};
            result.total_allocatable_size_bytes = bounds.second - bounds.first;
            for (const auto& block :
                 projected_blocks(bounds, l1_ranges_locked())) {
                const auto bytes = block.end - block.begin;
                if (block.occupied) {
                    result.total_allocated_bytes += bytes;
                } else {
                    result.total_free_bytes += bytes;
                    result.largest_free_block_bytes = std::max(result.largest_free_block_bytes, bytes);
                }
            }
            return result;
        }
        case BufferType::L1_SMALL: return l1_small_manager_->get_statistics();
        case BufferType::TRACE: return trace_buffer_manager_->get_statistics();
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
    return stats;
}

MemoryBlockTable AllocatorImpl::get_memory_block_table(const BufferType& buffer_type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    switch (buffer_type) {
        case BufferType::DRAM: return dram_manager_->get_memory_block_table();
        case BufferType::L1:
            return block_table(
                projected_blocks(
                    l1_manager_->allocation_bounds(),
                    l1_ranges_locked()),
                config_->l1_unreserved_base);
        case BufferType::L1_SMALL: return l1_small_manager_->get_memory_block_table();
        case BufferType::TRACE: return trace_buffer_manager_->get_memory_block_table();
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
}

void AllocatorImpl::dump_memory_blocks(const BufferType& buffer_type, std::ostream& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    switch (buffer_type) {
        case BufferType::DRAM: dram_manager_->dump_blocks(out); break;
        case BufferType::L1:
            for (const auto& block : projected_blocks(
                     l1_manager_->allocation_bounds(),
                     l1_ranges_locked())) {
                out << "[" << block.begin << ", " << block.end << ") " << (block.occupied ? "allocated" : "free")
                    << "\n";
            }
            break;
        case BufferType::L1_SMALL: l1_small_manager_->dump_blocks(out); break;
        case BufferType::TRACE: trace_buffer_manager_->dump_blocks(out); break;
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
}

std::optional<DeviceAddr> AllocatorImpl::get_lowest_occupied_l1_address(uint32_t bank_id) const {
    std::lock_guard lock(mutex_);
    const auto ranges = l1_ranges_locked(L1BankId{bank_id});
    return ranges.empty() ? std::nullopt : std::make_optional(ranges.front().first + l1_manager_->bank_offset(bank_id));
}

void AllocatorImpl::shrink_allocator_size(const BufferType& buffer_type, DeviceAddr shrink_size, bool bottom_up) {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_FATAL(
        buffer_type != BufferType::L1 || l1_pin_owner_->mirrors.empty(),
        "Cannot change the L1 aperture with live borrowed reservations");
    switch (buffer_type) {
        case BufferType::DRAM: dram_manager_->shrink_size(shrink_size, bottom_up); break;
        case BufferType::L1: l1_manager_->shrink_size(shrink_size, bottom_up); break;
        case BufferType::L1_SMALL: l1_small_manager_->shrink_size(shrink_size, bottom_up); break;
        case BufferType::TRACE: trace_buffer_manager_->shrink_size(shrink_size, bottom_up); break;
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
}

void AllocatorImpl::reset_allocator_size(const BufferType& buffer_type) {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_FATAL(
        buffer_type != BufferType::L1 || l1_pin_owner_->mirrors.empty(),
        "Cannot change the L1 aperture with live borrowed reservations");
    switch (buffer_type) {
        case BufferType::DRAM: dram_manager_->reset_size(); break;
        case BufferType::L1: l1_manager_->reset_size(); break;
        case BufferType::L1_SMALL: l1_small_manager_->reset_size(); break;
        case BufferType::TRACE: trace_buffer_manager_->reset_size(); break;
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
}

void AllocatorImpl::begin_dram_high_water_mark_tracking() {
    std::lock_guard<std::mutex> lock(mutex_);
    dram_manager_->begin_high_water_mark_tracking();
}

DeviceAddr AllocatorImpl::end_dram_high_water_mark_tracking() {
    std::lock_guard<std::mutex> lock(mutex_);
    return dram_manager_->end_high_water_mark_tracking();
}

DeviceAddr AllocatorImpl::get_dram_high_water_mark() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dram_manager_->get_high_water_mark();
}

DeviceAddr AllocatorImpl::get_dram_allocation_high_water_mark() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dram_manager_->get_allocation_high_water_mark();
}

DeviceAddr AllocatorImpl::get_dram_deletion_high_water_mark() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dram_manager_->get_deletion_high_water_mark();
}

void AllocatorImpl::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_FATAL(l1_pin_owner_->mirrors.empty(), "Cannot replace live borrowed L1 reservations");
    for (const auto& [id, registration] : l1_pin_owner_->registrations) {
        TT_FATAL(registration->mirrors.empty(), "Cannot replace allocations with live physical mirrors");
    }
    TT_FATAL(
        l1_pin_owner_->pins.empty() && l1_pin_owner_->active_releases == 0,
        "Cannot clear an allocator with live L1 pins or pending pin releases");
    dram_manager_->clear();
    l1_manager_->clear();
    l1_small_manager_->clear();
    trace_buffer_manager_->clear();
    if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
        this->record_all_deallocations();
    }
}

void AllocatorConfig::reset() {
    dram_bank_offsets.clear();
    core_type_from_noc_coord_table.clear();
    worker_log_to_virtual_routing_x.clear();
    worker_log_to_virtual_routing_y.clear();
    l1_bank_remap.clear();
}

void AllocatorImpl::withdraw_allocations() noexcept {
    decltype(l1_pin_owner_->registrations) registrations;
    decltype(l1_pin_owner_->mirrors) mirrors;
    {
        std::unique_lock lock(mutex_);
        if (l1_pin_owner_->phase != L1PinOwner::Phase::Live) {
            // Followers wait for the leader's cross-domain cleanup as well.
            l1_pin_owner_->releases_finished.wait(
                lock, [&] { return l1_pin_owner_->phase == L1PinOwner::Phase::Withdrawn; });
            return;
        }
        l1_pin_owner_->phase = L1PinOwner::Phase::Withdrawing;
        l1_pin_owner_->releases_finished.wait(lock, [&] { return l1_pin_owner_->active_releases == 0; });
        // Zero tickets and authority detach are one uninterrupted critical section.
        l1_pin_owner_->allocator = nullptr;
        for (auto& [id, registration] : l1_pin_owner_->registrations) {
            registration->retired = true;
        }
        registrations.swap(l1_pin_owner_->registrations);
        mirrors.swap(l1_pin_owner_->mirrors);
        l1_pin_owner_->pins.clear();
        allocated_buffers_.clear();
    }
    // Never acquire a Buffer Lifetime mutex or another owner while holding ours.
    // Weak promotion and last reference destruction are also outside that lock.
    for (auto& [id, registration] : registrations) {
        if (auto lifetime = registration->lifetime.lock()) {
            lifetime->allocation_status = BufferImpl::AllocationStatus::DEALLOCATED;
        }
        registration->mirrors.clear();
    }
    for (const auto& [id, entry] : mirrors) {
        if (auto lifetime = entry.state->child_lifetime.lock()) {
            lifetime->allocation_status = BufferImpl::AllocationStatus::DEALLOCATED;
        }
    }
    mirrors.clear();
    registrations.clear();
    {
        std::lock_guard lock(mutex_);
        l1_pin_owner_->phase = L1PinOwner::Phase::Withdrawn;
    }
    l1_pin_owner_->releases_finished.notify_all();
}

AllocatorImpl::~AllocatorImpl() {
    withdraw_allocations();
    if (tracking_enabled_) {
        unregister_traceback_allocator(this);
    }
    this->clear_trace_allocation_state();
    // Bank destruction frees its containers directly. Do not clear/reinitialize
    // FreeListOpt during noexcept owner teardown.
}

AllocatorState AllocatorImpl::extract_state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_FATAL(l1_pin_owner_->mirrors.empty(), "AllocatorState cannot transfer borrowed L1 reservation authority");
    for (const auto& [id, registration] : l1_pin_owner_->registrations) {
        TT_FATAL(registration->mirrors.empty(), "AllocatorState cannot transfer backing mirror authority");
    }
    for (auto* buf : allocated_buffers_) {
        TT_FATAL(!buf->impl().per_core_allocation_, "extract_state does not yet support per-core L1 allocations");
    }

    std::unordered_map<BufferType, AllocatorState::BufferTypeState> states_per_buffer_type;

    // Extract state for each supported buffer type
    constexpr std::array<BufferType, 4> BUFFER_TYPES = {
        BufferType::DRAM, BufferType::L1, BufferType::L1_SMALL, BufferType::TRACE};

    for (const auto& buffer_type : BUFFER_TYPES) {
        const BankManager* manager = nullptr;
        switch (buffer_type) {
            case BufferType::DRAM: manager = dram_manager_.get(); break;
            case BufferType::L1: manager = l1_manager_.get(); break;
            case BufferType::L1_SMALL: manager = l1_small_manager_.get(); break;
            case BufferType::TRACE: manager = trace_buffer_manager_.get(); break;
            default: continue;
        }

        if (manager) {
            auto buffer_type_state = manager->extract_state(BankManager::AllocatorDependencies::AllocatorID{0});
            states_per_buffer_type[buffer_type] = std::move(buffer_type_state);
        }
    }

    // Copy allocated buffer pointers
    std::vector<Buffer*> all_allocated_buffers(allocated_buffers_.begin(), allocated_buffers_.end());
    return AllocatorState(std::move(states_per_buffer_type), std::move(all_allocated_buffers));
}

void AllocatorImpl::override_state(const AllocatorState& state) {
    std::lock_guard<std::mutex> lock(mutex_);
    TT_FATAL(l1_pin_owner_->mirrors.empty(), "Cannot replace live borrowed L1 reservations");
    for (const auto& [id, registration] : l1_pin_owner_->registrations) {
        TT_FATAL(registration->mirrors.empty(), "Cannot replace allocations with live physical mirrors");
    }
    TT_FATAL(
        l1_pin_owner_->pins.empty() && l1_pin_owner_->active_releases == 0,
        "Cannot replace allocator state with live L1 pins or pending pin releases");
    for (auto* buf : allocated_buffers_) {
        TT_FATAL(!buf->impl().per_core_allocation_, "override_state does not yet support per-core L1 allocations");
    }

    // Clear all buffer types
    dram_manager_->deallocate_all();
    l1_manager_->deallocate_all();
    l1_small_manager_->deallocate_all();
    trace_buffer_manager_->deallocate_all();
    if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
        this->record_all_deallocations();
    }
    allocated_buffers_.clear();

    // Apply state for each buffer type
    for (const auto& [buffer_type, type_state] : state.get_states_per_buffer_type()) {
        BankManager* manager = nullptr;
        switch (buffer_type) {
            case BufferType::DRAM: manager = dram_manager_.get(); break;
            case BufferType::L1: manager = l1_manager_.get(); break;
            case BufferType::L1_SMALL: manager = l1_small_manager_.get(); break;
            case BufferType::TRACE: manager = trace_buffer_manager_.get(); break;
            case BufferType::SYSTEM_MEMORY: TT_THROW("Unsupported buffer type: {}", enchantum::to_string(buffer_type));
        }

        if (manager) {
            manager->override_state(type_state, BankManager::AllocatorDependencies::AllocatorID{0});
        }
    }
}

const std::unique_ptr<Allocator>& AllocatorImpl::view() const { return view_; };

namespace detail {

DeviceAddr calculate_bank_size_spread(
    DeviceAddr size_bytes, DeviceAddr page_size_bytes, uint32_t num_banks, uint32_t alignment_bytes) {
    TT_ASSERT(
        page_size_bytes == 0 ? size_bytes == 0 : size_bytes % page_size_bytes == 0,
        "Page size {} should be divisible by buffer size {}",
        page_size_bytes,
        size_bytes);
    DeviceAddr num_pages = page_size_bytes == 0 ? 0 : size_bytes / page_size_bytes;
    DeviceAddr num_equally_distributed_pages = num_pages == 0 ? 0 : 1 + ((num_pages - 1) / num_banks);
    return num_equally_distributed_pages * round_up(page_size_bytes, static_cast<DeviceAddr>(alignment_bytes));
}

}  // namespace detail

// External facing Allocator
Allocator::Allocator(AllocatorImpl* _impl) : impl_(_impl) {}

void Allocator::deallocate_buffers() { impl_->deallocate_buffers(); }

std::unordered_set<Buffer*> Allocator::get_allocated_buffers() const { return impl_->get_allocated_buffers(); }

uint32_t Allocator::get_num_banks(const BufferType& buffer_type) const { return impl_->get_num_banks(buffer_type); }

DeviceAddr Allocator::get_bank_size(const BufferType& buffer_type) const { return impl_->get_bank_size(buffer_type); }

CoreCoord Allocator::get_logical_core_from_bank_id(uint32_t bank_id) const {
    return impl_->get_logical_core_from_bank_id(bank_id);
}

int32_t Allocator::get_bank_offset(BufferType buffer_type, uint32_t bank_id) const {
    return impl_->get_bank_offset(buffer_type, bank_id);
}

const std::vector<uint32_t>& Allocator::get_bank_ids_from_logical_core(
    BufferType buffer_type, const CoreCoord& logical_core) const {
    return impl_->get_bank_ids_from_logical_core(buffer_type, logical_core);
}

DeviceAddr Allocator::get_base_allocator_addr(const HalMemType& mem_type) const {
    return impl_->get_base_allocator_addr(mem_type);
}

uint32_t Allocator::get_alignment(BufferType buffer_type) const { return impl_->get_alignment(buffer_type); }

Statistics Allocator::get_statistics(const BufferType& buffer_type) const { return impl_->get_statistics(buffer_type); }

size_t Allocator::get_worker_l1_size() const { return impl_->get_worker_l1_size(); }

}  // namespace tt::tt_metal

namespace tt::tt_metal::experimental {

void synchronize_allocator_state(Allocator* target, const std::vector<Allocator*>& sources) {
    AllocatorState merged_state;
    for (auto* source : sources) {
        merged_state.merge(source->impl().extract_state());
    }
    target->impl().override_state(merged_state);
}

}  // namespace tt::tt_metal::experimental
