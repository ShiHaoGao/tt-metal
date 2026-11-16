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

struct AllocatorImpl::L1PinOwner {
    explicit L1PinOwner(AllocatorImpl* allocator) : allocator(allocator) {}
    std::mutex mutex;
    std::condition_variable releases_finished;
    AllocatorImpl* allocator;
    std::unordered_map<Buffer*, size_t> pins;
    size_t active_releases = 0;
    bool withdrawing = false;
};

struct AllocatorImpl::L1AllocationPin::State {
    State(
        std::shared_ptr<L1PinOwner> owner,
        std::shared_ptr<Buffer> buffer,
        CoreCoord core,
        DeviceAddr begin,
        DeviceAddr end) :
        owner(std::move(owner)),
        buffer(std::move(buffer)),
        allocation_id(this->buffer->unique_id()),
        device(this->buffer->device()),
        core(core),
        begin(begin),
        end(end) {}
    ~State() noexcept {
        if (!counted) {
            return;
        }
        bool release_registered = false;
        {
            std::lock_guard lock(owner->mutex);
            if (owner->allocator) {
                // Removing the last pin must not let withdrawal destroy the
                // allocator before the original strong owners finish releasing
                // their Buffers outside this lock.
                ++owner->active_releases;
                release_registered = true;
                const auto found = owner->pins.find(buffer.get());
                if (found != owner->pins.end() && --found->second == 0) {
                    owner->pins.erase(found);
                }
            }
            buffer->impl().lifetime_->l1_pins.fetch_sub(1, std::memory_order_release);
        }
        if (mesh_buffer) {
            std::lock_guard lock(mesh_buffer->lifetime_mutex_);
            --mesh_buffer->l1_pins_;
        }
        // A final Buffer/MeshBuffer destructor may reenter the actual
        // allocator. Keep it alive without holding any of its locks.
        mesh_buffer.reset();
        buffer.reset();
        if (release_registered) {
            {
                std::lock_guard lock(owner->mutex);
                --owner->active_releases;
            }
            owner->releases_finished.notify_all();
        }
    }
    bool live() const noexcept {
        std::lock_guard lock(owner->mutex);
        return counted && owner->allocator && !owner->withdrawing && buffer->is_allocated() &&
               buffer->unique_id() == allocation_id && owner->pins.contains(buffer.get());
    }
    std::shared_ptr<L1PinOwner> owner;
    std::shared_ptr<Buffer> buffer;
    std::shared_ptr<distributed::MeshBuffer> mesh_buffer;
    const size_t allocation_id;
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
    // The registered pointer is necessary, but a caller-supplied control block
    // is not authority over its lifetime. Retain the original SDK owner.
    buffer = buffer->shared_from_this();
    auto& original = buffer->impl();
    std::lock_guard lifetime_lock(original.lifetime_->mutex);
    std::lock_guard lock(mutex_);
    TT_FATAL(
        l1_pin_owner_->allocator == this && !l1_pin_owner_->withdrawing && allocated_buffers_.contains(buffer.get()) &&
            original.allocator_ == this && original.owns_data_ && original.is_allocated() &&
            dynamic_cast<Device*>(original.device_) && original.device_->is_initialized() &&
            original.device_->allocator_impl().get() == this &&
            original.buffer_type_ == BufferType::L1 && original.per_core_allocation_ && !original.hooked_allocation_,
        "L1 pin requires its actual registered owning per-core allocation");
    const auto found = original.per_core_addresses_.find(core);
    TT_FATAL(
        found != original.per_core_addresses_.end() && has_bank(BufferType::L1, core),
        "L1 pin requires an exact allocated Worker core");
    const DeviceAddr base = found->second;
    const DeviceAddr bytes = buffer->aligned_size_per_bank();
    TT_FATAL(
        region.size && region.offset <= bytes && region.size <= bytes - region.offset &&
            base <= std::numeric_limits<DeviceAddr>::max() - bytes && base >= config_->l1_unreserved_base &&
            base + bytes <= config_->worker_l1_size,
        "L1 pin subrange exceeds its actual per-core reservation");
    const auto previous = l1_pin_owner_->pins.find(buffer.get());
    TT_FATAL(
        previous == l1_pin_owner_->pins.end() || previous->second != std::numeric_limits<size_t>::max(),
        "L1 allocation pin count is exhausted");
    auto state = std::make_shared<L1AllocationPin::State>(
        l1_pin_owner_, buffer, core, base + region.offset, base + region.offset + region.size);
    // Every potentially throwing allocation precedes publication of the pin.
    auto count = l1_pin_owner_->pins.try_emplace(buffer.get(), 0).first;
    ++count->second;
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
    std::lock_guard lifetime_lock(buffer->lifetime_mutex_);
    TT_FATAL(
        buffer->is_allocated() && buffer->device()->impl().is_local(coordinate) &&
            buffer->l1_pins_ != std::numeric_limits<size_t>::max(),
        "L1 pin requires its original allocated local mesh device");
    auto* original = buffer->get_device_buffer(coordinate);
    TT_FATAL(
        original && original->device() == buffer->device()->impl().get_device(coordinate),
        "L1 pin requires the exact MeshBuffer device allocation");
    auto pin = pin_l1(original->shared_from_this(), core, region);
    pin.state_->mesh_buffer = std::move(buffer);
    ++pin.state_->mesh_buffer->l1_pins_;
    return pin;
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
    if (traceback_capture_enabled_) {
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
                banks.push_back(AllocatorID{ids.front() + 1});
                TT_FATAL(addrs.emplace(core, 0).second, "Common-core allocation repeats a core");
                const auto occupied = persistent_l1_.occupied_ranges(core);
                persistent_ranges.insert(persistent_ranges.end(), occupied.begin(), occupied.end());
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

        std::unordered_map<CoreCoord, DeviceAddr> addrs;
        for (const auto& core : cores) {
            auto bank_id = logical_core_to_bank_ids_.at(BufferType::L1).at(core).at(0);
            // PrefetcherPipe / persistent L1 sit outside BankManager. Per-core placement
            // must skip this core's persistent occupancy; lockstep uses the flattened
            // all-cores list below because it picks one address for every bank.
            addrs[core] = l1_manager_->allocate_buffer(
                alloc_size,
                page_size,
                bottom_up,
                config_->compute_grid,
                /*num_shards=*/1,
                AllocatorID{bank_id + 1},
                persistent_l1_.occupied_ranges(core));
        }
        buffer->impl().set_per_core_addresses(std::move(addrs));
        allocated_buffers_.insert(buffer);
        if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
            this->record_allocation_if_unsafe(buffer);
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
                experimental::range_lockstep_allocation::is_range_lockstep_allocation(*buffer);
            // A tensor carries both specs, so the order matters: the distribution spec wins, as it
            // does in Buffer::num_cores(). Its cores_with_data() is the set that actually gets an
            // allocation, which the shard grid overstates when the data does not fill it.
            if (const auto& distribution_spec = buffer->buffer_distribution_spec();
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
            if (!hybrid_device_allocators_.empty()) {
                using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
                auto gather_from = [&](const AllocatorImpl* dev_alloc, uint32_t bank_id) {
                    auto ranges = dev_alloc->get_l1_allocated_ranges(AllocatorID{bank_id + 1});
                    additional_ranges.insert(additional_ranges.end(), ranges.begin(), ranges.end());
                };

                for (auto* dev_alloc : hybrid_device_allocators_) {
                    if (!scope_to_own_cores) {
                        // Each device's own bank count: harvesting varies across a mesh, so the
                        // reference device's count would leave the extra banks of a less-harvested
                        // device unscanned. Pre-existing, kept in step with the narrowed branch.
                        const uint32_t num_l1_banks = dev_alloc->get_num_banks(BufferType::L1);
                        for (uint32_t bank_id = 0; bank_id < num_l1_banks; bank_id++) {
                            gather_from(dev_alloc, bank_id);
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
                        scoped_dependent_allocators->insert(bank_ids->front() + 1);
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
    allocated_buffers_.insert(buffer);
    if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
        this->record_allocation_if_unsafe(buffer);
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
            l1_manager_->deallocate_buffer(addr, AllocatorID{bank_id + 1});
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

std::vector<std::pair<DeviceAddr, DeviceAddr>> AllocatorImpl::get_l1_allocated_ranges(
    BankManager::AllocatorDependencies::AllocatorID allocator_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto state = l1_manager_->extract_state(allocator_id);
    return state.allocated_regions;
}

void AllocatorImpl::mirror_lockstep_allocation(DeviceAddr address, DeviceAddr size) {
    std::lock_guard<std::mutex> lock(mutex_);
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    l1_manager_->mark_allocated(AllocatorID{0}, address, size);
}

void AllocatorImpl::unmirror_lockstep_allocation(DeviceAddr address) {
    std::lock_guard<std::mutex> lock(mutex_);
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    l1_manager_->mark_deallocated(AllocatorID{0}, address);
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
        case BufferType::L1: return l1_manager_->get_statistics();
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
        case BufferType::L1: return l1_manager_->get_memory_block_table();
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
        case BufferType::L1: l1_manager_->dump_blocks(out); break;
        case BufferType::L1_SMALL: l1_small_manager_->dump_blocks(out); break;
        case BufferType::TRACE: trace_buffer_manager_->dump_blocks(out); break;
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
}

std::optional<DeviceAddr> AllocatorImpl::get_lowest_occupied_l1_address(uint32_t bank_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    // l1_manager always sits below l1_small_manager in the address space, so there is no need to check l1_small_manager
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    auto lowest = l1_manager_->lowest_occupied_address(bank_id, AllocatorID{0});
    // In HYBRID mode, also check this bank's per-core allocator (AllocatorID{bank_id + 1}), since it may
    // have occupied a lower address range in this bank.
    if (config_->allocator_mode == AllocatorMode::HYBRID) {
        auto per_core = l1_manager_->lowest_occupied_address(bank_id, AllocatorID{bank_id + 1});
        if (per_core.has_value()) {
            lowest = lowest.has_value() ? std::make_optional(std::min(*lowest, *per_core)) : per_core;
        }
    }
    return lowest;
}

void AllocatorImpl::shrink_allocator_size(const BufferType& buffer_type, DeviceAddr shrink_size, bool bottom_up) {
    std::lock_guard<std::mutex> lock(mutex_);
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

AllocatorImpl::~AllocatorImpl() {
    {
        std::unique_lock lock(mutex_);
        l1_pin_owner_->withdrawing = true;
        l1_pin_owner_->releases_finished.wait(lock, [&] { return l1_pin_owner_->active_releases == 0; });
        // Actual Device/allocator teardown is withdrawal, not normal retirement.
        // Late pin destruction must neither call a dead allocator nor dereference
        // the Device through a retained Buffer destructor.
        l1_pin_owner_->allocator = nullptr;
        for (const auto& [buffer, count] : l1_pin_owner_->pins) {
            buffer->impl().mark_as_deallocated();
        }
        l1_pin_owner_->pins.clear();
    }
    if (traceback_capture_enabled_) {
        unregister_traceback_allocator(this);
    }
    this->clear_trace_allocation_state();

    bank_id_to_dram_channel_.clear();
    dram_channel_to_bank_ids_.clear();
    bank_id_to_logical_core_.clear();
    for (auto& [buffer_type, submap] : logical_core_to_bank_ids_) {
        submap.clear();
    }

    dram_manager_->clear();
    l1_manager_->clear();
    l1_small_manager_->clear();
    trace_buffer_manager_->clear();
    allocated_buffers_.clear();
}

AllocatorState AllocatorImpl::extract_state() const {
    std::lock_guard<std::mutex> lock(mutex_);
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
