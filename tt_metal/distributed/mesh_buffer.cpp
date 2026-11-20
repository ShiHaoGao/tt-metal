
// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <host_api.hpp>
#include "impl/buffers/buffer_impl.hpp"
#include <mesh_buffer.hpp>
#include <mesh_coord.hpp>
#include <tt_stl/overloaded.hpp>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/allocator_mode.hpp>
#include "device.hpp"
#include "impl/allocator/allocator.hpp"
#include "mesh_device_impl.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/debug/inspector/inspector.hpp"
#include <tt-metalium/distributed_context.hpp>

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>

namespace per_core_allocation = tt::tt_metal::experimental::per_core_allocation;

namespace tt::tt_metal::distributed {
namespace {

// HYBRID lockstep placement on a submesh co-owned by several ranks.
//
// A lockstep address is chosen by subtracting the per-bank (per-core) reservations from the free
// list, but MeshDeviceView::get_devices() returns only local devices. On a co-owned submesh each
// co-owner therefore subtracts a different set and places one replicated buffer at a different
// address over the same physical L1, silently.
//
// The reservations are all-gathered over the co-owning ranks so every rank subtracts the same set
// and picks the same address. Co-owners also then fail together rather than one OOMing alone.

// Holds the mesh allocator's HYBRID allocation span open for one MeshBuffer, and fails loudly if
// another is already open (see AllocatorImpl::try_begin_hybrid_allocation).
class HybridAllocationScope {
public:
    HybridAllocationScope(AllocatorImpl* allocator, const std::vector<AllocatorImpl*>& device_allocators) :
        allocator_(allocator) {
        TT_FATAL(
            allocator_->try_begin_hybrid_allocation(device_allocators),
            "A per-core (HYBRID) allocation is already in progress on this mesh. Per-core allocation passes "
            "state into the allocator around each allocation, so allocations on one mesh must be serialized -- "
            "issue them from a single thread.");
    }
    ~HybridAllocationScope() { allocator_->end_hybrid_allocation(); }

    HybridAllocationScope(const HybridAllocationScope&) = delete;
    HybridAllocationScope& operator=(const HybridAllocationScope&) = delete;
    HybridAllocationScope(HybridAllocationScope&&) = delete;
    HybridAllocationScope& operator=(HybridAllocationScope&&) = delete;

private:
    AllocatorImpl* allocator_;
};

// This rank's per-bank (per-core) reservations across the devices it drives, flattened to
// [start, end, start, end, ...].
std::vector<DeviceAddr> local_per_core_ranges(
    const std::vector<AllocatorImpl*>& device_allocators) {
    std::vector<DeviceAddr> flat;
    for (auto* dev_alloc : device_allocators) {
        for (const auto bank : dev_alloc->l1_bank_ids()) {
            for (const auto& [start, end] : dev_alloc->get_l1_allocated_ranges(bank)) {
                flat.push_back(start);
                flat.push_back(end);
            }
        }
    }
    return flat;
}

// All-gather `local` over `ctx` and return every OTHER rank's entries as ranges.
//
// all_gather requires equal-sized contributions but rank counts differ, so gather the counts and
// pad to the maximum. Every member issues the same two collectives regardless of its own count.
std::vector<std::pair<DeviceAddr, DeviceAddr>> allgather_remote_ranges(
    const std::vector<DeviceAddr>& local, const std::vector<int>& ranks, const multihost::DistributedContext& ctx) {
    const auto world = static_cast<size_t>(*ctx.size());
    const auto my_index = static_cast<size_t>(*ctx.rank());

    uint64_t my_count = local.size();
    std::vector<uint64_t> counts(world, 0);
    ctx.all_gather(
        ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(&my_count), sizeof(my_count)),
        ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(counts.data()), counts.size() * sizeof(uint64_t)));

    const uint64_t max_count = *std::max_element(counts.begin(), counts.end());
    if (max_count == 0) {
        return {};
    }

    std::vector<DeviceAddr> padded(max_count, 0);
    std::copy(local.begin(), local.end(), padded.begin());
    std::vector<DeviceAddr> gathered(world * max_count, 0);
    ctx.all_gather(
        ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(padded.data()), padded.size() * sizeof(DeviceAddr)),
        ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(gathered.data()), gathered.size() * sizeof(DeviceAddr)));

    std::vector<std::pair<DeviceAddr, DeviceAddr>> remote;
    for (size_t r = 0; r < world; r++) {
        if (r == my_index) {
            continue;  // the caller already has its own, gathered from live allocators
        }
        for (uint64_t i = 0; i + 1 < counts[r]; i += 2) {
            const DeviceAddr start = gathered[r * max_count + i];
            const DeviceAddr end = gathered[r * max_count + i + 1];
            if (end > start) {
                remote.emplace_back(start, end);
            }
        }
    }
    log_debug(
        tt::LogMetal,
        "[hybrid-coowner] rank {} contributed {} range(s), received {} from the other {} co-owner(s) of this mesh",
        *multihost::DistributedContext::get_current_world()->rank(),
        local.size() / 2,
        remote.size(),
        ranks.size() - 1);
    return remote;
}

void validate_mesh_buffer_config(const MeshBufferConfig& config, const MeshDevice& mesh_device) {
    if (std::holds_alternative<ReplicatedBufferConfig>(config)) {
        // Nothing to validate.
        return;
    }

    const auto& sharded_config = std::get<ShardedBufferConfig>(config);
    const auto [global_buffer_height, global_buffer_width] = sharded_config.global_buffer_shape;
    const auto [shard_height, shard_width] = sharded_config.physical_shard_shape();

    TT_FATAL(
        (global_buffer_height % shard_height == 0) and (global_buffer_width % shard_width == 0),
        "Global buffer shape must be aligned with the shard shape: requested buffer shape: ({}, {}), shard "
        "shape: ({}, {})",
        global_buffer_height,
        global_buffer_width,
        shard_height,
        shard_width);

    const auto num_shard_rows = global_buffer_height / shard_height;
    const auto num_shard_cols = global_buffer_width / shard_width;
    auto num_shards = num_shard_rows * num_shard_cols;

    // The following check needs to account for shard orientation. The scaling factor for
    // replication depends on which orientation we shard/replicate to when writing to device.
    const auto& [height_replicated, width_replicated] = sharded_config.replicated_dims();
    if (height_replicated and width_replicated) {
        // Pure replication
        num_shards *= mesh_device.num_cols() * mesh_device.num_rows();
    } else if (height_replicated or width_replicated) {
        // Replication along row or column dim.
        num_shards *=
            ((sharded_config.shard_orientation == ShardOrientation::ROW_MAJOR) * (mesh_device.num_rows()) +
             (sharded_config.shard_orientation == ShardOrientation::COL_MAJOR) * (mesh_device.num_cols()));
    }
    TT_FATAL(
        num_shards <= mesh_device.num_devices(),
        "The sharded tensor does not fit on the Mesh. Num shards in buffer {}, Num Devices {}",
        num_shards,
        mesh_device.num_devices());
}

void sort_unique_buffers(std::vector<std::shared_ptr<Buffer>>& buffers) {
    std::sort(buffers.begin(), buffers.end(), [](const auto& lhs, const auto& rhs) {
        return std::less<Buffer*>{}(lhs.get(), rhs.get());
    });
    buffers.erase(std::unique(buffers.begin(), buffers.end()), buffers.end());
}

std::vector<std::unique_lock<std::mutex>> lock_unpinned_buffers(const std::vector<std::shared_ptr<Buffer>>& buffers) {
    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(buffers.size());
    for (const auto& buffer : buffers) {
        locks.emplace_back(buffer->impl().lifetime_->mutex);
        TT_FATAL(
            buffer->impl().lifetime_->l1_pins.load(std::memory_order_acquire) == 0,
            "Cannot release or move a MeshBuffer with live L1 allocation pins");
    }
    return locks;
}

}  // namespace

uint32_t ShardedBufferConfig::compute_datum_size_bytes() const {
    return global_size / (global_buffer_shape.height() * global_buffer_shape.width());
}

std::pair<bool, bool> ShardedBufferConfig::replicated_dims() const {
    return {shard_shape.height() == 0, shard_shape.width() == 0};
}

Shape2D ShardedBufferConfig::physical_shard_shape() const {
    const auto [shard_height, shard_width] = shard_shape;
    const auto [global_height, global_width] = global_buffer_shape;
    return Shape2D(shard_height == 0 ? global_height : shard_height, shard_width == 0 ? global_width : shard_width);
}

std::shared_ptr<MeshBuffer> MeshBuffer::create(
    const MeshBufferConfig& mesh_buffer_config,
    const DeviceLocalBufferConfig& device_local_config,
    MeshDevice* mesh_device,
    std::optional<DeviceAddr> address) {
    validate_mesh_buffer_config(mesh_buffer_config, *mesh_device);
    const bool scoped_common = per_core_allocation::is_per_core_allocation(device_local_config.sharding_args) &&
                               device_local_config.sub_device_id.has_value();
    std::vector<std::pair<MeshCoordinate, SubDeviceL1Scope>> scopes;
    std::vector<SubDeviceL1Scope::Lease> scope_leases;
    if (scoped_common) {
        // Freeze support before remote-only early return or any allocation.
        TT_FATAL(per_core_allocation::get_address_mode(device_local_config.sharding_args) ==
                     per_core_allocation::AddressMode::Common && device_local_config.buffer_type == BufferType::L1 &&
                     !address && mesh_device->num_devices() != 0 &&
                     mesh_device->get_view().get_devices().size() == mesh_device->num_devices() &&
                     device_local_config.sharding_args.shard_spec(),
                 "per-core allocation with sub-device-scoped allocator is unsupported for this configuration; "
                 "only all-local Common L1 owning factories are supported");
        scopes.reserve(mesh_device->num_devices());
        scope_leases.reserve(mesh_device->num_devices());
        for (const auto& coordinate : MeshCoordinateRange(mesh_device->shape())) {
            TT_FATAL(mesh_device->impl().is_local(coordinate), "Scoped Common rejects mixed or remote views");
            auto scope = mesh_device->impl().sub_device_l1_scope(*device_local_config.sub_device_id, coordinate);
            auto lease = scope.acquire();
            TT_FATAL(lease.allocator().get_config().allocator_mode == AllocatorMode::HYBRID &&
                         lease.cores().contains(device_local_config.sharding_args.shard_spec()->tensor_shard_spec.grid),
                     "Scoped Common requires this physical HYBRID owner and exact Tensix membership");
            scopes.emplace_back(coordinate, std::move(scope));
            scope_leases.push_back(std::move(lease));
        }
    }

    const DeviceAddr device_local_size = std::visit(
        ttsl::overloaded{
            [](const ReplicatedBufferConfig& c) { return c.size; },
            [](const ShardedBufferConfig& config) {
                const auto [shard_height, shard_width] = config.physical_shard_shape();
                return config.compute_datum_size_bytes() * shard_height * shard_width;
            }},
        mesh_buffer_config);

    // All physical owners validate before the first bank reservation.
    for (const auto& lease : scope_leases) {
        BufferImpl::validate_scoped_parameters(
            lease, device_local_size, device_local_config.page_size,
            device_local_config.buffer_type, device_local_config.sharding_args);
    }

    if (mesh_device->get_view().get_devices().empty()) {
        auto mesh_buffer =
            std::shared_ptr<MeshBuffer>(new MeshBuffer(mesh_buffer_config, device_local_config, 0, 0, mesh_device));
        mesh_buffer->initialize_device_buffers();
        mesh_buffer->lifetime_owner_ = mesh_buffer;
        Inspector::mesh_buffer_allocated(mesh_buffer.get());
        return mesh_buffer;
    }

    std::shared_ptr<MeshBuffer> mesh_buffer;

    // Per-core allocation path: each device allocates independently
    if (per_core_allocation::is_per_core_allocation(device_local_config.sharding_args)) {
        TT_FATAL(!address.has_value(), "Per-core allocation does not support explicit address");
        mesh_buffer = std::shared_ptr<MeshBuffer>(
            new MeshBuffer(mesh_buffer_config, device_local_config, /*address=*/0, device_local_size, mesh_device));
        // Each chip selects within its own real scope. No cross-chip numeric
        // address intersection is required; existing children own rollback.
        for (auto& [coord, device_buffer] : mesh_buffer->buffers_) {
            if (!mesh_device->impl().is_local(coord)) { continue; }
            std::shared_ptr<Buffer> buffer;
            if (scoped_common) {
                const auto found = std::find_if(scopes.begin(), scopes.end(),
                                                [&](const auto& entry) { return entry.first == coord; });
                TT_FATAL(found != scopes.end(), "Missing frozen physical scope");
                buffer = BufferImpl::create_scoped(
                    found->second, device_local_size, device_local_config.page_size,
                    device_local_config.buffer_type, device_local_config.sharding_args, device_local_config.bottom_up);
            } else {
                buffer = BufferImpl::create(
                    mesh_device->impl().get_device(coord), device_local_size, device_local_config.page_size,
                    device_local_config.buffer_type, device_local_config.sharding_args,
                    device_local_config.bottom_up, std::nullopt);
            }
            device_buffer = MaybeRemote<std::shared_ptr<Buffer>>::local(std::move(buffer));
        }
    } else if (!address.has_value()) {
        // In HYBRID mode, set device-level allocators on the mesh allocator so it
        // can query their per-bank ranges and avoid regions occupied on any device.
        auto* mesh_allocator = device_local_config.sub_device_id
                                   ? mesh_device->allocator_impl(*device_local_config.sub_device_id).get()
                                   : mesh_device->allocator_impl().get();
        bool is_hybrid = mesh_allocator->get_config().allocator_mode == AllocatorMode::HYBRID;
        // Open for the whole span the allocator's hybrid state is live: set, gather, place.
        std::optional<HybridAllocationScope> hybrid_scope;
        if (is_hybrid) {
            std::vector<AllocatorImpl*> device_allocators;
            device_allocators.reserve(mesh_device->get_view().num_devices());
            for (auto* device : mesh_device->get_view().get_devices()) {
                device_allocators.push_back(device->allocator_impl().get());
            }
            hybrid_scope.emplace(mesh_allocator, device_allocators);

            // The loop above sees only local devices, so trade per-bank reservations with the
            // co-owners and let each subtract the same occupied set. No collective on a mesh this
            // rank drives alone. Done here rather than in AllocatorImpl because allocate_buffer()
            // holds the allocator mutex, under which a collective must not run.
            if (device_local_config.buffer_type == BufferType::L1) {
                const auto& coowners = mesh_device->impl().coowner_ranks();
                if (!coowners.empty()) {
                    const auto& ctx = mesh_device->impl().coowner_context();
                    mesh_allocator->set_hybrid_remote_occupied_ranges(
                        allgather_remote_ranges(local_per_core_ranges(device_allocators), coowners, *ctx));
                }
            }
        }

        // Rely on the MeshDevice allocator to provide the address for the entire mesh buffer.
        // The address provided to the backing buffer is used as the address for the MeshBuffer object.
        std::shared_ptr<Buffer> backing_buffer = BufferImpl::create(
            mesh_device,
            device_local_size,
            device_local_config.page_size,
            device_local_config.buffer_type,
            device_local_config.sharding_args,
            device_local_config.bottom_up,
            device_local_config.sub_device_id);

        hybrid_scope.reset();  // ends the span exactly where the placement does

        mesh_buffer = std::shared_ptr<MeshBuffer>(new MeshBuffer(
            mesh_buffer_config, device_local_config, device_local_size, mesh_device, std::move(backing_buffer)));
        mesh_buffer->initialize_device_buffers();
    } else {
        mesh_buffer = std::shared_ptr<MeshBuffer>(
            new MeshBuffer(mesh_buffer_config, device_local_config, address.value(), device_local_size, mesh_device));
        mesh_buffer->initialize_device_buffers();
    }

    mesh_buffer->lifetime_owner_ = mesh_buffer;
    Inspector::mesh_buffer_allocated(mesh_buffer.get());
    return mesh_buffer;
}

void MeshBuffer::initialize_device_buffers() {
    auto init_device_buffer_at_address = [this](const MeshCoordinate& coord) {
        std::shared_ptr<Buffer> buffer = BufferImpl::create(
            device()->impl().get_device(coord),
            address_,
            device_local_size_,
            device_local_config_.page_size,
            device_local_config_.buffer_type,
            device_local_config_.sharding_args,
            device_local_config_.bottom_up,
            /*sub_device_id=*/std::nullopt);  // TODO: sub_device_id is unsupported
        // For per-core allocation, propagate per-core addresses from the backing buffer.
        if (per_core_allocation::is_per_core_allocation(*buffer)) {
            TT_FATAL(
                std::holds_alternative<OwnedBufferState>(state_),
                "Per-core allocation is not supported for externally-owned MeshBuffers");
            auto& owned = std::get<OwnedBufferState>(state_);
            per_core_allocation::copy_per_core_addresses(*buffer, *owned.backing_buffer);
        }
        return buffer;
    };

    for (auto& [coord, device_buffer] : buffers_) {
        if (auto mesh_device = mesh_device_.lock(); mesh_device != nullptr) {
            if (mesh_device->impl().is_local(coord)) {
                device_buffer = MaybeRemote<std::shared_ptr<Buffer>>::local(init_device_buffer_at_address(coord));
            }
        }
    }

    // The backing registration owns identity-bearing physical reservations.
    // Unwinding a failed Nth issuance also destroys the first N-1 handles.
    if (auto mesh_device = mesh_device_.lock();
        mesh_device && std::holds_alternative<OwnedBufferState>(state_) &&
        device_local_config_.buffer_type == BufferType::L1 && device_local_size_ != 0 &&
        mesh_device->impl().metal_env().get_rtoptions().get_allocator_mode_hybrid()) {
        const auto backing = std::get<OwnedBufferState>(state_).backing_buffer;
        for (const auto& [coord, device_buffer] : buffers_) {
            if (device_buffer.is_local()) {
                const auto& child = device_buffer.value();
                child->impl().allocator_->mirror_l1(backing, child);
            }
        }
    }
}

bool MeshBuffer::is_allocated() const {
    if (std::holds_alternative<DeallocatedState>(state_) || mesh_device_.expired()) {
        return false;
    }
    if (const auto* owned = std::get_if<OwnedBufferState>(&state_)) {
        const auto& lifetime = owned->backing_buffer->impl().lifetime_;
        if (!owned->backing_buffer->is_allocated() || !lifetime->registration || !lifetime->registration->live()) {
            return false;
        }
    }
    for (const auto& [coord, child] : buffers_) {
        if (child.is_local()) {
            const auto& lifetime = child.value()->impl().lifetime_;
            if (!child.value()->is_allocated() || !lifetime->registration || !lifetime->registration->live()) {
                return false;
            }
        }
    }
    return true;
}

MeshBuffer::~MeshBuffer() {
    // A mesh pin retains this object. A direct child pin retains the original
    // child allocation instead, so implicit teardown may drop mesh ownership
    // without explicitly releasing that still-pinned child.
    deallocate_locked();
}

std::vector<std::shared_ptr<Buffer>> MeshBuffer::retain_buffers_locked() const {
    std::vector<std::shared_ptr<Buffer>> retained;
    retained.reserve(buffers_.values().size() + 1);
    for (const auto& buffer : buffers_.values()) {
        if (buffer.is_local() && buffer.value()) {
            retained.push_back(buffer.value());
        }
    }
    if (const auto* owned = std::get_if<OwnedBufferState>(&state_); owned && owned->backing_buffer) {
        retained.push_back(owned->backing_buffer);
    }
    sort_unique_buffers(retained);
    return retained;
}

struct MeshBuffer::MoveGuard {
    explicit MoveGuard(MeshBuffer& source) : source(source), mesh_lock(source.lifetime_mutex_) {
        TT_FATAL(source.l1_pins_ == 0, "Cannot move a MeshBuffer with live L1 pins");
        retained = source.retain_buffers_locked();
        buffer_locks = lock_unpinned_buffers(retained);
    }
    MeshBuffer& source;
    std::unique_lock<std::mutex> mesh_lock;
    std::vector<std::shared_ptr<Buffer>> retained;
    std::vector<std::unique_lock<std::mutex>> buffer_locks;
};

MeshBuffer::MeshBuffer(MeshBuffer&& other) : MeshBuffer(MoveGuard(other)) {}

MeshBuffer::MeshBuffer(MoveGuard guard) :
    config_((Inspector::mesh_buffer_deallocated(&guard.source), guard.source.config_)),
    device_local_config_(std::move(guard.source.device_local_config_)),
    mesh_device_(std::move(guard.source.mesh_device_)),
    address_(guard.source.address_),
    device_local_size_(guard.source.device_local_size_),
    buffers_(std::move(guard.source.buffers_)),
    state_(std::move(guard.source.state_)) {
    guard.source.state_ = DeallocatedState{};
    guard.source.address_ = 0;
    guard.source.device_local_size_ = 0;
    Inspector::mesh_buffer_allocated(this);
}

MeshBuffer& MeshBuffer::operator=(MeshBuffer&& other) {
    if (this != &other) {
        // Retain originals until every mesh/Buffer lock has been released;
        // their final normal deallocation takes the Buffer/allocator locks.
        std::vector<std::shared_ptr<Buffer>> retained;
        std::scoped_lock mesh_locks(lifetime_mutex_, other.lifetime_mutex_);
        TT_FATAL(l1_pins_ == 0 && other.l1_pins_ == 0, "Cannot move a MeshBuffer with live L1 pins");
        retained = retain_buffers_locked();
        auto other_retained = other.retain_buffers_locked();
        retained.insert(retained.end(), other_retained.begin(), other_retained.end());
        sort_unique_buffers(retained);
        auto buffer_locks = lock_unpinned_buffers(retained);
        deallocate_locked();
        Inspector::mesh_buffer_deallocated(&other);
        config_ = other.config_;
        device_local_config_ = std::move(other.device_local_config_);
        mesh_device_ = std::move(other.mesh_device_);
        address_ = other.address_;
        device_local_size_ = other.device_local_size_;
        buffers_ = std::move(other.buffers_);
        state_ = std::move(other.state_);

        other.state_ = DeallocatedState{};
        other.address_ = 0;
        other.device_local_size_ = 0;
        Inspector::mesh_buffer_allocated(this);
    }
    return *this;
}

void MeshBuffer::deallocate() {
    // Check every actual allocation before dropping even the first device's
    // ownership. Direct child pins must have the same atomic protection as
    // pins acquired through the MeshBuffer overload.
    std::vector<std::shared_ptr<Buffer>> retained;
    std::lock_guard mesh_lock(lifetime_mutex_);
    TT_FATAL(l1_pins_ == 0, "Cannot deallocate a MeshBuffer with live L1 pins");
    retained = retain_buffers_locked();
    auto buffer_locks = lock_unpinned_buffers(retained);
    deallocate_locked();
}

void MeshBuffer::deallocate_locked() {
    // Guard against double reporting to Inspector if deallocate() was called explicitly and then again in the
    // destructor.
    if (std::holds_alternative<DeallocatedState>(state_)) {
        return;
    }
    Inspector::mesh_buffer_deallocated(this);

    // Release by the original registrations. No Device lookup and no address-
    // derived unmirror is valid here: owners may already be withdrawn or reused.
    for (auto& [coord, device_buffer] : buffers_) {
        device_buffer = MaybeRemote<std::shared_ptr<Buffer>>::remote();
    }
    state_ = DeallocatedState{};
}

MeshDevice* MeshBuffer::device() const {
    auto device = mesh_device_.lock();
    TT_FATAL(device, "Can't get device from mesh buffer, already deallocated");
    return device.get();
}

Buffer* MeshBuffer::get_device_buffer(const MeshCoordinate& device_coord) const {
    return buffers_.at(device_coord).value().get();
}

Buffer* MeshBuffer::get_reference_buffer() const {
    for (const auto& buffer : buffers_.values()) {
        if (buffer.is_local()) {
            return buffer.value().get();
        }
    }
    TT_THROW("MeshBuffer: Tried to get reference buffer, but no local buffer found");
}

Buffer* MeshBuffer::get_backing_buffer() const {
    if (const auto* owned_state = std::get_if<OwnedBufferState>(&state_)) {
        return owned_state->backing_buffer.get();
    }
    return nullptr;
}

DeviceAddr MeshBuffer::size() const {
    return std::visit(
        ttsl::overloaded{
            [&](const ReplicatedBufferConfig& config) { return config.size; },
            [&](const ShardedBufferConfig& config) { return config.global_size; }},
        config_);
}

MeshBufferLayout MeshBuffer::global_layout() const {
    return std::holds_alternative<ReplicatedBufferConfig>(config_) ? MeshBufferLayout::REPLICATED
                                                                   : MeshBufferLayout::SHARDED;
}

const ShardedBufferConfig& MeshBuffer::global_shard_spec() const {
    TT_FATAL(
        (global_layout() == MeshBufferLayout::SHARDED),
        "Can only query the global shard spec for a sharded MeshBuffer");
    return std::get<ShardedBufferConfig>(config_);
}

uint32_t MeshBuffer::datum_size_bytes() const {
    // Limitation for now.
    TT_FATAL(
        this->global_layout() == MeshBufferLayout::SHARDED,
        "Can only query datum size for buffers sharded across the Mesh");
    return this->global_shard_spec().compute_datum_size_bytes();
}

Shape2D MeshBuffer::physical_shard_shape() const {
    TT_FATAL(
        this->global_layout() == MeshBufferLayout::SHARDED,
        "Can only query physical shard shape for buffers sharded across the Mesh");
    auto sharded_config = std::get<ShardedBufferConfig>(config_);
    return sharded_config.physical_shard_shape();
}

std::pair<bool, bool> MeshBuffer::replicated_dims() const {
    TT_FATAL(
        this->global_layout() == MeshBufferLayout::SHARDED,
        "Can only query replicated dims for buffers sharded across the Mesh");
    return this->global_shard_spec().replicated_dims();
}

AnyBuffer::AnyBuffer(std::shared_ptr<Buffer> buffer) : buffer_(buffer.get()), holder_(std::move(buffer)) {}
AnyBuffer::AnyBuffer(std::shared_ptr<MeshBuffer> buffer) :
    buffer_(buffer->get_reference_buffer()), holder_(std::move(buffer)) {}

AnyBuffer AnyBuffer::create(const tt::tt_metal::ShardedBufferConfig& config, std::optional<uint64_t> address) {
    // TODO #20966: Remove single device support and branches + dynamic_cast
    auto* mesh_device = dynamic_cast<MeshDevice*>(config.device);
    if (!mesh_device) {
        const auto sharding_args = BufferShardingArgs(config.shard_parameters, config.buffer_layout);
        if (address.has_value()) {
            return AnyBuffer{BufferImpl::create(
                config.device, *address, config.size, config.page_size, config.buffer_type, sharding_args)};
        }
        return AnyBuffer{
            BufferImpl::create(config.device, config.size, config.page_size, config.buffer_type, sharding_args)};
    }
    MeshBufferConfig mesh_config = ReplicatedBufferConfig{
        .size = config.size,
    };
    DeviceLocalBufferConfig local_config{
        .page_size = config.page_size,
        .buffer_type = config.buffer_type,
        .sharding_args = BufferShardingArgs(config.shard_parameters, config.buffer_layout),
    };
    return MeshBuffer::create(mesh_config, local_config, mesh_device, address);
}

AnyBuffer AnyBuffer::create(const tt::tt_metal::BufferConfig& config, std::optional<uint64_t> address) {
    // TODO #20966: Remove single device support and branches + dynamic_cast
    auto* mesh_device = dynamic_cast<MeshDevice*>(config.device);
    if (!mesh_device) {
        if (address.has_value()) {
            return AnyBuffer{
                BufferImpl::create(config.device, *address, config.size, config.page_size, config.buffer_type)};
        }
        return AnyBuffer{BufferImpl::create(config.device, config.size, config.page_size, config.buffer_type)};
    }
    MeshBufferConfig mesh_config = ReplicatedBufferConfig{
        .size = config.size,
    };
    DeviceLocalBufferConfig local_config{
        .page_size = config.page_size,
        .buffer_type = config.buffer_type,
    };
    return MeshBuffer::create(mesh_config, local_config, mesh_device, address);
}

Buffer* AnyBuffer::get_buffer() const { return buffer_; }

bool AnyBuffer::is_mesh_buffer() const { return get_mesh_buffer() != nullptr; }

std::shared_ptr<MeshBuffer> AnyBuffer::get_mesh_buffer() const {
    if (const auto* mesh_buffer_ptr = std::get_if<std::shared_ptr<MeshBuffer>>(&holder_)) {
        auto mesh_buffer = *mesh_buffer_ptr;
        if (mesh_buffer->is_allocated()) {
            return mesh_buffer;
        }
    }
    return nullptr;
}

}  // namespace tt::tt_metal::distributed
