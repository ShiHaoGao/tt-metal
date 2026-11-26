// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <tt_stl/span.hpp>
#include <tt_stl/strong_type.hpp>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/mesh_coord.hpp>
#include <tt-metalium/mesh_trace_id.hpp>

#include "impl/allocator/allocator_types.hpp"
#include "impl/allocator/bank_manager.hpp"
#include "impl/allocator/persistent_l1_arena.hpp"
#include "impl/sub_device/sub_device_l1_scope.hpp"

namespace tt::tt_metal {

using L1BankId = ttsl::StrongType<uint32_t, struct L1BankIdTag>;
using L1Ranges = std::vector<std::pair<DeviceAddr, DeviceAddr>>;

namespace distributed {
class MeshDeviceImpl;
class MeshBuffer;
}  // namespace distributed

// THREAD SAFETY: Allocator is thread safe.
class AllocatorImpl {
    struct L1PinOwner;

public:
    // Stable registration outlives its allocator without retaining the Device.
    class AllocationRegistration final {
        struct State;

    public:
        class Release final {
        public:
            Release(Release&&) noexcept;
            Release& operator=(Release&&) noexcept;
            ~Release() noexcept;
            Release(const Release&) = delete;
            Release& operator=(const Release&) = delete;
            AllocatorImpl* allocator() const noexcept { return allocator_; }
            bool device_access() const noexcept { return device_access_; }
            bool owns_allocation() const noexcept;

        private:
            friend class AllocationRegistration;
            friend class AllocatorImpl;
            explicit Release(std::shared_ptr<L1PinOwner> owner, std::shared_ptr<State> registration = {}) noexcept;
            void release_device_tickets() noexcept;
            void reset() noexcept;
            std::shared_ptr<L1PinOwner> owner_;
            std::shared_ptr<State> registration_;
            size_t device_ticket_count_ = 0;
            AllocatorImpl* allocator_ = nullptr;
            bool device_access_ = false;
        };
        Release acquire_release() const noexcept;
        bool live() const noexcept;
        void retire() noexcept;

    private:
        friend class AllocatorImpl;
        friend struct L1PinOwner;
        explicit AllocationRegistration(std::shared_ptr<State> state);
        std::shared_ptr<State> state_;
    };

    class MirrorReservation final {
        struct State;

    public:
        MirrorReservation(MirrorReservation&&) noexcept;
        MirrorReservation& operator=(MirrorReservation&&) noexcept;
        ~MirrorReservation() noexcept;
        MirrorReservation(const MirrorReservation&) = delete;
        MirrorReservation& operator=(const MirrorReservation&) = delete;

    private:
        friend class AllocatorImpl;
        friend struct L1PinOwner;
        explicit MirrorReservation(std::shared_ptr<State> state);
        void reset() noexcept;
        std::shared_ptr<State> state_;
    };

    void register_buffer(Buffer& buffer);
    void mirror_l1(const std::shared_ptr<Buffer>& backing, const std::shared_ptr<Buffer>& child);
    void withdraw_allocations() noexcept;

    // Retains one original registered per-core L1 allocation and exact core
    // subrange. This grants no issue, completion, visibility or retirement.
    class L1AllocationPin final {
        struct State;

    public:
        class View;

        // A scoped hold over the original native pin and immutable facts.
        // Acquire and destroy it outside mesh, admission and allocator locks:
        // it can become the last owner whose release destroys the allocation.
        class Inspection final {
        public:
            Inspection(Inspection&&) noexcept;
            Inspection& operator=(Inspection&&) noexcept;
            ~Inspection() noexcept;
            Inspection(const Inspection&) = delete;
            Inspection& operator=(const Inspection&) = delete;
            const Buffer& buffer() const;
            size_t allocation_id() const;
            IDevice* device() const;
            CoreCoord core() const;
            DeviceAddr begin() const;
            DeviceAddr end() const;
            bool live() const noexcept;

        private:
            friend class View;
            explicit Inspection(std::shared_ptr<State> state) noexcept;
            std::shared_ptr<State> state_;
        };

        // Only the allocator-issued pin can create a view. Copies retain no
        // allocation; inspection also rejects allocator withdrawal.
        class View final {
        public:
            std::optional<Inspection> inspect() const noexcept;

        private:
            friend class L1AllocationPin;
            explicit View(std::weak_ptr<State> state) noexcept;
            std::weak_ptr<State> state_;
        };

        L1AllocationPin(L1AllocationPin&&) noexcept;
        L1AllocationPin& operator=(L1AllocationPin&&) noexcept;
        ~L1AllocationPin() noexcept;
        L1AllocationPin(const L1AllocationPin&) = delete;
        L1AllocationPin& operator=(const L1AllocationPin&) = delete;
        const Buffer& buffer() const;
        size_t allocation_id() const;
        IDevice* device() const;
        CoreCoord core() const;
        DeviceAddr begin() const;
        DeviceAddr end() const;
        // False after allocator withdrawal; never a normal-retirement receipt.
        bool live() const noexcept;
        View view() const noexcept;

    private:
        friend class AllocatorImpl;
        explicit L1AllocationPin(std::shared_ptr<State> state);
        std::shared_ptr<State> state_;
    };
    L1AllocationPin pin_l1(std::shared_ptr<Buffer> buffer, CoreCoord core, BufferRegion region);
    L1AllocationPin pin_l1(
        std::shared_ptr<distributed::MeshBuffer> buffer,
        const distributed::MeshCoordinate& device,
        CoreCoord core,
        BufferRegion region);

    // AllocatorConfig is not in the API directory, thus Allocator currently cannot be constructed publicly,
    // this is because we are in the middle of moving Allocator into implementation details.
    // This initiative is established from our analysis that Allocator is only used to query memory profiles
    // (e.g. how much memory is left in L1?)
    // but not for allocator-specific operations (managing allocations).
    //
    // While in the middle of this refactor,
    // runtime (river) splits moving AllocatorConfig out of public API,
    // coming up with a memory profile access interface to replace current Allocator API into two (or more) PRs.
    //
    // See: #29569
    explicit AllocatorImpl(const AllocatorConfig& alloc_config);

    virtual ~AllocatorImpl();

    DeviceAddr allocate_buffer(Buffer* buffer);
    DeviceAddr allocate_scoped_l1(Buffer& buffer, const SubDeviceL1Scope::Lease& lease);

    // Set/clear device allocators for HYBRID mode mesh-level lockstep allocation.
    // When set, allocate_buffer() queries these allocators' per-bank ranges
    // so the lockstep allocator avoids regions occupied on any device.
    void set_hybrid_device_allocators(const std::vector<AllocatorImpl*>& device_allocators);
    void clear_hybrid_device_allocators();

    // Per-bank ranges reserved on devices this rank does not drive, appended to the locally
    // gathered ranges in allocate_buffer(). set_hybrid_device_allocators() reaches only local
    // devices, so on a submesh co-owned by several ranks each co-owner would otherwise subtract a
    // smaller occupied set and place the same replicated buffer at a different address over the
    // same physical L1. MeshBuffer::create collects these by all-gather over the co-owning ranks.
    // Empty on a single-rank mesh.
    void set_hybrid_remote_occupied_ranges(std::vector<std::pair<DeviceAddr, DeviceAddr>> ranges);
    void clear_hybrid_remote_occupied_ranges();

    // Claim/release the HYBRID allocation span. The two setters above pass state into
    // allocate_buffer, so a hybrid allocation is a set -> allocate -> teardown protocol rather
    // than one atomic call, and per-method locking cannot make it safe: a second thread's
    // teardown lands between the first's set and its allocate, the first then places without the
    // per-core reservations, and its buffer overlaps one on the same core. Concurrent hybrid
    // allocations on a mesh are therefore unsupported, and this reports the violation instead of
    // leaving it silent.
    //
    // try_begin returns false when a span is already open; the caller is expected to fail. Fails
    // rather than blocking because on a co-owned mesh the span contains a collective, and a
    // blocking guard would park every other thread behind a rank that never arrives. LOCKSTEP
    // mode sets none of this state and is unaffected.
    [[nodiscard]] bool try_begin_hybrid_allocation(const std::vector<AllocatorImpl*>& device_allocators);
    void end_hybrid_allocation();

    void deallocate_buffer(Buffer* buffer);
    void deallocate_buffers();

    std::unordered_set<Buffer*> get_allocated_buffers() const;
    size_t get_num_allocated_buffers() const;

    std::uint32_t get_num_banks(const BufferType& buffer_type) const;
    DeviceAddr get_bank_size(const BufferType& buffer_type) const;

    std::uint32_t get_dram_channel_from_bank_id(std::uint32_t bank_id) const;
    CoreCoord get_logical_core_from_bank_id(std::uint32_t bank_id) const;

    int32_t get_bank_offset(BufferType buffer_type, std::uint32_t bank_id) const;

    const std::vector<std::uint32_t>& get_bank_ids_from_dram_channel(std::uint32_t dram_channel) const;
    const std::vector<std::uint32_t>& get_bank_ids_from_logical_core(
        BufferType buffer_type, const CoreCoord& logical_core) const;

    // Whether logical_core has a bank of buffer_type. Same lookup as
    // get_bank_ids_from_logical_core(), but reports absence instead of throwing, for callers
    // validating a core before they need its bank ids.
    bool has_bank(BufferType buffer_type, const CoreCoord& logical_core) const;

    // One lookup where has_bank() followed by get_bank_ids_from_logical_core() is two. Null when
    // the core has no bank of this type.
    const std::vector<uint32_t>* find_bank_ids(BufferType buffer_type, const CoreCoord& logical_core) const;

    DeviceAddr get_base_allocator_addr(const HalMemType& mem_type) const;

    const AllocatorConfig& get_config() const;
    // Alignment can be pulled out of the AllocatorConfig but this getter is a helper
    // so client code does not need to condition based on BufferType
    std::uint32_t get_alignment(BufferType buffer_type) const;

    // This a proxy of get_config().worker_l1_size,
    // this helper function is made for reports.cpp in TTNN and act as a transient member function
    // before we figure out a good memory profile accessor.
    size_t get_worker_l1_size() const;

    Statistics get_statistics(const BufferType& buffer_type) const;
    MemoryBlockTable get_memory_block_table(const BufferType& buffer_type) const;
    void dump_memory_blocks(const BufferType& buffer_type, std::ostream& out) const;

    std::optional<DeviceAddr> get_lowest_occupied_l1_address(std::uint32_t bank_id) const;

    void shrink_allocator_size(const BufferType& buffer_type, DeviceAddr shrink_size, bool bottom_up = true);
    void reset_allocator_size(const BufferType& buffer_type);

    // See <tt-metalium/experimental/allocation_context.hpp> for the thread-local context stack API.

    // High water mark tracking for DRAM allocations during trace capture
    // Delegates to BankManager to account for banking properly
    void begin_dram_high_water_mark_tracking();
    DeviceAddr end_dram_high_water_mark_tracking();
    DeviceAddr get_dram_high_water_mark() const;
    DeviceAddr get_dram_allocation_high_water_mark() const;
    DeviceAddr get_dram_deletion_high_water_mark() const;

    // what does clear even mean on an allocator???
    void clear();

    // AllocatorState Methods
    // Extracts the current state of the allocator.
    AllocatorState extract_state() const;

    // Overrides the current state with the given state, deallocating all of existing buffers.
    void override_state(const AllocatorState& state);

    // Physical bank identities remain global keys; HYBRID slots are private.
    ttsl::Span<const L1BankId> l1_bank_ids() const { return l1_bank_ids_; }
    L1Ranges get_l1_allocated_ranges() const;
    L1Ranges get_l1_allocated_ranges(L1BankId bank) const;

    // Device-global L1 arena for allocations that outlive individual programs.
    PersistentL1Arena& persistent_l1() { return persistent_l1_; }
    const PersistentL1Arena& persistent_l1() const { return persistent_l1_; }

    // We likely won't need to perform heap allocation just to expose the user side of Allocator,
    // this is to ease transition so we keep the pointer-to-allocator semantics.
    const std::unique_ptr<Allocator>& view() const;

protected:
    // Initializers for mapping banks to DRAM channels / L1 banks
    void init_one_bank_per_channel();
    void init_one_bank_per_l1();
    void init_compute_and_storage_l1_bank_manager();

    void validate_bank_assignments() const;

private:
    friend class distributed::MeshDeviceImpl;
    friend class SubDeviceL1Scope;
    friend struct AllocatorFaultObservation;
    friend std::unordered_set<size_t> get_all_unsafe_tracked_ids();

    void register_active_trace(SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id);
    void unregister_active_trace(SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id);
    void unregister_active_traces(SubDeviceManagerId manager_id);
    std::unordered_map<size_t, std::string> get_unsafe_tracked_ids(
        SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id);
    void remove_unsafe_tracked_id(size_t buffer_unique_id);
    void verify_safe_allocation() const;
    void record_allocation_if_unsafe(Buffer* buffer);
    void record_deallocation(size_t buffer_unique_id);
    void record_all_deallocations();
    void retire_buffer_if_unreferenced(size_t buffer_unique_id);
    void clear_trace_allocation_state();
    bool in_corruptible_allocation_scope() const;

    // The same allocator lock outlives withdrawal just long enough for opaque
    // pins to release without calling through a destroyed allocator.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> mirror_ranges_locked(
        std::optional<CoreCoord> core = std::nullopt) const;
    L1Ranges l1_ranges_locked(std::optional<L1BankId> bank = std::nullopt) const;
    BankManager::AllocatorDependencies::AllocatorID l1_allocator_id(L1BankId bank) const;
    std::vector<L1BankId> l1_bank_ids_;
    std::unordered_map<uint32_t, BankManager::AllocatorDependencies::AllocatorID> l1_allocator_ids_;
    std::shared_ptr<L1PinOwner> l1_pin_owner_;
    std::mutex& mutex_;

    std::unique_ptr<BankManager> dram_manager_;
    std::unique_ptr<BankManager> l1_manager_;
    std::unique_ptr<BankManager> l1_small_manager_;
    std::unique_ptr<BankManager> trace_buffer_manager_;

    std::unordered_map<std::uint32_t, std::uint32_t> bank_id_to_dram_channel_;
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> dram_channel_to_bank_ids_;
    std::unordered_map<std::uint32_t, CoreCoord> bank_id_to_logical_core_;
    std::unordered_map<BufferType, std::unordered_map<CoreCoord, std::vector<std::uint32_t>>> logical_core_to_bank_ids_;
    std::unordered_set<Buffer*> allocated_buffers_;

    // HYBRID mode: device allocators to query per-bank ranges during lockstep allocation.
    std::vector<AllocatorImpl*> hybrid_device_allocators_;

    // HYBRID mode: per-bank ranges occupied on co-owning ranks' devices (see the setter).
    std::vector<std::pair<DeviceAddr, DeviceAddr>> hybrid_remote_occupied_ranges_;

    // Set while a HYBRID allocation span is open (see try_begin_hybrid_allocation). Not a mutex:
    // a same-thread re-entry must report a bug, not deadlock or hit try_lock's UB.
    std::atomic<bool> hybrid_allocation_in_progress_{false};

    // config_ is stored in a unique_ptr because AllocatorConfig is currently an incomplete type in API directory.
    //
    // TODO(river): revert this to inplace storage if we can shove Allocator into impl.
    std::unique_ptr<AllocatorConfig> config_;

    PersistentL1Arena persistent_l1_;

    // External view of the allocator, this shouldn't need to be a unique_ptr, but currently kept as so to preserve API
    // stability
    // TODO(river): Revisit during API refactor.
    std::unique_ptr<Allocator> view_;

    // Keep tracker-only state after the allocator's original fields so the
    // compiled-in feature does not perturb their cache layout when tracking is disabled.
    bool allocations_unsafe_ = false;
    const bool tracking_enabled_;
    const bool traceback_capture_enabled_;
    const bool skip_program_cache_;
    std::unordered_map<SubDeviceManagerId, std::unordered_set<distributed::MeshTraceId>> active_traces_by_manager_;
    std::unordered_map<SubDeviceManagerId, std::unordered_map<distributed::MeshTraceId, std::unordered_set<size_t>>>
        unsafe_tracked_ids_by_manager_and_trace_;
    std::unordered_map<size_t, std::string> unsafe_allocation_contexts_;
};

// Process-wide and thread-local implementation state used by the trace allocation diagnostics layer.
void push_corruptible_allocation_scope(const std::vector<AllocatorImpl*>& allocators);
void pop_corruptible_allocation_scope();
std::vector<size_t> drain_pending_traceback_ids();
std::unordered_set<size_t> get_all_unsafe_tracked_ids();
void register_traceback_allocator(AllocatorImpl* allocator);
void unregister_traceback_allocator(AllocatorImpl* allocator);

}  // namespace tt::tt_metal
