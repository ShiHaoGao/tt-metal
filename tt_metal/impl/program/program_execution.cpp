// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "program_execution.hpp"

#include <algorithm>
#include <array>
#include <exception>
#include <stdexcept>
#include <tuple>
#include <utility>
#include "program_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/device/device_impl.hpp"
#include "impl/device/device_manager.hpp"
#include "impl/experimental/native_kernel/native_image.hpp"
#include "impl/experimental/native_kernel/native_kernel.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "impl/internal/service/service_core_manager_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "distributed/mesh_workload_impl.hpp"
#include "llrt/tt_cluster.hpp"
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/buffer.hpp>
#include <tt_stl/assert.hpp>

namespace tt::tt_metal::detail {
namespace {
std::atomic<uint64_t> next_invocation_identity{1};

uint32_t firmware_traffic_contract(const experimental::native_detail::LoadedFirmware& boot) {
    const auto capability = boot.bundle().niu_handoff();
    TT_FATAL(capability, "Managed execution requires the loaded firmware's NIU handoff contract");
    return capability->traffic_contract;
}

void validate_managed_reload(const ProgramImpl& program) {
    for (const auto& cores : program.logical_cores())
        for (const auto& core : cores)
            TT_FATAL(program.get_reload_table_addr(CoreRangeSet(CoreRange(core, core))) == 0,
                     "Managed reload requires an owned actual GO/stage journal");
}

void validate_ordinary_source(ProgramImpl& program) {
    const auto core_types = program.logical_cores().size();
    for (size_t index = 0; index != core_types; ++index)
        for (const auto& [handle, kernel] : program.get_kernels(index))
            if (kernel->is_native())
                for (const auto& image : kernel->native_images().images)
                    TT_FATAL(!image.srca_contract(), "Native worker-state entry requires its managed physical Worker handoff");
}

// Read the cooperating algorithms that will actually be issued to this
// logical worker. Unlabelled/mixed/duplicate roles cannot join a declaration.
uint8_t worker_state_requirements(ProgramImpl& program, size_t core_type, CoreCoord core) {
    std::vector<experimental::KernelElfImage> roles;
    bool foreign_kernel = false;
    for (const auto& [handle, kernel] : program.get_kernels(core_type)) {
        if (!kernel->is_on_logical_core(core)) continue;
        if (!kernel->is_native()) {
            foreign_kernel = true;
            continue;
        }
        const auto& images = kernel->native_images().images;
        roles.insert(roles.end(), images.begin(), images.end());
    }
    const auto required = experimental::KernelElfImage::worker_state_requirements(roles);
    TT_FATAL(!required || !foreign_kernel, "Native worker-state group shares its physical worker with an unqualified kernel");
    return required;
}
}  // namespace

struct NativePayloadProgramSnapshot {
    std::shared_ptr<ProgramImpl> program;
    std::vector<std::vector<std::pair<KernelHandle, std::shared_ptr<Kernel>>>> kernels;
    std::vector<std::vector<CoreCoord>> logical;
};

// The public request is accepted at the boundary only.  Once a projection is
// created, it must not retain a Program wrapper: workloads can move/replace
// that wrapper while the canonical ProgramImpl remains the identity owner.
struct NativePayloadRow {
    std::shared_ptr<ProgramImpl> program;
    std::shared_ptr<Kernel> kernel;
    experimental::TensixKernelRole role;
    size_t window;
    distributed::MeshCoordinate coordinate;
    CoreCoord issuer;
    std::array<uint32_t, 3> arguments;
    AllocatorImpl::L1AllocationPin::View allocation;
};

struct NativePayloadPlacementSnapshot {
    distributed::MeshCoordinateRange range;
    std::shared_ptr<ProgramImpl> program;
};

struct NativePayloadWorkloadSnapshot {
    distributed::MeshWorkloadImpl* workload = nullptr;
    std::vector<NativePayloadPlacementSnapshot> placements;
};

struct ProgramExecution::NativePayloadProjection::Storage {
    enum class PreparationMode : uint8_t { OuterNeedsInspect, NestedBorrowed };
    distributed::MeshDevice* mesh = nullptr;
    std::vector<NativePayloadRow> rows;
    std::vector<NativePayloadProgramSnapshot> programs;
    std::vector<NativePayloadWorkloadSnapshot> workloads;
    // Non-owning pointer to the active outer preparation's inspection batch.
    // No permanent strong Inspection is retained on the projection itself.
    mutable const NativePayloadInspectionBatch::Storage* active_inspections = nullptr;

    std::unique_ptr<NativePayloadInspectionBatch::Storage> inspect_outer() const;
    PreparationMode begin_preparation_locked(ProgramPreparation& preparation) const;
    void commit_outer_locked(
        ProgramPreparation& preparation, const NativePayloadInspectionBatch::Storage& batch) const;
    void detach_outer_locked(const NativePayloadInspectionBatch::Storage* batch) const noexcept;
    void validate_issue_inspections(
        std::span<const AllocatorImpl::L1AllocationPin::Inspection> inspections) const;
    void validate_active_issue_locked() const;
};

struct ProgramExecution::NativePayloadInspectionBatch::Storage {
    const NativePayloadProjection::Storage* owner = nullptr;
    std::vector<AllocatorImpl::L1AllocationPin::Inspection> inspections;
};

ProgramExecution::NativePayloadInspectionBatch::NativePayloadInspectionBatch(
    NativePayloadInspectionBatch&&) noexcept = default;
ProgramExecution::NativePayloadInspectionBatch& ProgramExecution::NativePayloadInspectionBatch::operator=(
    NativePayloadInspectionBatch&&) noexcept = default;
ProgramExecution::NativePayloadInspectionBatch::~NativePayloadInspectionBatch() = default;
ProgramExecution::NativePayloadInspectionBatch::NativePayloadInspectionBatch(std::unique_ptr<Storage> storage) :
    storage_(std::move(storage)) {}

ProgramExecution::NativePayloadProjection::NativePayloadProjection(NativePayloadProjection&&) noexcept = default;
ProgramExecution::NativePayloadProjection& ProgramExecution::NativePayloadProjection::operator=(
    NativePayloadProjection&&) noexcept = default;
ProgramExecution::NativePayloadProjection::~NativePayloadProjection() = default;
ProgramExecution::NativePayloadProjection::NativePayloadProjection(std::unique_ptr<Storage> storage) :
    storage_(std::move(storage)) {}

struct ProgramExecution::PayloadBindings::Storage {
    distributed::MeshDevice* mesh = nullptr;
    std::vector<distributed::MeshWorkloadImpl*> workloads;
    std::vector<std::shared_ptr<ProgramImpl>> programs;
    std::vector<PayloadBindingRequest> rows;
};

ProgramExecution::PayloadBindings::PayloadBindings(PayloadBindings&&) noexcept = default;
ProgramExecution::PayloadBindings& ProgramExecution::PayloadBindings::operator=(PayloadBindings&&) noexcept = default;
ProgramExecution::PayloadBindings::~PayloadBindings() = default;
ProgramExecution::PayloadBindings::PayloadBindings(std::unique_ptr<Storage> storage) : storage_(std::move(storage)) {}
ProgramExecution::DispatchFootprint::~DispatchFootprint() = default;

void ProgramExecution::release_payload_bindings() noexcept {
    payload_bindings.reset();
    native_payload.reset();
    replay_payload_bindings.clear();
    replay_native_payloads.clear();
}

namespace {
struct PayloadCoverageKey {
    const ProgramImpl* program;
    const Kernel* kernel;
    uint32_t x;
    uint32_t y;
    CoreCoord issuer;
    uint8_t role;
    size_t window;
    auto tie() const { return std::tie(program, kernel, x, y, issuer, role, window); }
    bool operator<(const PayloadCoverageKey& other) const { return tie() < other.tie(); }
    bool operator==(const PayloadCoverageKey& other) const = default;
};

const experimental::KernelElfImage* find_payload_image(
    const NativeElfKernel& kernel, experimental::TensixKernelRole role) {
    for (const auto& image : kernel.native_images().images)
        if (image.role() == role) return &image;
    return nullptr;
}

void validate_payload_rows(
    distributed::MeshDevice& mesh,
    std::span<distributed::MeshWorkload* const> workloads,
    std::vector<ProgramExecution::PayloadBindingRequest>& rows,
    std::vector<distributed::MeshWorkloadImpl*>& retained_workloads,
    std::vector<std::shared_ptr<ProgramImpl>>& retained_programs) {
    if (workloads.empty() || rows.empty()) throw std::runtime_error("Payload binding requires nonempty inputs");
    std::set<const distributed::MeshWorkloadImpl*> workload_ids;
    std::set<const ProgramImpl*> program_ids;
    std::set<PayloadCoverageKey> seen;
    std::set<PayloadCoverageKey> expected;
    for (auto* workload : workloads) {
        if (!workload) throw std::runtime_error("Payload binding workload is null");
        auto* workload_impl = &workload->impl();
        if (!workload_ids.insert(workload_impl).second) throw std::runtime_error("Duplicate workload owner");
        retained_workloads.push_back(workload_impl);
        for (auto& [range, program] : workload->get_programs()) {
            auto impl = program.impl().shared_from_this();
            if (!program_ids.insert(impl.get()).second) throw std::runtime_error("Duplicate Program owner");
            retained_programs.push_back(impl);
            for (const auto& coord : range) {
                auto* device = mesh.impl().get_device(coord);
                if (!device) continue;
                for (size_t index = 0; index != program.impl().num_kernels(); ++index) {
                    for (const auto& [_, kernel] : program.impl().get_kernels(index)) {
                        auto* native = dynamic_cast<NativeElfKernel*>(kernel.get());
                        if (!native) throw std::runtime_error("Payload binding requires native kernels");
                        for (const auto& image : native->native_images().images) {
                            for (size_t window = 0; window != image.noc_windows().size(); ++window)
                                for (const auto& issuer : native->logical_cores())
                                    expected.insert(PayloadCoverageKey{
                                        &program.impl(), kernel.get(), coord[0], coord[1], issuer,
                                        static_cast<uint8_t>(image.role()), window});
                        }
                    }
                }
            }
        }
    }
    for (auto& row : rows) {
        if (!row.program || !row.kernel || !row.allocation.live()) throw std::runtime_error("Payload binding has invalid owner");
        auto program = row.program->impl().shared_from_this();
        if (!program_ids.contains(program.get())) throw std::runtime_error("Payload binding Program is not in workload");
        if (!row.kernel->is_native() || !row.kernel->is_on_logical_core(row.issuer))
            throw std::runtime_error("Payload binding kernel or issuer is not original");
        auto* native = dynamic_cast<NativeElfKernel*>(row.kernel.get());
        const auto* image = native ? find_payload_image(*native, row.role) : nullptr;
        if (!image || row.window >= image->noc_windows().size()) throw std::runtime_error("Payload image window is absent");
        auto* device = mesh.impl().get_device(row.coordinate);
        if (!device || row.allocation.device() != device || row.allocation.core() != row.issuer)
            throw std::runtime_error("Payload pin is not the original actual Device/core");
        bool placed = false;
        for (auto* workload : workloads)
            for (auto& [range, candidate] : workload->get_programs())
                if (&candidate == row.program && range.contains(row.coordinate)) placed = true;
        if (!placed) throw std::runtime_error("Payload coordinate is outside original Program placement");
        const auto& window = image->noc_windows()[row.window];
        const uint64_t base = row.arguments[2];
        if (window.base_alignment == 0 || base % window.base_alignment || base + window.relative_begin < base ||
            base + window.relative_end < base || base + window.relative_begin < row.allocation.begin() ||
            base + window.relative_end > row.allocation.end())
            throw std::runtime_error("Payload window exceeds exact allocation child or alignment");
        if (window.addressing == TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT) {
            const auto expected = device->virtual_noc0_coordinate(
                0, device->worker_core_from_logical_core(row.allocation.core()));
            if (row.arguments[0] != expected.x || row.arguments[1] != expected.y)
                throw std::runtime_error("Payload tuple endpoint differs from original allocation home");
        }
        PayloadCoverageKey key{program.get(), row.kernel.get(), row.coordinate[0], row.coordinate[1], row.issuer,
                               static_cast<uint8_t>(row.role), row.window};
        if (!seen.insert(key).second) throw std::runtime_error("Duplicate payload window binding");
    }
    if (seen != expected) throw std::runtime_error("Payload bindings do not cover every original image window");
}

struct NativePayloadCoverageKey {
    const ProgramImpl* program;
    const Kernel* kernel;
    uint32_t x;
    uint32_t y;
    CoreCoord issuer;
    uint8_t role;
    size_t window;
    auto tie() const { return std::tie(program, kernel, x, y, issuer, role, window); }
    bool operator<(const NativePayloadCoverageKey& other) const { return tie() < other.tie(); }
    bool operator==(const NativePayloadCoverageKey& other) const = default;
};

NativePayloadProgramSnapshot snapshot_native_program(const std::shared_ptr<ProgramImpl>& program) {
    if (!program) throw std::runtime_error("Native payload program owner is null");
    NativePayloadProgramSnapshot snapshot;
    snapshot.program = program;
    snapshot.logical = program->logical_cores();
    snapshot.kernels.resize(snapshot.logical.size());
    // logical_cores() is indexed by programmable-core type.  num_kernels() is
    // a flat leaf count and must never be used as this index.
    for (size_t index = 0; index != snapshot.kernels.size(); ++index) {
        for (const auto& [handle, kernel] : program->get_kernels(index)) {
            snapshot.kernels[index].emplace_back(handle, kernel);
        }
    }
    return snapshot;
}

const NativePayloadProgramSnapshot* find_native_program_snapshot(
    const ProgramExecution::NativePayloadProjection::Storage& storage, const ProgramImpl* program) {
    for (const auto& snapshot : storage.programs)
        if (snapshot.program.get() == program) return &snapshot;
    return nullptr;
}

void validate_native_program_snapshot(
    const NativePayloadProgramSnapshot& snapshot, ProgramImpl& current) {
    if (&current != snapshot.program.get() || current.logical_cores() != snapshot.logical)
        throw std::runtime_error("Native payload original Program inventory changed");
    if (current.logical_cores().size() != snapshot.kernels.size())
        throw std::runtime_error("Native payload programmable-core inventory changed");
    for (size_t index = 0; index != snapshot.kernels.size(); ++index) {
        const auto& current_kernels = current.get_kernels(index);
        if (current_kernels.size() != snapshot.kernels[index].size())
            throw std::runtime_error("Native payload kernel inventory changed");
        for (const auto& [handle, kernel] : snapshot.kernels[index]) {
            const auto found = current_kernels.find(handle);
            if (found == current_kernels.end() || found->second != kernel)
                throw std::runtime_error("Native payload kernel identity changed");
        }
    }
}

void validate_native_projection(
    distributed::MeshDevice& mesh,
    std::span<distributed::MeshWorkload* const> workloads,
    const ProgramExecution::NativePayloadProjection::Storage& storage,
    std::span<const AllocatorImpl::L1AllocationPin::Inspection> supplied = {}) {
    if (storage.mesh != &mesh) throw std::runtime_error("Native payload projection belongs to another MeshDevice");
    if (workloads.empty())
        throw std::runtime_error("Native payload projection requires a workload");

    std::set<const distributed::MeshWorkloadImpl*> workload_ids;
    std::set<const ProgramImpl*> current_programs;
    for (auto* workload : workloads) {
        if (!workload) throw std::runtime_error("Native payload workload is null");
        auto* owner = &workload->impl();
        if (!workload_ids.insert(owner).second) throw std::runtime_error("Duplicate native payload workload owner");
        const auto snapshot = std::find_if(
            storage.workloads.begin(), storage.workloads.end(),
            [&](const auto& candidate) { return candidate.workload == owner; });
        if (snapshot == storage.workloads.end()) throw std::runtime_error("Native payload workload identity changed");
        auto& current = workload->get_programs();
        if (current.size() != snapshot->placements.size())
            throw std::runtime_error("Native payload workload placement inventory changed");
        for (const auto& placement : snapshot->placements) {
            const auto found = current.find(placement.range);
            if (found == current.end() || &found->second.impl() != placement.program.get())
                throw std::runtime_error("Native payload workload Program placement changed");
            current_programs.insert(placement.program.get());
            const auto program = placement.program;
            const auto program_snapshot = find_native_program_snapshot(storage, program.get());
            if (!program_snapshot) throw std::runtime_error("Native payload Program snapshot is missing");
            validate_native_program_snapshot(*program_snapshot, found->second.impl());
        }
    }
    if (workload_ids.size() != storage.workloads.size())
        throw std::runtime_error("Native payload workload collection changed");

    std::set<NativePayloadCoverageKey> expected;
    for (const auto& workload : storage.workloads) {
        for (const auto& placement : workload.placements) {
            const auto& program = *placement.program;
            const auto* snapshot = find_native_program_snapshot(storage, &program);
            if (!snapshot) throw std::runtime_error("Native payload Program snapshot is missing");
            for (const auto& coordinate : placement.range) {
                auto* device = mesh.impl().get_device(coordinate);
                if (!device) continue;
                for (size_t index = 0; index != snapshot->kernels.size(); ++index) {
                    for (const auto& [_, kernel] : snapshot->kernels[index]) {
                        auto* native = dynamic_cast<NativeElfKernel*>(kernel.get());
                        if (!native) throw std::runtime_error("Native payload requires native kernels");
                        for (const auto& image : native->native_images().images) {
                            for (size_t window = 0; window != image.noc_windows().size(); ++window) {
                                for (const auto& issuer : native->logical_cores()) {
                                    expected.insert(NativePayloadCoverageKey{
                                        &program, kernel.get(), coordinate[0], coordinate[1], issuer,
                                        static_cast<uint8_t>(image.role()), window});
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    std::set<NativePayloadCoverageKey> seen;
    for (size_t row_index = 0; row_index != storage.rows.size(); ++row_index) {
        const auto& row = storage.rows[row_index];
        if (!row.program || !row.kernel) throw std::runtime_error("Native payload row has a null owner");
        const auto program = row.program;
        const auto* snapshot = find_native_program_snapshot(storage, program.get());
        if (!snapshot) throw std::runtime_error("Native payload row Program is not in the original workload");
        validate_native_program_snapshot(*snapshot, *row.program);
        const auto found_kernel = std::find_if(
            snapshot->kernels.begin(), snapshot->kernels.end(), [&](const auto& kernels) {
                return std::any_of(kernels.begin(), kernels.end(), [&](const auto& pair) {
                    return pair.second.get() == row.kernel.get();
                });
            });
        if (found_kernel == snapshot->kernels.end())
            throw std::runtime_error("Native payload row kernel is not in the original Program");
        auto* native = dynamic_cast<NativeElfKernel*>(row.kernel.get());
        const auto* image = native ? find_payload_image(*native, row.role) : nullptr;
        if (!image || row.window >= image->noc_windows().size())
            throw std::runtime_error("Native payload image window is absent");
        auto* device = mesh.impl().get_device(row.coordinate);
        if (!device) throw std::runtime_error("Native payload coordinate has no actual Device");
        bool placed = false;
        for (const auto& workload : storage.workloads)
            for (const auto& placement : workload.placements)
                if (placement.program.get() == program.get() && placement.range.contains(row.coordinate)) placed = true;
        if (!placed) throw std::runtime_error("Native payload coordinate is outside original placement");
        if (!row.kernel->is_on_logical_core(row.issuer))
            throw std::runtime_error("Native payload issuer is not an original kernel core");

        std::optional<AllocatorImpl::L1AllocationPin::Inspection> temporary;
        const AllocatorImpl::L1AllocationPin::Inspection* inspection = nullptr;
        if (!supplied.empty()) {
            if (supplied.size() != storage.rows.size())
                throw std::runtime_error("Native payload inspection batch has incomplete coverage");
            inspection = &supplied[row_index];
        } else {
            temporary = row.allocation.inspect();
            if (!temporary) throw std::runtime_error("Native payload allocator pin is stale");
            inspection = &*temporary;
        }
        if (!inspection->live()) throw std::runtime_error("Native payload allocator pin is stale");
        if (inspection->device() != device) throw std::runtime_error("Native payload pin belongs to another Device");
        const auto& window = image->noc_windows()[row.window];
        const uint64_t base = row.arguments[2];
        if (window.base_alignment == 0 || base % window.base_alignment || base + window.relative_begin < base ||
            base + window.relative_end < base || base + window.relative_begin < inspection->begin() ||
            base + window.relative_end > inspection->end())
            throw std::runtime_error("Native payload window exceeds exact allocation child or alignment");
        if (window.addressing == TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT) {
            const auto expected_endpoint = device->virtual_noc0_coordinate(
                0, device->worker_core_from_logical_core(inspection->core()));
            if (row.arguments[0] != expected_endpoint.x || row.arguments[1] != expected_endpoint.y)
                throw std::runtime_error("Native payload tuple endpoint differs from original allocation home");
        } else if (window.addressing == TT_NATIVE_NOC_WINDOW_ISSUER_LOCAL && inspection->core() != row.issuer) {
            throw std::runtime_error("Native payload IssuerLocal window requires issuer-local allocation home");
        }
        NativePayloadCoverageKey key{
            program.get(), row.kernel.get(), row.coordinate[0], row.coordinate[1], row.issuer,
            static_cast<uint8_t>(row.role), row.window};
        if (!seen.insert(key).second) throw std::runtime_error("Duplicate native payload window binding");
    }
    if (seen != expected) throw std::runtime_error("Native payload projection does not cover every image window");
}
}  // namespace

std::unique_ptr<ProgramExecution::NativePayloadInspectionBatch::Storage>
ProgramExecution::NativePayloadProjection::Storage::inspect_outer() const {
    auto batch = std::make_unique<NativePayloadInspectionBatch::Storage>();
    batch->owner = this;
    batch->inspections.reserve(rows.size());
    for (const auto& row : rows) {
        auto inspection = row.allocation.inspect();
        if (!inspection || !inspection->live()) {
            throw std::runtime_error("Native payload allocator pin is stale");
        }
        batch->inspections.push_back(std::move(*inspection));
    }
    return batch;
}

ProgramExecution::NativePayloadProjection::Storage::PreparationMode
ProgramExecution::NativePayloadProjection::Storage::begin_preparation_locked(
    ProgramPreparation& preparation) const {
    if (preparation.cancelled()) {
        throw std::runtime_error("Managed invocation preparation was cancelled");
    }
    if (preparation.owned()) {
        if (!active_inspections || active_inspections->owner != this ||
            active_inspections->inspections.size() != rows.size()) {
            throw std::runtime_error("Managed nested preparation lost its outer payload inspection batch");
        }
        if (!preparation.acquire()) {
            throw std::runtime_error("Managed nested preparation exceeded depth limit");
        }
        return PreparationMode::NestedBorrowed;
    }
    if (preparation.occupied() || active_inspections != nullptr) {
        throw std::runtime_error("Managed invocation already has another host preparation owner");
    }
    return PreparationMode::OuterNeedsInspect;
}

void ProgramExecution::NativePayloadProjection::Storage::commit_outer_locked(
    ProgramPreparation& preparation,
    const NativePayloadInspectionBatch::Storage& batch) const {
    if (batch.owner != this || batch.inspections.size() != rows.size()) {
        throw std::runtime_error("Native payload inspection batch belongs to another projection");
    }
    for (const auto& inspection : batch.inspections) {
        if (!inspection.live()) {
            throw std::runtime_error("Native payload allocator pin is stale");
        }
    }
    if (preparation.cancelled() || preparation.occupied() || active_inspections != nullptr ||
        !preparation.acquire()) {
        throw std::runtime_error("Managed invocation already has another host preparation owner");
    }
    active_inspections = &batch;
}

void ProgramExecution::NativePayloadProjection::Storage::detach_outer_locked(
    const NativePayloadInspectionBatch::Storage* batch) const noexcept {
    if (active_inspections == batch) {
        active_inspections = nullptr;
    }
}

void ProgramExecution::NativePayloadProjection::Storage::validate_issue_inspections(
    std::span<const AllocatorImpl::L1AllocationPin::Inspection> inspections) const {
    if (inspections.size() != rows.size()) {
        throw std::runtime_error("Managed issue native payload inspection batch has incomplete coverage");
    }
    for (const auto& snapshot : programs) {
        if (!snapshot.program) {
            throw std::runtime_error("Managed issue lost its original Program owner");
        }
        validate_native_program_snapshot(snapshot, *snapshot.program);
    }
    for (size_t index = 0; index != rows.size(); ++index) {
        const auto& row = rows[index];
        const auto& inspection = inspections[index];
        if (!row.program || !row.kernel || !inspection.live()) {
            throw std::runtime_error("Managed issue lost its original native payload allocation");
        }
        if (!row.kernel->is_on_logical_core(row.issuer)) {
            throw std::runtime_error("Managed issue lost its original native payload issuer");
        }
        const auto* native = dynamic_cast<const NativeElfKernel*>(row.kernel.get());
        const auto* image = native ? find_payload_image(*native, row.role) : nullptr;
        if (!image || row.window >= image->noc_windows().size()) {
            throw std::runtime_error("Managed issue lost its original native payload image window");
        }
        const auto& window = image->noc_windows()[row.window];
        const uint64_t base = row.arguments[2];
        if (window.base_alignment == 0 || base % window.base_alignment ||
            base + window.relative_begin < base || base + window.relative_end < base ||
            base + window.relative_begin < inspection.begin() ||
            base + window.relative_end > inspection.end()) {
            throw std::runtime_error("Managed issue native payload window exceeds exact allocation child");
        }
        const auto offset = window.abi_word_offset;
        const auto& args = row.kernel->runtime_args(row.issuer);
        if (offset + 3 > args.size()) {
            throw std::runtime_error("Managed issue runtime args lost the native payload tuple");
        }
        if (!std::equal(row.arguments.begin(), row.arguments.end(), args.begin() + offset)) {
            throw std::runtime_error("Managed issue runtime args differ from the native payload projection tuple");
        }
    }
}

void ProgramExecution::NativePayloadProjection::Storage::validate_active_issue_locked() const {
    if (!active_inspections || active_inspections->owner != this) {
        throw std::runtime_error("Managed issue has no active outer native payload inspection batch");
    }
    validate_issue_inspections(active_inspections->inspections);
}

namespace {
void validate_payload_bindings_for_replay(
    distributed::MeshDevice& mesh, const ProgramExecution::PayloadBindings::Storage& storage) {
    TT_FATAL(storage.mesh == &mesh && !storage.rows.empty(), "Managed trace replay payload bindings lost their MeshDevice owner");
    for (const auto& row : storage.rows) {
        TT_FATAL(row.kernel != nullptr && row.allocation.live(), "Managed trace replay payload L1 pin is stale or closed");
        TT_FATAL(
            row.kernel->is_native() && row.kernel->is_on_logical_core(row.issuer),
            "Managed trace replay payload kernel or issuer changed");
        const auto* native = dynamic_cast<const NativeElfKernel*>(row.kernel.get());
        const auto* image = native ? find_payload_image(*native, row.role) : nullptr;
        TT_FATAL(image && row.window < image->noc_windows().size(), "Managed trace replay payload image window is absent");
        auto* device = mesh.impl().get_device(row.coordinate);
        TT_FATAL(
            device != nullptr && device->is_initialized() && row.allocation.device() == device &&
                row.allocation.core() == row.issuer,
            "Managed trace replay payload pin belongs to another Device or core");
        const auto& window = image->noc_windows()[row.window];
        const uint64_t base = row.arguments[2];
        TT_FATAL(
            window.base_alignment != 0 && base % window.base_alignment == 0 &&
                base + window.relative_begin >= base && base + window.relative_end >= base &&
                base + window.relative_begin >= row.allocation.begin() &&
                base + window.relative_end <= row.allocation.end(),
            "Managed trace replay payload window exceeds exact allocation child or alignment");
        if (window.addressing == TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT) {
            const auto expected = device->virtual_noc0_coordinate(
                0, device->worker_core_from_logical_core(row.allocation.core()));
            TT_FATAL(
                row.arguments[0] == expected.x && row.arguments[1] == expected.y,
                "Managed trace replay payload tuple endpoint differs from original allocation home");
        }
    }
}

void validate_native_payload_for_replay(
    distributed::MeshDevice& mesh,
    const ProgramExecution::NativePayloadProjection::Storage& storage,
    std::span<const AllocatorImpl::L1AllocationPin::Inspection> inspections) {
    TT_FATAL(storage.mesh == &mesh, "Managed trace replay native payload projection belongs to another MeshDevice");
    TT_FATAL(
        inspections.size() == storage.rows.size(),
        "Managed trace replay native payload inspection batch has incomplete coverage");
    for (const auto& snapshot : storage.programs) {
        TT_FATAL(snapshot.program != nullptr, "Managed trace replay lost its original Program owner");
        validate_native_program_snapshot(snapshot, *snapshot.program);
    }
    for (size_t index = 0; index != storage.rows.size(); ++index) {
        const auto& row = storage.rows[index];
        const auto& inspection = inspections[index];
        TT_FATAL(
            row.program && row.kernel && inspection.live(),
            "Managed trace replay lost its original native payload allocation");
        TT_FATAL(
            row.kernel->is_on_logical_core(row.issuer),
            "Managed trace replay lost its original native payload issuer");
        const auto* native = dynamic_cast<const NativeElfKernel*>(row.kernel.get());
        const auto* image = native ? find_payload_image(*native, row.role) : nullptr;
        TT_FATAL(
            image && row.window < image->noc_windows().size(),
            "Managed trace replay lost its original native payload image window");
        auto* device = mesh.impl().get_device(row.coordinate);
        TT_FATAL(
            device != nullptr && device->is_initialized() && inspection.device() == device,
            "Managed trace replay native payload pin belongs to another Device");
        const auto& window = image->noc_windows()[row.window];
        const uint64_t base = row.arguments[2];
        TT_FATAL(
            window.base_alignment != 0 && base % window.base_alignment == 0 &&
                base + window.relative_begin >= base && base + window.relative_end >= base &&
                base + window.relative_begin >= inspection.begin() &&
                base + window.relative_end <= inspection.end(),
            "Managed trace replay native payload window exceeds exact allocation child");
        if (window.addressing == TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT) {
            const auto expected_endpoint = device->virtual_noc0_coordinate(
                0, device->worker_core_from_logical_core(inspection.core()));
            TT_FATAL(
                row.arguments[0] == expected_endpoint.x && row.arguments[1] == expected_endpoint.y,
                "Managed trace replay native payload tuple endpoint differs from original allocation home");
        } else if (window.addressing == TT_NATIVE_NOC_WINDOW_ISSUER_LOCAL) {
            TT_FATAL(
                inspection.core() == row.issuer,
                "Managed trace replay IssuerLocal window requires issuer-local allocation home");
        }
    }
}
}  // namespace

ProgramExecution::PayloadBindings ProgramExecution::prepare_payload_bindings(
    distributed::MeshDevice& mesh,
    std::span<distributed::MeshWorkload* const> workloads,
    std::vector<PayloadBindingRequest> requests) {
    auto storage = std::make_unique<PayloadBindings::Storage>();
    storage->mesh = &mesh;
    validate_payload_rows(mesh, workloads, requests, storage->workloads, storage->programs);
    storage->rows = std::move(requests);
    return PayloadBindings(std::move(storage));
}

ProgramExecution::NativePayloadInspectionBatch ProgramExecution::NativePayloadProjection::inspect() const {
    if (!storage_) throw std::runtime_error("Native payload projection was moved-from");
    return NativePayloadInspectionBatch(storage_->inspect_outer());
}

void ProgramExecution::NativePayloadProjection::validate(
    distributed::MeshDevice& mesh,
    std::span<distributed::MeshWorkload* const> workloads,
    const NativePayloadInspectionBatch& batch) const {
    if (!storage_) throw std::runtime_error("Native payload projection was moved-from");
    if (!batch.storage_) throw std::runtime_error("Native payload inspection batch was moved-from");
    if (batch.storage_->owner != storage_.get())
        throw std::runtime_error("Native payload inspection batch belongs to another projection");
    if (batch.storage_->inspections.size() != storage_->rows.size())
        throw std::runtime_error("Native payload inspection batch has incomplete coverage");
    for (const auto& inspection : batch.storage_->inspections)
        if (!inspection.live()) throw std::runtime_error("Native payload inspection batch contains a stale pin");
    // Revalidate all canonical inventory, placement, tuple and window facts,
    // but deliberately do not call View::inspect(): the supplied batch is the
    // only strong owner and must remain alive until the caller is outside SDK
    // locks.
    validate_native_projection(
        mesh, workloads, *storage_,
        std::span<const AllocatorImpl::L1AllocationPin::Inspection>(
            batch.storage_->inspections.data(), batch.storage_->inspections.size()));
}

void ProgramExecution::NativePayloadProjection::validate_issue(
    const NativePayloadInspectionBatch& batch) const {
    if (!storage_) throw std::runtime_error("Native payload projection was moved-from");
    if (!batch.storage_) throw std::runtime_error("Native payload inspection batch was moved-from");
    if (batch.storage_->owner != storage_.get()) {
        throw std::runtime_error("Native payload inspection batch belongs to another projection");
    }
    storage_->validate_issue_inspections(batch.storage_->inspections);
}

void ProgramExecution::NativePayloadProjection::validate_active_issue() const {
    if (!storage_) throw std::runtime_error("Native payload projection was moved-from");
    storage_->validate_active_issue_locked();
}

ProgramExecution::NativePayloadProjection::Scope::Scope(Scope&& other) noexcept :
    projection_(std::exchange(other.projection_, nullptr)),
    preparation_(std::exchange(other.preparation_, nullptr)),
    lock_ops_(std::exchange(other.lock_ops_, LockOps{})),
    borrowed_(std::exchange(other.borrowed_, false)),
    inspections_(std::exchange(other.inspections_, std::nullopt)) {}

ProgramExecution::NativePayloadProjection::Scope::~Scope() {
    auto released_inspections = std::exchange(inspections_, std::nullopt);
    if (!borrowed_ || !preparation_ || !lock_ops_.acquire || !lock_ops_.release) {
        return;
    }
    struct ScopedLock {
        LockOps ops;
        explicit ScopedLock(LockOps ops) : ops(ops) { ops.acquire(ops.lock); }
        ~ScopedLock() { ops.release(ops.lock); }
    } guard(lock_ops_);
    if (released_inspections && projection_) {
        projection_->detach_outer_locked(released_inspections->storage_.get());
    }
    preparation_->release();
}

ProgramExecution::NativePayloadProjection::Scope ProgramExecution::NativePayloadProjection::prepare_impl(
    ProgramPreparation& preparation, Scope::LockOps lock_ops) {
    if (!storage_) throw std::runtime_error("Native payload projection was moved-from");
    struct ScopedLock {
        Scope::LockOps ops;
        explicit ScopedLock(Scope::LockOps ops) : ops(ops) { ops.acquire(ops.lock); }
        ~ScopedLock() { ops.release(ops.lock); }
    };
    {
        ScopedLock guard(lock_ops);
        if (storage_->begin_preparation_locked(preparation) ==
            Storage::PreparationMode::NestedBorrowed) {
            return Scope(storage_.get(), &preparation, lock_ops, std::nullopt);
        }
    }
    // Acquire scoped native allocation inspections strictly outside lock.
    NativePayloadInspectionBatch outer_batch(storage_->inspect_outer());
    {
        ScopedLock guard(lock_ops);
        storage_->commit_outer_locked(preparation, *outer_batch.storage_);
    }
    return Scope(storage_.get(), &preparation, lock_ops, std::move(outer_batch));
}

ProgramExecution::NativePayloadProjection ProgramExecution::prepare_native_payload_projection(
    distributed::MeshDevice& mesh,
    std::span<distributed::MeshWorkload* const> workloads,
    std::vector<NativePayloadRequest> requests) {
    auto storage = std::make_unique<NativePayloadProjection::Storage>();
    storage->mesh = &mesh;
    storage->rows.reserve(requests.size());
    for (auto& request : requests) {
        if (!request.program || !request.kernel)
            throw std::runtime_error("Native payload row has a null owner");
        storage->rows.push_back(NativePayloadRow{
            request.program->impl().shared_from_this(),
            std::move(request.kernel),
            request.role,
            request.window,
            request.coordinate,
            request.issuer,
            request.arguments,
            request.allocation});
    }
    std::set<const distributed::MeshWorkloadImpl*> workload_ids;
    std::set<const ProgramImpl*> program_ids;
    for (auto* workload : workloads) {
        if (!workload) throw std::runtime_error("Native payload workload is null");
        auto* owner = &workload->impl();
        if (!workload_ids.insert(owner).second)
            throw std::runtime_error("Duplicate native payload workload owner");
        NativePayloadWorkloadSnapshot workload_snapshot;
        workload_snapshot.workload = owner;
        for (auto& [range, program] : workload->get_programs()) {
            auto canonical = program.impl().shared_from_this();
            if (!program_ids.insert(canonical.get()).second)
                throw std::runtime_error("Duplicate native payload Program owner");
            workload_snapshot.placements.push_back({range, canonical});
            storage->programs.push_back(snapshot_native_program(canonical));
        }
        if (workload_snapshot.placements.empty())
            throw std::runtime_error("Native payload workload has no Program placement");
        storage->workloads.push_back(std::move(workload_snapshot));
    }
    validate_native_projection(mesh, workloads, *storage);
    return NativePayloadProjection(std::move(storage));
}

struct ProgramExecution::ManagedInvocation::ItemWitnessRound {
    const NiuItemWitnessObservation observation;
    const NiuHandoffReceiver::ItemAcknowledgement acknowledgement;
};

struct ProgramExecution::ManagedInvocation::ItemWitnessSeries {
    const NiuHandoffReceiver::ItemReception::SeriesTerminal terminal;
};

struct ProgramExecution::ManagedInvocation::ItemWitnessStorage {
    NiuKey niu;
    CoreCoord logical_core;
    std::weak_ptr<Kernel> kernel;
    std::weak_ptr<ProgramImpl> program;
    std::weak_ptr<Buffer> backing;
    IDevice* device;
    size_t member;
    uint64_t device_epoch;
    uint32_t address;
    // Initialized once before the real slot is exposed. Reception mutations
    // require the original admission guard; opaque handles retain const views.
    mutable std::optional<NiuHandoffReceiver::ItemReception> reception;
    mutable std::shared_ptr<const ItemWitnessRound> active_round;
    mutable std::shared_ptr<const ItemWitnessSeries> series_terminal;
    const tt_niu_item_witness_request& request() const { return reception->request(); }
};

uint32_t ProgramExecution::ManagedInvocation::ItemWitnessLease::address() const { return storage_->address; }
const tt_niu_item_witness_request& ProgramExecution::ManagedInvocation::ItemWitnessLease::request() const {
    return storage_->request();
}
const tt_niu_item_witness_request& ProgramExecution::ManagedInvocation::ItemWitnessObservation::request() const {
    return round_->observation.wire().receipt.request;
}
NiuKey ProgramExecution::ManagedInvocation::ItemWitnessObservation::niu() const { return storage_->niu; }
ProgramExecution::ManagedInvocation::ItemCompletionFact
ProgramExecution::ManagedInvocation::ItemWitnessObservation::completion() const {
    return static_cast<ItemCompletionFact>(request().completion);
}
const tt_niu_item_witness_request& ProgramExecution::ManagedInvocation::ItemSeriesObservation::request() const {
    return series_->terminal.observation().wire().receipt.request;
}
NiuKey ProgramExecution::ManagedInvocation::ItemSeriesObservation::niu() const { return storage_->niu; }
uint64_t ProgramExecution::ManagedInvocation::ItemSeriesObservation::final_count() const {
    return series_->terminal.final_count();
}

bool ProgramExecution::validate_item_witness_locked(
    NiuAdmission& admission,
    const NiuAdmission::Guard& guard,
    const ManagedInvocation::ItemWitnessStorage& storage,
    bool issued) const {
    if (!managed || !token || !storage.reception || simulated || resources_retired || preparation.cancelled() ||
        owner.lock().get() != &admission ||
        (issued ? state != State::Reserved && state != State::Issued && state != State::Stopped
                : state != State::Reserved))
        return false;
    std::string error;
    if (state == State::Stopped) {
        if (!admission.validate_stopped_managed_locked(guard, *token, boots, error)) return false;
    } else if (!admission.validate_managed_locked(guard, *token, boots, error)) return false;
    const auto epoch = admission.device_epochs_.find(storage.niu.chip);
    if (!attached_chips.contains(storage.niu.chip) ||
        storage.device_epoch != (epoch == admission.device_epochs_.end() ? 0 : epoch->second)) return false;
    const auto boot = boots.find(storage.niu.chip);
    if (boot == boots.end() || !boot->second || !boot->second->live() ||
        boot->second->boot_cookie() != storage.request().boot_cookie ||
        invocation_identity != storage.request().invocation_id || storage.member >= members.size()) return false;
    const auto selected = std::find_if(managed->selections().begin(), managed->selections().end(),
                                     [&](const auto& row) { return row.niu == storage.niu; });
    if (selected == managed->selections().end() || storage.request().selector >= niu_selector_count ||
        !selected->selectors.test(storage.request().selector)) return false;
    const auto& member = members[storage.member];
    const auto device = member.devices.find(storage.niu.chip);
    const auto cores = member.cores.find(storage.niu.chip);
    auto program = storage.program.lock();
    auto kernel = storage.kernel.lock();
    if (device == member.devices.end() || device->second != storage.device || cores == member.cores.end() ||
        !cores->second.contains(storage.niu.physical_worker) || !program || member.program.lock() != program ||
        !kernel || !kernel->is_on_logical_core(storage.logical_core) ||
        program->managed_niu_invocation_.lock().get() != this) return false;
    size_t matches = 0;
    for (const auto& [identity, frozen] : member.kernels) {
        if (frozen.lock() != kernel) continue;
        const auto& current = program->get_kernels(identity.first);
        const auto found = current.find(identity.second);
        if (found == current.end() || found->second != kernel) return false;
        ++matches;
    }
    const auto leaf = leaves.find({storage.member, storage.niu.chip});
    if (matches != 1 || leaf == leaves.end()) return false;
    if (state == State::Reserved) return leaf->second.state == State::Reserved;
    if (state == State::Stopped) return leaf->second.state == State::Stopped;
    return issued && (leaf->second.state == State::Reserved || leaf->second.state == State::Issued ||
                      leaf->second.state == State::Stopped);
}

ProgramExecution::FailureScope::FailureScope(std::shared_ptr<ProgramExecution> execution) :
    execution(std::move(execution)), exceptions(std::uncaught_exceptions()) {}
ProgramExecution::FailureScope::~FailureScope() {
    if (execution && execution->managed && std::uncaught_exceptions() > exceptions) {
        execution->abandon_managed(true);
    }
}

ProgramExecution::Preparation::Preparation(Preparation&& other) noexcept :
    execution_(std::move(other.execution_)),
    borrowed_(std::exchange(other.borrowed_, false)),
    payload_inspections_(std::exchange(other.payload_inspections_, std::nullopt)) {}

ProgramExecution::Preparation::~Preparation() {
    auto released_inspections = std::exchange(payload_inspections_, std::nullopt);
    if (!execution_ || !borrowed_) {
        return;
    }
    auto admission = execution_->owner.lock();
    if (!admission) {
        return;
    }
    NiuAdmission::Retirement retired;
    bool cancel_ready = false;
    {
        auto guard = admission->lock();
        if (released_inspections && execution_->native_payload) {
            execution_->native_payload->detach_outer_locked(released_inspections->storage_.get());
        }
        execution_->preparation.release();
        cancel_ready = execution_->preparation.ready_to_cancel();
        if (!execution_->preparation.occupied() && execution_->state == State::Withdrawn &&
            execution_->attached_chips.empty() && !execution_->resources_retired) {
            admission->retire_managed_locked(*execution_, retired);
        }
    }
    if (cancel_ready) {
        execution_->abandon_managed();
    }
}

ProgramExecution::Preparation ProgramExecution::reserve_direct(Program& program, IDevice& device) {
    // A rejected caller has no preparation or failure-unwind authority over
    // the real invocation. Validate its complete identity before borrowing.
    auto execution = reserve(program, std::array{&device});
    if (!execution->managed) {
        return Preparation(std::move(execution), false);
    }
    auto admission = execution->owner.lock();
    TT_FATAL(admission, "Managed NIU invocation context has closed");
    const auto cores = program_cores(program, std::array{&device});
    const NativePayloadProjection::Storage* native_payload = nullptr;
    {
        auto guard = admission->lock();
        TT_FATAL(
            execution->origin == Origin::Direct,
            "Managed queue invocation cannot use a direct configuration or launch receiver");
        // Revalidate in the same critical section that grants the borrow:
        // close, rebind or an intervening submission cannot authorize it.
        execution->validate_member_locked(*admission, guard, program, std::array{&device}, cores);
        if (!execution->native_payload) {
            TT_FATAL(execution->preparation.acquire(), "Managed invocation already has another host preparation owner");
            return Preparation(std::move(execution), true);
        }
        if (execution->native_payload->begin_preparation_locked(execution->preparation) ==
            NativePayloadProjection::Storage::PreparationMode::NestedBorrowed) {
            return Preparation(std::move(execution), true);
        }
        native_payload = execution->native_payload.get();
    }
    NativePayloadInspectionBatch outer_batch(native_payload->inspect_outer());
    {
        auto guard = admission->lock();
        TT_FATAL(
            execution->origin == Origin::Direct && execution->native_payload.get() == native_payload,
            "Managed direct preparation changed its payload projection before borrowing");
        execution->validate_member_locked(*admission, guard, program, std::array{&device}, cores);
        native_payload->commit_outer_locked(execution->preparation, *outer_batch.storage_);
    }
    return Preparation(std::move(execution), true, std::move(outer_batch));
}

ProgramExecution::Preparation ProgramExecution::reserve_workload(
    distributed::MeshDevice& mesh, distributed::MeshWorkload& workload) {
    auto execution = validate_workload(mesh, workload);
    if (!execution) {
        return Preparation(nullptr, false);
    }
    auto admission = execution->owner.lock();
    TT_FATAL(admission, "Managed workload preparation context has closed");
    const NativePayloadProjection::Storage* native_payload = nullptr;
    {
        auto guard = admission->lock();
        execution->validate_group_locked(execution->group_key(workload));
        std::string error;
        TT_FATAL(
            admission->validate_managed_locked(guard, *execution->token, execution->boots, error),
            "Managed workload preparation binding changed: {}", error);
        if (!execution->native_payload) {
            TT_FATAL(execution->preparation.acquire(), "Managed invocation already has another host preparation owner");
            return Preparation(std::move(execution), true);
        }
        if (execution->native_payload->begin_preparation_locked(execution->preparation) ==
            NativePayloadProjection::Storage::PreparationMode::NestedBorrowed) {
            return Preparation(std::move(execution), true);
        }
        native_payload = execution->native_payload.get();
    }
    NativePayloadInspectionBatch outer_batch(native_payload->inspect_outer());
    auto revalidated = validate_workload(mesh, workload);
    TT_FATAL(
        revalidated == execution,
        "Managed workload preparation owner changed before attaching payload inspections");
    {
        auto guard = admission->lock();
        execution->validate_group_locked(execution->group_key(workload));
        std::string error;
        TT_FATAL(
            admission->validate_managed_locked(guard, *execution->token, execution->boots, error),
            "Managed workload preparation binding changed: {}", error);
        TT_FATAL(
            execution->native_payload.get() == native_payload,
            "Managed workload preparation changed its payload projection");
        native_payload->commit_outer_locked(execution->preparation, *outer_batch.storage_);
    }
    return Preparation(std::move(execution), true, std::move(outer_batch));
}

ProgramExecution::Cores ProgramExecution::program_cores(Program& program, std::span<IDevice* const> devices) {
    Cores result;
    for (auto* device : devices) {
        TT_FATAL(dynamic_cast<Device*>(device), "NIU execution requires actual local Devices, not a MeshDevice id");
        auto& ctx = MetalContext::instance(extract_context_id(device));
        const auto& soc = ctx.get_cluster().get_soc_desc(device->id());
        const auto logical = program.impl().logical_cores();
        for (size_t index = 0; index != logical.size(); ++index) {
            if (ctx.hal().get_core_type(index) != CoreType::WORKER) {
                continue;
            }
            for (const auto& core : logical[index]) {
                result[device->id()].insert(soc.get_physical_tensix_core_from_logical(core));
            }
        }
    }
    return result;
}

ProgramExecution::ProgramExecution(
    MetalContext& context, Origin origin, Cores cores, std::optional<NiuAdmission::Allocation> allocation) :
    owner(context.niu_admission_owner()),
    simulated(
        context.get_cluster().get_target_device_type() == tt::TargetDevice::Mock ||
        context.get_cluster().get_target_device_type() == tt::TargetDevice::Emule),
    origin(origin),
    footprint(cores),
    pending(std::move(cores)),
    managed(std::move(allocation)) {
    if (managed) {
        token = managed->token_;
        return;
    }
    std::vector<NiuKey> keys;
    for (const auto& [chip, workers] : pending) {
        for (const auto& core : workers) {
            for (NiuNoc noc : {NiuNoc::Noc0, NiuNoc::Noc1}) {
                keys.push_back({chip, core, noc});
            }
        }
    }
    if (keys.empty()) {
        return;
    }
    std::string error;
    token = context.niu_admission().reserve_ordinary(keys, error);
    TT_FATAL(token, "Program NIU admission failed: {}", error);
}

std::shared_ptr<ProgramExecution> ProgramExecution::reserve(Program& program, std::span<IDevice* const> devices) {
    TT_FATAL(!devices.empty(), "Program NIU admission requires actual local devices");
    auto& context = MetalContext::instance(extract_context_id(devices.front()));
    for (auto* device : devices) {
        TT_FATAL(&MetalContext::instance(extract_context_id(device)) == &context, "Program NIU devices cross contexts");
    }
    if (program.impl().managed_niu_bound_) {
        auto execution = program.impl().managed_niu_invocation_.lock();
        TT_FATAL(execution, "Managed NIU invocation owner has expired");
        const auto cores = program_cores(program, devices);
        auto admission = execution->owner.lock();
        TT_FATAL(
            admission && admission == context.niu_admission_owner().lock(), "Managed NIU invocation crosses contexts");
        auto guard = admission->lock();
        execution->validate_member_locked(*admission, guard, program, devices, cores);
        return execution;
    }
    validate_ordinary_source(program.impl());
    auto result = std::shared_ptr<ProgramExecution>(
        new ProgramExecution(context, Origin::Direct, program_cores(program, devices)));
    for (auto* device : devices) {
        TT_FATAL(device->is_initialized(), "Program NIU execution requires an open actual Device");
    }
    return result;
}

ProgramExecution::Cores ProgramExecution::dispatch_cores(
    distributed::MeshDevice& mesh, std::span<const SubDeviceId> sub_devices) {
    auto& context = MetalContext::instance(mesh.impl().get_context_id());
    Cores cores;
    std::set<CoreCoord> logical_workers;
    for (auto subdevice : sub_devices) {
        const auto workers = mesh.worker_cores(HalProgrammableCoreType::TENSIX, subdevice);
        for (const auto& range : workers.ranges()) {
            for (const auto& core : range) {
                logical_workers.insert(core);
            }
        }
    }
    // FD sends GO (and receives worker NoC acknowledgements) for the entire
    // selected subdevice, including local chips without a placed program.
    for (auto* device : mesh.impl().get_devices()) {
        TT_FATAL(device->is_initialized(), "Program NIU dispatch requires open actual Devices");
        const auto& soc = context.get_cluster().get_soc_desc(device->id());
        for (const auto& core : logical_workers) {
            cores[device->id()].insert(soc.get_physical_tensix_core_from_logical(core));
        }
    }
    return cores;
}

std::shared_ptr<ProgramExecution> ProgramExecution::reserve_dispatch(
    distributed::MeshDevice& mesh, std::span<const SubDeviceId> sub_devices) {
    return std::shared_ptr<ProgramExecution>(new ProgramExecution(
        MetalContext::instance(mesh.impl().get_context_id()), Origin::Queue, dispatch_cores(mesh, sub_devices)));
}

ProgramExecution::Member ProgramExecution::freeze_member(Program& program, std::span<IDevice* const> devices) {
    Member member;
    member.program = program.impl().shared_from_this();
    member.cores = program_cores(program, devices);
    for (auto* device : devices) {
        member.devices.emplace(device->id(), device);
    }
    member.logical = program.impl().logical_cores();
    for (size_t index = 0; index != member.logical.size(); ++index) {
        for (const auto& [handle, kernel] : program.impl().get_kernels(index)) {
            member.kernels.emplace(std::make_pair(index, handle), kernel);
        }
        for (const auto& core : member.logical[index]) {
            const auto requirements = worker_state_requirements(program.impl(), index, core);
            if (!requirements) continue;
            for (auto* device : devices) {
                auto& ctx = MetalContext::instance(extract_context_id(device));
                TT_FATAL(ctx.hal().get_core_type(index) == CoreType::WORKER, "Worker-state declaration requires Tensix");
                const auto& soc = ctx.get_cluster().get_soc_desc(device->id());
                member.worker_states[device->id()].emplace(soc.get_physical_tensix_core_from_logical(core), requirements);
            }
        }
    }
    return member;
}

ProgramExecution::Endpoints ProgramExecution::freeze_managed_endpoints(MetalContext& context, const Cores& cores) {
    // This uses actual SDK topology and service-safe logical grids. It must run
    // outside the admission lock: Device coordinate queries can enter context
    // and service owners. Only the original invocation's reserved physical
    // workers are admitted, never arbitrary Tensix/DRAM/PCIe coordinates.
    Endpoints result;
    for (const auto& [chip, workers] : cores) {
        auto* device = dynamic_cast<Device*>(context.device_manager()->get_active_device(chip));
        TT_FATAL(device && device->is_initialized(), "Managed endpoints require the original active SDK Device");
        const auto& soc = context.get_cluster().get_soc_desc(chip);
        const auto grid = device->compute_with_storage_grid_size();
        std::set<CoreCoord> covered;
        auto& endpoints = result[chip];
        for (uint32_t x = 0; x != grid.x; ++x) {
            for (uint32_t y = 0; y != grid.y; ++y) {
                const CoreCoord logical{x, y};
                const auto physical = soc.get_physical_tensix_core_from_logical(logical);
                if (!workers.contains(physical)) continue;
                covered.insert(physical);
                const auto translated = device->worker_core_from_logical_core(logical);
                for (uint8_t noc = 0; noc != TT_NATIVE_NOC_COUNT; ++noc) {
                    const auto coordinate = device->virtual_noc0_coordinate(noc, translated);
                    TT_FATAL(coordinate.x < TT_NATIVE_NOC_COORDINATE_LIMIT &&
                                 coordinate.y < TT_NATIVE_NOC_COORDINATE_LIMIT &&
                                 device->get_noc_unicast_encoding(noc, translated) ==
                                     context.hal().noc_xy_encoding(coordinate.x, coordinate.y),
                             "Managed endpoint differs from actual SDK NoC coordinate encoding");
                    endpoints.push_back({noc, static_cast<uint8_t>(coordinate.x),
                                         static_cast<uint8_t>(coordinate.y), 0});
                }
            }
        }
        TT_FATAL(covered == workers, "Managed footprint includes workers outside the actual safe compute grid");
    }
    return result;
}

void ProgramExecution::validate_managed_traffic(
    const Member& member, const NiuAdmission::Boots& boots, const Endpoints& endpoints,
    distributed::MeshDevice* mesh, bool payload_bound) {
    auto program = member.program.lock();
    TT_FATAL(program && member.kernels.size() == program->num_kernels(),
             "Managed native Program lost its complete algorithm inventory");
    validate_managed_reload(*program);
    std::vector<std::shared_ptr<Kernel>> retained;
    std::vector<const NativeElfKernel*> native;
    for (const auto& [identity, frozen] : member.kernels) {
        auto kernel = frozen.lock();
        const auto& current = program->get_kernels(identity.first);
        const auto found = current.find(identity.second);
        TT_FATAL(kernel && found != current.end() && found->second == kernel,
                 "Managed native Program algorithm identity changed");
        const auto* image = dynamic_cast<const NativeElfKernel*>(kernel.get());
        TT_FATAL(image, "Managed NIU invocation requires verified native algorithm traffic");
        for (const auto& [chip, device] : member.devices) {
            const auto boot = boots.find(chip);
            TT_FATAL(boot != boots.end() && boot->second && boot->second->live(),
                     "Managed native traffic requires its original live firmware boot");
            for (const auto& role : image->native_images().images)
                TT_FATAL(role.firmware().matches(boot->second->bundle()),
                         "Managed native traffic declaration differs from actual firmware boot");
            const auto* actual = dynamic_cast<const Device*>(device);
            TT_FATAL(actual && device->allocator(), "Managed native traffic requires the actual SDK allocator");
            if (payload_bound) image->validate_managed_traffic_bound(device->allocator()->impl().get_config());
            else image->validate_managed_traffic(device->allocator()->impl().get_config());
            const auto allowed = endpoints.find(chip);
            TT_FATAL(allowed != endpoints.end(), "Managed native traffic lost its original endpoint projection");
            image->validate_managed_endpoints(allowed->second);
        }
        if (mesh) {
            TT_FATAL(mesh->allocator_impl(), "Managed native traffic requires the actual mesh allocator");
            if (payload_bound) image->validate_managed_traffic_bound(mesh->allocator_impl()->get_config());
            else image->validate_managed_traffic(mesh->allocator_impl()->get_config());
        }
        retained.push_back(std::move(kernel));
        native.push_back(image);
    }
    if (payload_bound) NativeElfKernel::validate_managed_group_bound(native);
    else NativeElfKernel::validate_managed_group(native);
}

void ProgramExecution::validate_payload_issue_locked() const {
    if (replay_managed) {
        auto mesh = mesh_owner.lock();
        TT_FATAL(mesh != nullptr, "Managed trace replay issue lost its MeshDevice owner");
        for (const auto& bindings : replay_payload_bindings) {
            TT_FATAL(bindings != nullptr, "Managed trace replay lost its payload binding batch");
            validate_payload_bindings_for_replay(*mesh, *bindings);
        }
        for (const auto& [projection, batch] : replay_native_payloads) {
            TT_FATAL(
                projection != nullptr && batch != nullptr && batch->owner == projection.get(),
                "Managed trace replay lost its native payload inspection batch");
            validate_native_payload_for_replay(*mesh, *projection, batch->inspections);
        }
        return;
    }
    if (payload_bindings) {
        for (const auto& row : payload_bindings->rows) {
            auto* native = dynamic_cast<NativeElfKernel*>(row.kernel.get());
            const auto* image = native ? find_payload_image(*native, row.role) : nullptr;
            TT_FATAL(
                image && row.window < image->noc_windows().size(),
                "Managed issue lost its original payload image window");
            const auto offset = image->noc_windows()[row.window].abi_word_offset;
            auto& args = row.kernel->runtime_args(row.issuer);
            TT_FATAL(offset + 3 <= args.size(), "Managed issue runtime args lost the original payload tuple");
            TT_FATAL(
                std::equal(row.arguments.begin(), row.arguments.end(), args.begin() + offset),
                "Managed issue runtime args differ from the host payload binding tuple");
        }
    }
    if (native_payload) {
        native_payload->validate_active_issue_locked();
    }
}

std::unique_ptr<ProgramExecution::ManagedInvocation> ProgramExecution::acquire_managed(
    Program& program, std::span<IDevice* const> devices) {
    TT_FATAL(!devices.empty(), "Managed NIU invocation requires actual Devices and their boot");
    auto& context = MetalContext::instance(extract_context_id(devices.front()));
    for (auto* device : devices) {
        TT_FATAL(
            dynamic_cast<Device*>(device) && device->is_initialized() &&
                extract_context_id(device) == context.get_context_id(),
            "Managed NIU invocation requires open actual Devices in one context");
    }
    auto member = freeze_member(program, devices);
    auto cores = member.cores;
    Group group;
    group.members.push_back(0);
    group.cores = cores;
    std::vector<Member> members;
    members.push_back(std::move(member));
    std::vector<Group> groups;
    groups.push_back(std::move(group));
    return acquire_managed(context, Origin::Direct, std::move(cores), std::move(members), std::move(groups));
}

std::unique_ptr<ProgramExecution::ManagedInvocation> ProgramExecution::acquire_managed(
    distributed::MeshDevice& mesh, std::span<distributed::MeshWorkload* const> workloads) {
    return acquire_managed(mesh, workloads, static_cast<PayloadBindings*>(nullptr), {});
}

std::unique_ptr<ProgramExecution::ManagedInvocation> ProgramExecution::acquire_managed(
    distributed::MeshDevice& mesh,
    std::span<distributed::MeshWorkload* const> workloads,
    PayloadBindings&& bindings) {
    return acquire_managed(mesh, workloads, &bindings, {});
}

std::unique_ptr<ProgramExecution::ManagedInvocation> ProgramExecution::acquire_managed(
    distributed::MeshDevice& mesh,
    std::span<distributed::MeshWorkload* const> workloads,
    NativePayloadProjection&& projection,
    NativePayloadInspectionBatch&& batch) {
    NativePayloadProjection owned_projection(std::move(projection));
    NativePayloadInspectionBatch owned_batch(std::move(batch));
    owned_projection.validate(mesh, workloads, owned_batch);
    // Retain owned_batch across admission and release it here outside SDK locks
    // instead of storing permanent strong Inspections on native_payload.
    return acquire_managed(
        mesh, workloads, static_cast<PayloadBindings*>(nullptr), std::move(owned_projection.storage_));
}

std::unique_ptr<ProgramExecution::ManagedInvocation> ProgramExecution::acquire_managed(
    distributed::MeshDevice& mesh,
    std::span<distributed::MeshWorkload* const> workloads,
    PayloadBindings* payload_bindings,
    std::unique_ptr<NativePayloadProjection::Storage> native_payload) {
    TT_FATAL(!workloads.empty(), "Managed invocation requires a nonempty workload collection");
    std::unique_ptr<PayloadBindings::Storage> payload;
    if (payload_bindings) {
        payload = std::move(payload_bindings->storage_);
        TT_FATAL(payload && payload->mesh == &mesh,
                 "Payload binding batch was already consumed or belongs to another MeshDevice");
        std::vector<distributed::MeshWorkloadImpl*> current_workloads;
        std::vector<std::shared_ptr<ProgramImpl>> current_programs;
        validate_payload_rows(mesh, workloads, payload->rows, current_workloads, current_programs);
    }
    auto api_lock = mesh.impl().lock_api();
    auto& context = MetalContext::instance(mesh.impl().get_context_id());
    const auto origin = context.rtoptions().get_fast_dispatch() ? Origin::Queue : Origin::Direct;
    std::vector<Member> members;
    std::vector<Group> groups;
    std::vector<std::shared_ptr<distributed::MeshWorkloadImpl>> retained_workloads;
    std::set<const distributed::MeshWorkloadImpl*> workload_identities;
    std::set<const ProgramImpl*> program_identities;
    Cores cores;
    for (auto* workload : workloads) {
        TT_FATAL(workload, "Managed invocation received a null workload");
        TT_FATAL(workload->pimpl_, "Managed invocation received a moved-from workload");
        TT_FATAL(
            workload_identities.insert(workload->pimpl_.get()).second,
            "Managed invocation received a duplicate workload owner");
        TT_FATAL(!workload->get_programs().empty(), "Managed invocation received an empty workload");
        Group group;
        group.workload = workload->pimpl_;
        for (auto& [range, program] : workload->get_programs()) {
            TT_FATAL(
                std::none_of(group.placements.begin(), group.placements.end(), [&](const auto& previous) {
                    return previous.first.intersects(range);
                }),
                "Managed workload has overlapping Program mesh ranges");
            TT_FATAL(
                program_identities.insert(&program.impl()).second,
                "Managed invocation requires distinct Program owners across its workload collection");
            TT_FATAL(
                program.impl().get_context_id() == context.get_context_id(),
                "Managed Program belongs to another context");
            group.placements.emplace_back(range, program.impl().shared_from_this());
            const auto& devices = mesh.impl().get_local_devices(range);
            if (devices.empty()) {
                continue;
            }
            auto member = freeze_member(program, devices);
            member.group = GroupKey{groups.size()};
            TT_FATAL(!member.cores.empty(), "Managed workload requires nonempty Worker Program members");
            for (const auto& [chip, workers] : member.cores) {
                group.cores[chip].insert(workers.begin(), workers.end());
            }
            group.members.push_back(members.size());
            members.push_back(std::move(member));
        }
        TT_FATAL(!group.members.empty(), "Managed workload requires nonempty local Worker Program members");
        if (origin == Origin::Queue) {
            const auto& ids = workload->impl().determine_sub_device_ids(&mesh);
            group.subdevices.assign(ids.begin(), ids.end());
            TT_FATAL(group.subdevices.size() == 1, "Managed FD workload requires one dispatch subdevice batch");
            group.cores = dispatch_cores(mesh, group.subdevices);
        }
        for (const auto& [chip, workers] : group.cores) {
            cores[chip].insert(workers.begin(), workers.end());
        }
        retained_workloads.push_back(workload->pimpl_);
        groups.push_back(std::move(group));
    }
    return acquire_managed(
        context, origin, std::move(cores), std::move(members), std::move(groups), &mesh,
        std::move(retained_workloads), std::move(payload), std::move(native_payload));
}

std::unique_ptr<ProgramExecution::ManagedInvocation> ProgramExecution::acquire_managed(
    MetalContext& context,
    Origin origin,
    Cores cores,
    std::vector<Member> members,
    std::vector<Group> groups,
    distributed::MeshDevice* mesh,
    std::vector<std::shared_ptr<distributed::MeshWorkloadImpl>> workloads,
    std::unique_ptr<PayloadBindings::Storage> payload,
    std::unique_ptr<NativePayloadProjection::Storage> native_payload) {
    TT_FATAL(!members.empty() && !cores.empty(), "Managed NIU invocation requires a nonempty Worker footprint");
    // Validate every member and retained workload before consulting firmware or
    // reserving any physical selector. A malformed later group cannot publish
    // a partial invocation or be hidden by an earlier chip's missing boot.
    std::set<const ProgramImpl*> identities;
    for (const auto& member : members) {
        auto program = member.program.lock();
        TT_FATAL(
            program && !member.cores.empty() && identities.insert(program.get()).second,
            "Managed invocation requires distinct nonempty Worker Program members");
        TT_FATAL(program->get_context_id() == context.get_context_id(), "Managed Program belongs to another context");
        validate_managed_reload(*program);
        {
            auto guard = context.niu_admission().lock();
            if (auto previous = program->managed_niu_invocation_.lock()) {
                TT_FATAL(
                    previous->state == State::Withdrawn && previous->resources_retired,
                    "Managed Program still belongs to a single-shot invocation or retained Device generation");
            }
        }
        for (const auto& [chip, workers] : member.cores) {
            const auto& group_cores = groups.at(member.group.index).cores;
            const auto found = group_cores.find(chip);
            TT_FATAL(
                found != group_cores.end() &&
                    std::includes(found->second.begin(), found->second.end(), workers.begin(), workers.end()),
                "Managed dispatch footprint does not cover its Program members");
        }
    }
    {
        auto guard = context.niu_admission().lock();
        for (const auto& workload : workloads) {
            if (auto previous = workload->managed_niu_invocation_.lock()) {
                TT_FATAL(
                    previous->state == State::Withdrawn && previous->resources_retired,
                    "Managed workload still belongs to a single-shot invocation or retained Device generation");
            }
        }
    }
    NiuAdmission::Boots boots;
    std::vector<NiuRequest> requests;
    for (const auto& [chip, workers] : cores) {
        auto boot = context.native_firmware(chip);
        TT_FATAL(boot && boot->live(), "Managed NIU invocation requires a successful actual SDK boot");
        TT_FATAL(
            context.device_manager() && context.device_manager()->is_device_active(chip),
            "Managed invocation requires the actual SDK DeviceManager owner");
        boots.emplace(chip, std::move(boot));
        for (const auto& core : workers) {
            for (auto noc : {NiuNoc::Noc0, NiuNoc::Noc1}) {
                requests.push_back({{chip, core, noc}, niu_selector_count});
            }
        }
    }
    for (const auto& member : members) {
        for (const auto& [chip, device] : member.devices) {
            TT_FATAL(
                context.device_manager()->get_active_device(chip) == device,
                "Managed invocation requires actual SDK-owned Device identity");
        }
    }
    // Static algorithm eligibility and actual configured load-region bounds
    // precede reservation/publication. They do not prove NIU bootstrap or clean.
    auto endpoints = freeze_managed_endpoints(context, cores);
    for (const auto& member : members)
        validate_managed_traffic(member, boots, endpoints, mesh, payload != nullptr || native_payload != nullptr);
    std::string error;
    auto allocation = context.niu_admission().acquire_managed(boots, requests, error);
    TT_FATAL(allocation, "Managed NIU invocation admission failed: {}", error);
    const auto rollback_token = allocation->token_;
    try {
        auto execution = std::shared_ptr<ProgramExecution>(
            new ProgramExecution(context, origin, std::move(cores), std::move(allocation)));
        execution->invocation_identity = ::tt::tt_metal::experimental::native_detail::next_handoff_identity(
            next_invocation_identity);
        execution->boots = std::move(boots);
        execution->managed_endpoints = std::move(endpoints);
        execution->members = std::move(members);
        execution->groups = std::move(groups);
        execution->retained_workloads = std::move(workloads);
        execution->payload_bindings = std::move(payload);
        execution->native_payload = std::move(native_payload);
        for (const auto& member : execution->members) {
            execution->retained_programs.push_back(member.program.lock());
        }
        for (const auto& [chip, workers] : execution->footprint) {
            execution->attached_chips.insert(chip);
            execution->retirement_chips.insert(chip);
        }
        if (mesh) {
            execution->mesh_owner = mesh->shared_from_this();
            execution->subdevice_manager = mesh->get_active_sub_device_manager_id();
        }
        for (size_t index = 0; index != execution->members.size(); ++index) {
            for (const auto& [chip, workers] : execution->members[index].cores) {
                execution->leaves.emplace(LeafKey{index, chip}, Leaf{State::Reserved, workers});
            }
        }
        execution->validate_worker_state_admission(context);
        // Reserve the lifetime registry before publishing any Program binding.
        auto admission = execution->owner.lock();
        auto guard = admission->lock();
        TT_FATAL(
            admission->validate_managed_locked(guard, *execution->token, execution->boots, error),
            "Managed invocation changed before publication: {}",
            error);
        for (const auto& member : execution->members) {
            auto program = member.program.lock();
            if (auto previous = program->managed_niu_invocation_.lock()) {
                TT_FATAL(
                    previous->state == State::Withdrawn && previous->resources_retired,
                    "Managed Program was rebound or retains its previous Device generation");
            }
        }
        for (const auto& workload : execution->retained_workloads) {
            if (auto previous = workload->managed_niu_invocation_.lock()) {
                TT_FATAL(
                    previous->state == State::Withdrawn && previous->resources_retired,
                    "Managed workload was rebound or retains its previous Device generation");
            }
        }
        for (auto chip : execution->attached_chips) {
            admission->retirements_.try_emplace(chip, 0);
        }
        admission->executions_.reserve(admission->executions_.size() + 1);
        // The handle destructor needs these preallocated cancellation gates.
        // Construct it only after their allocation can no longer fail.
        auto result = std::unique_ptr<ManagedInvocation>(new ManagedInvocation(execution));
        admission->executions_.push_back(execution);
        // All remaining publication operations are nonthrowing.
        for (auto& member : execution->members) {
            auto program = member.program.lock();
            program->managed_niu_invocation_ = execution;
            program->managed_niu_bound_ = true;
        }
        for (const auto& workload : execution->retained_workloads) {
            workload->managed_niu_invocation_ = execution;
            workload->managed_niu_bound_ = true;
        }
        return result;
    } catch (...) {
        std::string ignored;
        context.niu_admission().cancel_unissued(rollback_token, ignored);
        throw;
    }
}

ProgramExecution::LeafKey ProgramExecution::leaf_key(Program& program, ChipId chip) const {
    for (size_t index = 0; index != members.size(); ++index) {
        if (members[index].program.lock().get() == &program.impl() && leaves.contains({index, chip})) {
            return {index, chip};
        }
    }
    TT_THROW("Managed invocation received an unsealed Program/device member");
}

ProgramExecution::GroupKey ProgramExecution::group_key(distributed::MeshWorkload& workload) const {
    TT_FATAL(workload.pimpl_, "Managed invocation received a moved-from workload");
    for (size_t index = 0; index != groups.size(); ++index) {
        if (groups[index].workload.lock() == workload.pimpl_) {
            return GroupKey{index};
        }
    }
    TT_THROW("Managed invocation received another workload owner");
}

void ProgramExecution::validate_group_locked(GroupKey key) const {
    TT_FATAL(
        managed && (state == State::Reserved || state == State::Issued) && !preparation.cancelled(),
        "Managed invocation is cancelled, retired or quarantined");
    // Group identity and one union reservation are implemented, but no real
    // SDK NIU-clean receiver yet certifies selector reuse between groups.
    // Reject before any compilation, configuration, binary load or GO. This
    // gate must be replaced by the actual LoadedFirmware capability/receiver,
    // never a caller claim or a per-group release/reacquire workaround.
    TT_FATAL(groups.size() == 1, "Managed ordered workload execution requires the actual SDK NIU-clean receiver");
    const auto& group = groups.at(key.index);
    TT_FATAL(
        group.state == GroupState::Reserved || group.state == GroupState::Issued,
        "Managed workload group was already stopped or retired");
    for (size_t index = 0; index != key.index; ++index) {
        TT_FATAL(groups[index].state == GroupState::Clean, "Managed workload group precedes actual NIU-clean reception");
    }
}

void ProgramExecution::validate_leaf_overlap_locked(LeafKey leaf) const {
    if (origin != Origin::Direct) {
        return;
    }
    const auto& workers = members[leaf.first].cores.at(leaf.second);
    for (const auto& [key, other] : leaves) {
        if (key == leaf || key.second != leaf.second ||
            (other.state != State::Issued && other.state != State::Stopped) ||
            groups[members[key.first].group.index].state == GroupState::Clean) {
            continue;
        }
        const auto& other_workers = members[key.first].cores.at(key.second);
        TT_FATAL(
            std::none_of(workers.begin(), workers.end(), [&](auto core) { return other_workers.contains(core); }),
            "Managed direct members cannot overlap before actual NIU-clean reception");
    }
}

void ProgramExecution::validate_member_locked(
    NiuAdmission& admission,
    const NiuAdmission::Guard& guard,
    Program& program,
    std::span<IDevice* const> devices,
    const Cores& cores) const {
    TT_FATAL(
        managed && (state == State::Reserved || state == State::Issued) && owner.lock().get() == &admission,
        "Managed invocation is retired or quarantined");
    TT_FATAL(
        program.impl().managed_niu_bound_ && program.impl().managed_niu_invocation_.lock().get() == this,
        "Managed Program invocation owner changed");
    for (auto* device : devices) {
        TT_FATAL(
            extract_context_id(device) == program.impl().get_context_id(),
            "Managed NIU invocation crosses contexts");
        TT_FATAL(device->is_initialized(), "Managed NIU invocation requires open Devices");
        const auto key = leaf_key(program, device->id());
        TT_FATAL(
            members[key.first].devices.at(device->id()) == device,
            "Managed invocation received another Device object for its frozen chip");
    }
    TT_FATAL(!cores.empty(), "Managed Program lost its frozen Worker placement");
    for (const auto& [chip, workers] : cores) {
        const auto key = leaf_key(program, chip);
        const auto& member = members[key.first];
        validate_group_locked(member.group);
        TT_FATAL(
            member.cores.at(chip) == workers && member.logical == program.impl().logical_cores() &&
                member.kernels.size() == program.impl().num_kernels(),
            "Managed Program placement or kernel inventory changed");
        for (const auto& [identity, kernel] : member.kernels) {
            const auto& kernels = program.impl().get_kernels(identity.first);
            const auto found = kernels.find(identity.second);
            TT_FATAL(
                found != kernels.end() && found->second == kernel.lock(), "Managed Program kernel identity changed");
        }
        validate_managed_traffic(
            member, boots, managed_endpoints, mesh_owner.lock().get(), payload_bindings != nullptr || native_payload != nullptr);
        TT_FATAL(leaves.at(key).state == State::Reserved, "Managed Program/device member was already submitted");
        validate_leaf_overlap_locked(key);
    }
    std::string error;
    TT_FATAL(
        admission.validate_managed_locked(guard, *token, boots, error),
        "Managed NIU invocation is stale: {}", error);
}

std::shared_ptr<ProgramExecution> ProgramExecution::validate_workload(
    distributed::MeshDevice& mesh, distributed::MeshWorkload& workload) {
    TT_FATAL(workload.pimpl_, "Cannot prepare a moved-from workload");
    if (!workload.pimpl_->managed_niu_bound_) {
        for (auto& [range, program] : workload.get_programs()) {
            TT_FATAL(!program.impl().managed_niu_bound_, "Managed Program moved to another workload owner");
            validate_ordinary_source(program.impl());
        }
        return nullptr;
    }
    auto execution = workload.pimpl_->managed_niu_invocation_.lock();
    TT_FATAL(execution, "Managed workload invocation owner has expired");
    auto admission = execution->owner.lock();
    TT_FATAL(
        admission && admission == MetalContext::instance(mesh.impl().get_context_id()).niu_admission_owner().lock(),
        "Managed workload crosses contexts");
    struct CurrentMember {
        Program* program;
        std::vector<IDevice*> devices;
        Cores cores;
    };
    std::vector<CurrentMember> current_members;
    for (auto& [range, program] : workload.get_programs()) {
        const auto& devices = mesh.impl().get_local_devices(range);
        if (!devices.empty()) {
            // SOC/context lookup must stay outside the NIU admission lock.
            current_members.push_back({&program, devices, program_cores(program, devices)});
        }
    }
    auto guard = admission->lock();
    const auto key = execution->group_key(workload);
    execution->validate_group_locked(key);
    const auto& group = execution->groups.at(key.index);
    TT_FATAL(
        execution->mesh_owner.lock().get() == &mesh &&
            execution->subdevice_manager == mesh.get_active_sub_device_manager_id() &&
            group.placements.size() == workload.get_programs().size(),
        "Managed workload changed its mesh, manager or complete member set");
    size_t local_members = 0;
    for (const auto& [range, frozen_program] : group.placements) {
        auto found = workload.get_programs().find(range);
        TT_FATAL(
            found != workload.get_programs().end() && &found->second.impl() == frozen_program.lock().get(),
            "Managed workload changed its Program identity or mesh placement");
        auto& program = found->second;
        const auto current = std::find_if(current_members.begin(), current_members.end(), [&](const auto& member) {
            return member.program == &program;
        });
        if (current == current_members.end()) {
            continue;
        }
        const auto& devices = current->devices;
        ++local_members;
        TT_FATAL(
            program.impl().managed_niu_bound_ && program.impl().managed_niu_invocation_.lock() == execution,
            "Managed workload mixes invocation members");
        const auto member_key = execution->leaf_key(program, devices.front()->id());
        const auto& member = execution->members.at(member_key.first);
        const auto& cores = current->cores;
        TT_FATAL(
            member.group == key && member.cores == cores,
            "Managed workload changed its complete member placement");
        for (auto* device : devices) {
            TT_FATAL(
                device->is_initialized() && member.devices.at(device->id()) == device,
                "Managed workload requires its original open Device objects");
        }
        execution->validate_member_locked(*admission, guard, program, devices, cores);
    }
    TT_FATAL(local_members == group.members.size(), "Managed workload changed its complete local member set");
    TT_FATAL(!execution->captured_for_trace, "Managed NIU invocation captured for trace cannot be reused directly");
    if (execution->origin == Origin::Queue) {
        for (uint32_t cq = 0; cq != mesh.num_hw_cqs(); ++cq) {
            if (mesh.mesh_command_queue(cq).trace_id().has_value()) {
                TT_FATAL(
                    !execution->has_dynamic_managed_leases(),
                    "Managed NIU invocation with dynamic SelectorLease or ItemWitnessLease does not support trace "
                    "capture");
            }
        }
    }
    std::string error;
    TT_FATAL(
        admission->validate_managed_locked(guard, *execution->token, execution->boots, error),
        "Managed workload binding changed: {}", error);
    return execution;
}

std::shared_ptr<ProgramExecution> ProgramExecution::reserve_dispatch(
    distributed::MeshDevice& mesh, std::span<const SubDeviceId> subdevices, distributed::MeshWorkload& workload) {
    auto execution = validate_workload(mesh, workload);
    if (!execution) {
        return reserve_dispatch(mesh, subdevices);
    }
    const auto cores = dispatch_cores(mesh, subdevices);
    auto admission = execution->owner.lock();
    TT_FATAL(admission, "Managed FD invocation context has closed");
    auto guard = admission->lock();
    const auto key = execution->group_key(workload);
    execution->validate_group_locked(key);
    const auto& group = execution->groups.at(key.index);
    TT_FATAL(
        execution->origin == Origin::Queue && group.cores == cores &&
            std::set<SubDeviceId>(group.subdevices.begin(), group.subdevices.end()) ==
                std::set<SubDeviceId>(subdevices.begin(), subdevices.end()),
        "Managed FD invocation changed its GO footprint");
    return execution;
}

const NiuAdmission::Allocation& ProgramExecution::ManagedInvocation::allocation() const { return *execution->managed; }

std::vector<ProgramExecution::ManagedInvocation::CompletionBinding>
ProgramExecution::completion_bindings() const {
    auto admission = owner.lock();
    TT_FATAL(admission, "Managed completion binding context has closed");
    auto guard = admission->lock();
    TT_FATAL(
        managed && token && !simulated && invocation_identity && !resources_retired &&
            state != State::Quarantined && state != State::Withdrawn && owner.lock().get() == admission.get(),
        "Managed completion binding requires a live invocation owner");
    size_t expected_selections = 0;
    for (const auto& [chip, workers] : footprint) expected_selections += workers.size() * 2;
    TT_FATAL(
        managed->selections().size() == expected_selections,
        "Managed completion binding lost an allocated physical NIU");
    std::vector<ManagedInvocation::CompletionBinding> result;
    result.reserve(managed->selections().size());
    for (const auto& selection : managed->selections()) {
        const auto boot = boots.find(selection.niu.chip);
        TT_FATAL(
            boot != boots.end() && boot->second && boot->second->live(),
            "Managed completion binding lost its original live firmware boot");
        result.push_back({selection.niu, selection.selectors, boot->second->boot_cookie(), invocation_identity});
    }
    return result;
}

std::vector<ProgramExecution::ManagedInvocation::CompletionBinding>
ProgramExecution::ManagedInvocation::completion_bindings() const {
    return execution->completion_bindings();
}

std::optional<ProgramExecution::ManagedInvocation::SelectorLease>
ProgramExecution::ManagedInvocation::acquire_selector(const NiuKey& niu) const {
    auto admission = execution->owner.lock();
    TT_FATAL(admission, "Managed selector lease context has closed");
    auto guard = admission->lock();
    TT_FATAL(
        execution->managed && execution->token && !execution->simulated && execution->invocation_identity &&
            !execution->resources_retired && execution->state == State::Reserved &&
            !execution->preparation.cancelled() && !execution->captured_for_trace &&
            execution->owner.lock().get() == admission.get(),
        "Managed selector lease requires a live invocation owner");
    std::string error;
    TT_FATAL(
        admission->validate_managed_locked(guard, *execution->token, execution->boots, error),
        "Managed selector lease lost its original boot admission: {}", error);
    const auto boot = execution->boots.find(niu.chip);
    if (boot == execution->boots.end()) {
        return std::nullopt;
    }
    auto selected = execution->managed->acquire_selector(niu);
    if (!selected) {
        return std::nullopt;
    }
    return SelectorLease(execution, std::move(*selected), boot->second->boot_cookie(), execution->invocation_identity);
}

std::optional<ProgramExecution::ManagedInvocation::ItemWitnessLease>
ProgramExecution::ManagedInvocation::acquire_item_witness(
    const SelectorLease& selector, const ItemWitnessRequirement& requirement) const {
    const auto valid_identity = [](uint64_t value) { return value && value != UINT64_MAX; };
    if (!selector.valid() || selector.owner_ != execution || !requirement.kernel || !valid_identity(requirement.item) ||
        !valid_identity(requirement.generation) || requirement.occurrence != 1 || !requirement.leaf ||
        (requirement.completion != ItemCompletionFact::ReadDestinationLocal &&
         requirement.completion != ItemCompletionFact::NonPostedWriteAcknowledged)) {
        return std::nullopt;
    }
    auto* native = dynamic_cast<NativeElfKernel*>(requirement.kernel.get());
    if (!native || native->native_images().images.size() != 1 ||
        !native->is_on_logical_core(requirement.logical_core)) {
        return std::nullopt;
    }
    const auto role = native->native_images().images.front().role();
    if (role != experimental::TensixKernelRole::Brisc && role != experimental::TensixKernelRole::Ncrisc) {
        return std::nullopt;
    }
    auto admission = execution->owner.lock();
    if (!admission) return std::nullopt;
    // Keep the allocation's destructor before the lifetime gate on unwind.
    // No allocator destructor or device IO is allowed under admission mutex.
    std::optional<Preparation> lifetime;
    std::shared_ptr<Buffer> backing;
    std::shared_ptr<ProgramImpl> original_program;
    auto storage = std::make_shared<ItemWitnessStorage>();
    storage->niu = selector.niu();
    storage->logical_core = requirement.logical_core;
    storage->kernel = requirement.kernel;
    storage->member = SIZE_MAX;
    {
        auto guard = admission->lock();
        if (execution->state != State::Reserved || !execution->managed || !execution->token ||
            execution->preparation.cancelled() || execution->captured_for_trace || execution->resources_retired ||
            execution->item_witnesses.size() >= UINT32_MAX - 1) return std::nullopt;
        std::string error;
        if (!admission->validate_managed_locked(guard, *execution->token, execution->boots, error))
            return std::nullopt;
        const auto boot = execution->boots.find(storage->niu.chip);
        if (boot == execution->boots.end() || !boot->second || !boot->second->live() ||
            boot->second->boot_cookie() != selector.boot_cookie() ||
            execution->invocation_identity != selector.invocation_id()) return std::nullopt;
        for (size_t index = 0; index != execution->members.size(); ++index) {
            const auto& member = execution->members[index];
            const auto cores = member.cores.find(storage->niu.chip);
            if (cores == member.cores.end() || !cores->second.contains(storage->niu.physical_worker)) continue;
            for (const auto& [identity, kernel] : member.kernels) {
                if (kernel.lock() != requirement.kernel) continue;
                if (storage->member != SIZE_MAX) return std::nullopt;
                storage->member = index;
                original_program = member.program.lock();
                storage->program = original_program;
                storage->device = member.devices.at(storage->niu.chip);
            }
        }
        if (!original_program || storage->member == SIZE_MAX) return std::nullopt;
        for (const auto& previous : execution->item_witnesses)
            if (previous->niu == storage->niu &&
                (previous->request().selector == selector.selector() ||
                 (previous->request().item == requirement.item && previous->request().generation == requirement.generation &&
                  previous->request().occurrence == requirement.occurrence && previous->request().leaf == requirement.leaf)))
                return std::nullopt;
        const auto epoch = admission->device_epochs_.find(storage->niu.chip);
        storage->device_epoch = epoch == admission->device_epochs_.end() ? 0 : epoch->second;
        storage->reception.emplace(tt_niu_item_witness_request{TT_NIU_ITEM_WITNESS_VERSION,
                            static_cast<uint32_t>(execution->item_witnesses.size() + 1),
                            selector.boot_cookie(), selector.invocation_id(), requirement.item,
                            requirement.generation, requirement.occurrence, requirement.leaf,
                            static_cast<uint8_t>(storage->niu.noc), selector.selector(),
                            static_cast<uint8_t>(role == experimental::TensixKernelRole::Brisc ? 1 : 2),
                            static_cast<uint8_t>(requirement.completion), 0});
        if (!execution->validate_item_witness_locked(*admission, guard, *storage, false) ||
            !execution->preparation.acquire()) return std::nullopt;
        lifetime.emplace(Preparation(execution, true));
    }
    auto& context = MetalContext::instance(original_program->get_context_id());
    if (context.niu_admission_owner().lock() != admission || !storage->device ||
        !storage->device->is_initialized() || !storage->device->allocator()) return std::nullopt;
    const auto& cluster = context.get_cluster();
    const auto& soc = cluster.get_soc_desc(storage->niu.chip);
    if (soc.get_physical_tensix_core_from_logical(storage->logical_core) != storage->niu.physical_worker)
        return std::nullopt;
    const auto single_core = CoreRangeSet(CoreRange(storage->logical_core, storage->logical_core));
    auto sharding = BufferShardingArgs(
        ShardSpecBuffer(single_core, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::range_lockstep_allocation::set_range_lockstep_allocation(sharding, true);
    backing = BufferImpl::create(storage->device, sizeof(tt_niu_item_witness_region),
                                 sizeof(tt_niu_item_witness_region), BufferType::L1, sharding);
    if (!backing || !backing->is_allocated() || backing->device() != storage->device) return std::nullopt;
    storage->address = backing->address();
    storage->backing = backing;
    const auto& layout = storage->device->allocator()->impl().get_config();
    if (storage->address % TT_NIU_ITEM_WITNESS_ALIGNMENT || storage->address < layout.l1_unreserved_base ||
        storage->address > layout.worker_l1_size ||
        sizeof(tt_niu_item_witness_region) > layout.worker_l1_size - storage->address) return std::nullopt;
    // Native algorithms may contain compiler-fixed local payload addresses.
    // Their admitted traffic envelopes remain authoritative even when no
    // separate Buffer object describes that scratch range to the allocator.
    const uint64_t witness_end = uint64_t(storage->address) + sizeof(tt_niu_item_witness_region);
    for (const auto& member : execution->members) {
        const auto cores = member.cores.find(storage->niu.chip);
        if (cores == member.cores.end() || !cores->second.contains(storage->niu.physical_worker)) continue;
        for (const auto& [identity, kernel] : member.kernels) {
            auto current = kernel.lock();
            if (!current || !current->is_native()) return std::nullopt;
            for (const auto& image : current->native_images().images) {
                const auto traffic = image.noc_contract();
                if (!traffic || (traffic->l1_begin < witness_end && storage->address < traffic->l1_end))
                    return std::nullopt;
            }
        }
    }
    const auto translated = soc.translate_coord_to(storage->niu.physical_worker, tt::CoordSystem::NOC0,
                                                    tt::CoordSystem::TRANSLATED);
    const tt_cxy_pair core(storage->niu.chip, translated.x, translated.y);
    const auto base = uint64_t(storage->address) +
                      context.hal().get_l1_noc_offset(HalProgrammableCoreType::TENSIX);
    {
        auto guard = admission->lock();
        if (!execution->validate_item_witness_locked(*admission, guard, *storage, false)) return std::nullopt;
    }
    const auto initialized = NiuHandoffReceiver::write_item_request(
        [&](uint32_t offset, std::span<const std::byte> bytes) {
            if (offset > sizeof(tt_niu_item_witness_region) ||
                bytes.size() > sizeof(tt_niu_item_witness_region) - offset) return NiuHandoffIoStatus::Failed;
            cluster.write_core(bytes.data(), static_cast<uint32_t>(bytes.size()), core, base + offset);
            cluster.l1_barrier(storage->niu.chip);
            return NiuHandoffIoStatus::Complete;
        },
        [&](uint32_t offset, std::span<std::byte> bytes) {
            if (offset > sizeof(tt_niu_item_witness_region) ||
                bytes.size() > sizeof(tt_niu_item_witness_region) - offset) return NiuHandoffIoStatus::Failed;
            cluster.read_core(bytes.data(), static_cast<uint32_t>(bytes.size()), core, base + offset);
            return NiuHandoffIoStatus::Complete;
        },
        storage->request());
    if (initialized != NiuHandoffWriteStatus::Published) return std::nullopt;
    auto guard = admission->lock();
    if (!execution->validate_item_witness_locked(*admission, guard, *storage, false)) return std::nullopt;
    // Reserve before either nonthrowing publication to keep the batch atomic.
    execution->item_witnesses.reserve(execution->item_witnesses.size() + 1);
    execution->retained_witness_backing.reserve(execution->retained_witness_backing.size() + 1);
    execution->item_witnesses.push_back(storage);
    execution->retained_witness_backing.push_back(backing);
    return ItemWitnessLease(execution, std::move(storage));
}

ProgramExecution::ManagedInvocation::ItemWitnessResult
ProgramExecution::ManagedInvocation::poll_item(const ItemWitnessLease& lease) const {
    // A foreign or moved-from lease has no authority over this invocation's
    // admission state, including no authority to quarantine its real owner.
    if (lease.owner_ != execution || !lease.storage_) return {ItemWitnessStatus::Invalidated, std::nullopt};
    auto admission = execution->owner.lock();
    if (!admission) return {ItemWitnessStatus::Invalidated, std::nullopt};
    std::optional<Preparation> lifetime;
    std::shared_ptr<Buffer> backing;
    std::shared_ptr<ProgramImpl> program;
    const auto& storage = *lease.storage_;
    using Reception = NiuHandoffReceiver::ItemReception;
    const auto issuer_state = [](State state) {
        return state == State::Stopped ? Reception::IssuerState::Stopped :
               state == State::Issued ? Reception::IssuerState::Issued : Reception::IssuerState::Reserved;
    };
    auto sampled_issuer = Reception::IssuerState::Reserved;
    const auto terminal_locked = [&](const NiuAdmission::Guard& guard, ItemWitnessStatus status) {
        // Keep every actual resource retained. Only original issued/stopped
        // admissions can be quarantined; actual withdrawal remains withdrawn.
        if (execution->token && (execution->state == State::Issued || execution->state == State::Stopped)) {
            std::string ignored;
            admission->quarantine_locked(guard, *execution->token, ignored);
            execution->state = State::Quarantined;
        } else if (execution->state == State::Reserved) {
            execution->preparation.cancel();
        }
        return ItemWitnessResult{status, std::nullopt};
    };
    const auto terminal = [&](ItemWitnessStatus status) {
        auto guard = admission->lock();
        return terminal_locked(guard, status);
    };
    const auto complete_locked = [&](const NiuAdmission::Guard& guard) {
        if (!storage.active_round) {
            const auto acknowledgement = storage.reception->acknowledgement();
            if (!storage.reception->accepted() || !acknowledgement)
                return terminal_locked(guard, ItemWitnessStatus::Rejected);
            storage.active_round = std::make_shared<ItemWitnessRound>(
                ItemWitnessRound{*storage.reception->accepted(), *acknowledgement});
        }
        return ItemWitnessResult{
            ItemWitnessStatus::Complete, ItemWitnessObservation(execution, lease.storage_, storage.active_round)};
    };
    const auto series_locked = [&](const NiuAdmission::Guard& guard) {
        const auto& terminal = storage.reception->terminal();
        const auto issuer = execution->leaves.at({storage.member, storage.niu.chip}).state;
        if (!terminal || storage.reception->accepted() || storage.active_round || issuer != State::Stopped) {
            return terminal_locked(guard, ItemWitnessStatus::Rejected);
        }
        if (!storage.series_terminal) {
            storage.series_terminal = std::make_shared<ItemWitnessSeries>(ItemWitnessSeries{*terminal});
        }
        const auto status = terminal->final_count() ? ItemWitnessStatus::Finished : ItemWitnessStatus::NotExecuted;
        return ItemWitnessResult{
            status, std::nullopt, ItemSeriesObservation(execution, lease.storage_, storage.series_terminal)};
    };
    {
        auto guard = admission->lock();
        if (std::find(execution->item_witnesses.begin(), execution->item_witnesses.end(), lease.storage_) ==
                execution->item_witnesses.end()) return {ItemWitnessStatus::Invalidated, std::nullopt};
        if (!execution->validate_item_witness_locked(*admission, guard, storage, true))
            return terminal_locked(guard, ItemWitnessStatus::Invalidated);
        // Another member can already be issued while this original leaf is
        // still being prepared. Zero counters there are not item completion.
        sampled_issuer = issuer_state(execution->leaves.at({storage.member, storage.niu.chip}).state);
        if (sampled_issuer == Reception::IssuerState::Reserved)
            return {ItemWitnessStatus::Pending, std::nullopt};
        // Only a previous fresh Stopped/End/Stopped receive creates this cache.
        // Revalidate the original admission/boot/epoch above on every reuse;
        // a retained observation cannot authorize polling after retirement.
        if (storage.reception->terminal()) {
            return series_locked(guard);
        }
        // Cached online delivery is immutable, but cannot stand in for the
        // fresh final publication of an actual stopped writer.
        if (storage.reception->accepted() && sampled_issuer != Reception::IssuerState::Stopped)
            return complete_locked(guard);
        backing = storage.backing.lock();
        program = storage.program.lock();
        if (!backing || !program) return terminal_locked(guard, ItemWitnessStatus::Invalidated);
        // A concurrent legitimate host preparation merely defers this poll.
        if (!execution->preparation.acquire()) return {ItemWitnessStatus::Pending, std::nullopt};
        lifetime.emplace(Preparation(execution, true));
    }
    try {
        auto& context = MetalContext::instance(program->get_context_id());
        if (context.niu_admission_owner().lock() != admission || !backing->is_allocated() ||
            backing->address() != storage.address || backing->device() != storage.device ||
            !storage.device->is_initialized()) return terminal(ItemWitnessStatus::Invalidated);
        const auto& cluster = context.get_cluster();
        const auto& soc = cluster.get_soc_desc(storage.niu.chip);
        if (soc.get_physical_tensix_core_from_logical(storage.logical_core) != storage.niu.physical_worker)
            return terminal(ItemWitnessStatus::Invalidated);
        const auto translated = soc.translate_coord_to(storage.niu.physical_worker, tt::CoordSystem::NOC0,
                                                      tt::CoordSystem::TRANSLATED);
        const tt_cxy_pair core(storage.niu.chip, translated.x, translated.y);
        const auto base = uint64_t(storage.address) +
                          context.hal().get_l1_noc_offset(HalProgrammableCoreType::TENSIX);
        auto observed = NiuHandoffReceiver::read_item([&](uint32_t offset, std::span<std::byte> bytes) {
            if (offset > sizeof(tt_niu_item_witness_region) ||
                bytes.size() > sizeof(tt_niu_item_witness_region) - offset) return NiuHandoffIoStatus::Failed;
            cluster.read_core(bytes.data(), static_cast<uint32_t>(bytes.size()), core, base + offset);
            return NiuHandoffIoStatus::Complete;
        });
        auto guard = admission->lock();
        if (!execution->validate_item_witness_locked(*admission, guard, storage, true))
            return terminal_locked(guard, ItemWitnessStatus::Invalidated);
        const auto issuer = execution->leaves.at({storage.member, storage.niu.chip}).state;
        switch (storage.reception->receive(sampled_issuer, issuer_state(issuer), observed)) {
            case Reception::Status::Complete: return complete_locked(guard);
            case Reception::Status::NotExecuted:
            case Reception::Status::Finished: return series_locked(guard);
            case Reception::Status::Pending: return {ItemWitnessStatus::Pending, std::nullopt};
            case Reception::Status::Invalidated: return terminal_locked(guard, ItemWitnessStatus::Invalidated);
            case Reception::Status::Rejected: return terminal_locked(guard, ItemWitnessStatus::Rejected);
            case Reception::Status::IoFailure: return terminal_locked(guard, ItemWitnessStatus::IoFailure);
        }
    } catch (...) {
        return terminal(ItemWitnessStatus::IoFailure);
    }
    return terminal(ItemWitnessStatus::Rejected);
}

ProgramExecution::ManagedInvocation::ItemAcknowledgementStatus
ProgramExecution::ManagedInvocation::acknowledge_item(const ItemWitnessObservation& observation) const {
    // Only the original SDK-minted delivery has authority to publish to this
    // slot. Foreign and already-consumed rounds cannot poison a live owner.
    if (observation.owner_ != execution || !observation.storage_ || !observation.round_)
        return ItemAcknowledgementStatus::Invalidated;
    auto admission = execution->owner.lock();
    if (!admission) return ItemAcknowledgementStatus::Invalidated;
    std::optional<Preparation> lifetime;
    std::shared_ptr<Buffer> backing;
    std::shared_ptr<ProgramImpl> program;
    const auto& storage = *observation.storage_;
    const auto current_round = [&] {
        return std::find(execution->item_witnesses.begin(), execution->item_witnesses.end(), observation.storage_) !=
                   execution->item_witnesses.end() && storage.active_round == observation.round_;
    };
    const auto terminal_locked = [&](const NiuAdmission::Guard& guard, ItemAcknowledgementStatus status) {
        if (execution->token && (execution->state == State::Issued || execution->state == State::Stopped)) {
            std::string ignored;
            admission->quarantine_locked(guard, *execution->token, ignored);
            execution->state = State::Quarantined;
        } else if (execution->state == State::Reserved) {
            execution->preparation.cancel();
        }
        return status;
    };
    const auto terminal = [&](ItemAcknowledgementStatus status) {
        auto guard = admission->lock();
        return terminal_locked(guard, status);
    };
    {
        auto guard = admission->lock();
        if (!current_round()) return ItemAcknowledgementStatus::Invalidated;
        if (!execution->validate_item_witness_locked(*admission, guard, storage, true))
            return terminal_locked(guard, ItemAcknowledgementStatus::Invalidated);
        const auto issuer = execution->leaves.at({storage.member, storage.niu.chip}).state;
        if (issuer != State::Issued && issuer != State::Stopped)
            return terminal_locked(guard, ItemAcknowledgementStatus::Invalidated);
        backing = storage.backing.lock();
        program = storage.program.lock();
        if (!backing || !program) return terminal_locked(guard, ItemAcknowledgementStatus::Invalidated);
        if (!execution->preparation.acquire()) return ItemAcknowledgementStatus::Pending;
        lifetime.emplace(Preparation(execution, true));
    }
    try {
        auto& context = MetalContext::instance(program->get_context_id());
        if (context.niu_admission_owner().lock() != admission || !backing->is_allocated() ||
            backing->address() != storage.address || backing->device() != storage.device || !storage.device ||
            !storage.device->is_initialized()) return terminal(ItemAcknowledgementStatus::Invalidated);
        const auto& cluster = context.get_cluster();
        const auto& soc = cluster.get_soc_desc(storage.niu.chip);
        if (soc.get_physical_tensix_core_from_logical(storage.logical_core) != storage.niu.physical_worker)
            return terminal(ItemAcknowledgementStatus::Invalidated);
        const auto translated = soc.translate_coord_to(storage.niu.physical_worker, tt::CoordSystem::NOC0,
                                                       tt::CoordSystem::TRANSLATED);
        const tt_cxy_pair core(storage.niu.chip, translated.x, translated.y);
        const auto base = uint64_t(storage.address) +
                          context.hal().get_l1_noc_offset(HalProgrammableCoreType::TENSIX);
        const auto published = NiuHandoffReceiver::write_item_acknowledgement(
            [&](uint32_t offset, std::span<const std::byte> bytes) {
                if (offset > sizeof(tt_niu_item_witness_region) ||
                    bytes.size() > sizeof(tt_niu_item_witness_region) - offset) return NiuHandoffIoStatus::Failed;
                cluster.write_core(bytes.data(), static_cast<uint32_t>(bytes.size()), core, base + offset);
                cluster.l1_barrier(storage.niu.chip);
                return NiuHandoffIoStatus::Complete;
            },
            [&](uint32_t offset, std::span<std::byte> bytes) {
                if (offset > sizeof(tt_niu_item_witness_region) ||
                    bytes.size() > sizeof(tt_niu_item_witness_region) - offset) return NiuHandoffIoStatus::Failed;
                cluster.read_core(bytes.data(), static_cast<uint32_t>(bytes.size()), core, base + offset);
                return NiuHandoffIoStatus::Complete;
            },
            observation.round_->acknowledgement);
        auto guard = admission->lock();
        if (!current_round()) return ItemAcknowledgementStatus::Invalidated;
        if (!execution->validate_item_witness_locked(*admission, guard, storage, true))
            return terminal_locked(guard, ItemAcknowledgementStatus::Invalidated);
        switch (published) {
            case NiuHandoffWriteStatus::IoFailure:
                return terminal_locked(guard, ItemAcknowledgementStatus::IoFailure);
            case NiuHandoffWriteStatus::ReadbackMismatch:
            case NiuHandoffWriteStatus::InvalidRequest:
                return terminal_locked(guard, ItemAcknowledgementStatus::Rejected);
            case NiuHandoffWriteStatus::Published: break;
        }
        if (!storage.reception->acknowledge(observation.round_->acknowledgement))
            return terminal_locked(guard, ItemAcknowledgementStatus::Rejected);
        storage.active_round.reset();
        return ItemAcknowledgementStatus::Acknowledged;
    } catch (...) {
        return terminal(ItemAcknowledgementStatus::IoFailure);
    }
}

std::vector<ProgramExecution::HandoffObservation> ProgramExecution::ManagedInvocation::handoff_observations() const {
    auto admission = execution->owner.lock();
    TT_FATAL(admission, "Managed handoff observation context has closed");
    auto guard = admission->lock();
    TT_FATAL(execution->handoff_snapshot, "Managed invocation has no stable handoff observation batch");
    execution->validate_handoff_locked(*admission, guard, *execution->handoff_snapshot);
    return execution->observed_handoffs;
}

std::vector<ProgramExecution::ManagedInvocation::CompletionObservation>
ProgramExecution::ManagedInvocation::completion_observations() const {
    const auto bindings = completion_bindings();
    const auto observations = handoff_observations();
    std::vector<CompletionObservation> result;
    result.reserve(bindings.size());
    for (const auto& binding : bindings) {
        const auto found = std::find_if(
            observations.begin(), observations.end(), [&](const HandoffObservation& observation) {
                return observation.chip == binding.niu.chip && observation.physical_worker == binding.niu.physical_worker;
            });
        TT_FATAL(
            found != observations.end(),
            "Managed completion observation lost the allocation's physical Worker mailbox");
        result.push_back({binding, *found});
    }
    return result;
}

std::optional<ProgramExecution::ManagedInvocation::SelectorObservation>
ProgramExecution::ManagedInvocation::observe_selector(const SelectorLease& selector) const {
    if (!selector.valid() || selector.owner_ != execution) return std::nullopt;
    auto admission = execution->owner.lock();
    if (!admission) return std::nullopt;
    auto guard = admission->lock();
    if (execution->state != State::Stopped || !execution->handoff_snapshot) return std::nullopt;
    execution->validate_handoff_locked(*admission, guard, *execution->handoff_snapshot);
    const auto niu = selector.niu();
    const auto boot = execution->boots.find(niu.chip);
    if (boot == execution->boots.end() || !boot->second || !boot->second->live() ||
        boot->second->boot_cookie() != selector.boot_cookie() ||
        execution->invocation_identity != selector.invocation_id())
        return std::nullopt;
    const auto selected = std::find_if(
        execution->managed->selections().begin(), execution->managed->selections().end(),
        [&](const auto& selection) { return selection.niu == niu; });
    if (selected == execution->managed->selections().end() ||
        selector.selector() >= niu_selector_count || !selected->selectors.test(selector.selector()))
        return std::nullopt;
    const auto observed = std::find_if(
        execution->observed_handoffs.begin(), execution->observed_handoffs.end(),
        [&](const auto& observation) {
            return observation.chip == niu.chip && observation.physical_worker == niu.physical_worker;
        });
    if (observed == execution->observed_handoffs.end() ||
        !NiuHandoffReceiver::closed_selector(
            observed->mailbox, execution->handoff_snapshot->expected.at(niu.chip).at(niu.physical_worker),
            static_cast<uint8_t>(niu.noc), selector.selector()))
        return std::nullopt;
    return SelectorObservation(execution, niu, selector.selector(), selector.boot_cookie(), selector.invocation_id());
}

ProgramExecution::ManagedInvocation::ResourceRetirementReception::Status
ProgramExecution::ManagedInvocation::ResourceRetirementReception::receive(
    Identity identity,
    const ProgramPreparation& preparation,
    std::span<const NiuHandoffReceiver::ItemReception* const> series,
    Inventory inventory) {
    if (identity != Identity::Current || preparation.cancelled()) {
        return Status::Invalidated;
    }
    if ((inventory != Inventory::RequireSeries && inventory != Inventory::AllowEmpty) ||
        (inventory == Inventory::RequireSeries && series.empty())) {
        return Status::Rejected;
    }
    for (size_t index = 0; index != series.size(); ++index) {
        if (!series[index] ||
            std::find(series.begin(), series.begin() + index, series[index]) != series.begin() + index) {
            return Status::Rejected;
        }
    }
    if (preparation.occupied()) {
        return Status::Pending;
    }
    for (const auto* reception : series) {
        if (!reception->terminal() || reception->accepted() ||
            reception->closed_prefix() != reception->acknowledged_prefix() ||
            reception->terminal()->final_count() != reception->closed_prefix()) {
            return Status::Pending;
        }
    }
    return Status::Ready;
}

bool ProgramExecution::ManagedInvocation::retire_selectors() const {
    return execution->retire_selectors_impl();
}

bool ProgramExecution::retire_selectors_impl() {
    auto admission = owner.lock();
    if (!admission) {
        return false;
    }
    auto guard = admission->lock();
    if (state != State::Stopped || !handoff_snapshot) {
        return false;
    }
    validate_handoff_locked(*admission, guard, *handoff_snapshot);
    // Aggregate counter closure, the last Closed and its ACK cannot substitute
    // the explicit source-series End. Only poll_item's fresh stopped read of
    // that epilogue publication establishes this prerequisite. Payload backing
    // visibility and retention still require their independent receivers.
    std::vector<const NiuHandoffReceiver::ItemReception*> series;
    series.reserve(item_witnesses.size());
    for (const auto& item : item_witnesses) {
        if (!item || !validate_item_witness_locked(*admission, guard, *item, true)) {
            return false;
        }
        series.push_back(&*item->reception);
    }
    if (ManagedInvocation::ResourceRetirementReception::receive(
            ManagedInvocation::ResourceRetirementReception::Identity::Current,
            preparation,
            series,
            ManagedInvocation::ResourceRetirementReception::Inventory::AllowEmpty) !=
        ManagedInvocation::ResourceRetirementReception::Status::Ready) {
        return false;
    }
    struct WorkerClean {
        NiuAdmission::WorkerHandoff* owner;
        NiuHandoffJournal journal;
    };
    std::vector<WorkerClean> clean_workers;
    clean_workers.reserve(observed_handoffs.size());
    for (const auto& observed : observed_handoffs) {
        auto& workers = *admission->boots_.at(observed.chip).handoffs;
        const auto worker = workers.find(observed.physical_worker);
        if (worker == workers.end()) {
            return false;
        }
        NiuHandoffJournal::SelectorMasks selectors{};
        for (const auto& selection : managed->selections()) {
            if (selection.niu.chip == observed.chip && selection.niu.physical_worker == observed.physical_worker) {
                selectors[static_cast<unsigned>(selection.niu.noc)] |=
                    static_cast<uint16_t>(selection.selectors.to_ulong());
            }
        }
        auto journal = worker->second.journal;
        if (!journal.record_clean(
                observed.mailbox,
                handoff_snapshot->expected.at(observed.chip).at(observed.physical_worker),
                selectors)) {
            return false;
        }
        clean_workers.push_back({&worker->second, std::move(journal)});
    }
    // Freeze the original native-owner identities before selector retirement
    // changes either ledger. No allocation follows a successful clean commit.
    auto terminal = std::make_shared<NativeBackingTerminal>(
        handoff_snapshot, invocation_identity, item_witnesses);
    std::string error;
    terminal->clean = admission->record_clean_locked(
        guard, *token, boots, handoff_snapshot->epochs, error);
    TT_FATAL(terminal->clean,
             "Managed selector clean reception lost its original stopped admission: {}", error);
    // All journal validation and allocation preceded the actual clean commit.
    // Only this private terminal lets a later live invocation reuse a Worker;
    // the raw byte observation above never grants successor issue authority.
    for (auto& worker : clean_workers) {
        worker.owner->journal = std::move(worker.journal);
        worker.owner->clean = terminal->clean;
    }
    for (auto& group : groups) group.state = GroupState::Clean;
    native_backing_terminal = std::move(terminal);
    // Selector clean only mints the private native-retirement predecessor.
    // The separate receiver below still owns detachment and destruction;
    // source payload visibility/last-use remain independent obligations.
    state = State::SelectorsClean;
    return true;
}

ProgramExecution::ManagedInvocation::NativeResourceRetirementStatus
ProgramExecution::ManagedInvocation::retire_native_resources() const {
    return execution->retire_native_resources_impl();
}

ProgramExecution::ManagedInvocation::NativeResourceRetirementStatus
ProgramExecution::retire_native_resources_impl() {
    using Status = ManagedInvocation::NativeResourceRetirementStatus;
    const auto admission = owner.lock();
    if (!admission) return Status::Invalidated;
    NiuAdmission::Retirement retired;
    {
        auto guard = admission->lock();
        if (!managed || !token || simulated ||
            owner.lock() != admission || preparation.cancelled())
            return Status::Invalidated;
        if (state == State::Quarantined ||
            (state == State::Withdrawn && !native_retirement_pending))
            return Status::Invalidated;
        if (state != State::SelectorsClean && !native_retirement_pending)
            return Status::Pending;
        const auto& terminal = native_backing_terminal;
        if (!terminal || !terminal->clean || !terminal->handoff ||
            terminal->handoff != handoff_snapshot || terminal->handoff != issued_handoff ||
            !terminal->invocation || terminal->invocation != invocation_identity ||
            terminal->witnesses != item_witnesses ||
            terminal->handoff->footprint != footprint || footprint.empty() ||
            attached_chips.size() != footprint.size())
            return Status::Rejected;
        std::string error;
        // A private receipt from record_clean_locked proves the original
        // successful transition even though its ledger record was erased.
        // Do not resample selectors: a later invocation may already own them.
        if (!admission->validate_clean_terminal_locked(
                guard, *terminal->clean, *token, boots, terminal->handoff->epochs, error) ||
            !admission->validate_clean_terminal_locked(
                guard, *terminal->clean, terminal->handoff->token, terminal->handoff->boots,
                terminal->handoff->epochs, error))
            return Status::Invalidated;
        for (const auto& [chip, workers] : footprint) {
            if (!attached_chips.contains(chip)) return Status::Invalidated;
        }
        if (native_retirement_pending)
            return resources_retired ? Status::Retired : Status::Pending;
        if (resources_retired || groups.empty() || leaves.empty() ||
            !std::all_of(groups.begin(), groups.end(), [](const auto& group) {
                return group.state == GroupState::Clean;
            }) || !std::all_of(leaves.begin(), leaves.end(), [](const auto& leaf) {
                return leaf.second.state == State::Stopped && leaf.second.pending.empty();
            }))
            return Status::Rejected;
        std::vector<const NiuHandoffReceiver::ItemReception*> series;
        series.reserve(terminal->witnesses.size());
        for (const auto& item : terminal->witnesses) {
            if (!item || !item->reception || !item->series_terminal || item->active_round)
                return Status::Rejected;
            series.push_back(&*item->reception);
        }
        switch (ManagedInvocation::ResourceRetirementReception::receive(
            ManagedInvocation::ResourceRetirementReception::Identity::Current, preparation, series,
            ManagedInvocation::ResourceRetirementReception::Inventory::AllowEmpty)) {
            case ManagedInvocation::ResourceRetirementReception::Status::Pending: return Status::Pending;
            case ManagedInvocation::ResourceRetirementReception::Status::Rejected: return Status::Rejected;
            case ManagedInvocation::ResourceRetirementReception::Status::Invalidated: return Status::Invalidated;
            case ManagedInvocation::ResourceRetirementReception::Status::Ready: break;
        }
        if (retained_programs.size() != members.size() ||
            retained_witness_backing.size() != terminal->witnesses.size())
            return Status::Rejected;
        for (size_t index = 0; index != members.size(); ++index) {
            const auto program = members[index].program.lock();
            if (!program || retained_programs[index] != program ||
                program->managed_niu_invocation_.lock().get() != this)
                return Status::Invalidated;
        }
        for (size_t index = 0; index != terminal->witnesses.size(); ++index) {
            const auto backing = terminal->witnesses[index]->backing.lock();
            if (!backing || retained_witness_backing[index] != backing)
                return Status::Invalidated;
        }
        for (const auto& workload : retained_workloads) {
            if (!workload || workload->managed_niu_invocation_.lock().get() != this)
                return Status::Invalidated;
        }
        // The existing lock-outside-destruction owner holds Device reopening
        // closed and publishes resources_retired only after every destructor.
        // Concurrent callers observe Pending until that final publication.
        native_retirement_pending = true;
        state = State::Withdrawn;
        admission->retire_managed_locked(*this, retired);
    }
    retired.release();
    return Status::Retired;
}

void ProgramExecution::retire_replay_managed() {
    const auto quarantine_if_stopped = [this]() noexcept {
        auto admission = owner.lock();
        if (!admission || !token) {
            return;
        }
        auto guard = admission->lock();
        if (state == State::Stopped) {
            std::string ignored;
            admission->quarantine_locked(guard, *token, ignored);
            state = State::Quarantined;
        }
    };
    const bool selectors_clean = retire_selectors_impl();
    if (!selectors_clean) {
        quarantine_if_stopped();
        TT_FATAL(false, "Managed NIU trace replay left unclosed selector transactions; NIUs quarantined");
    }
    const auto status = retire_native_resources_impl();
    if (status != ManagedInvocation::NativeResourceRetirementStatus::Retired) {
        quarantine_if_stopped();
        TT_FATAL(false, "Managed NIU trace replay failed to retire native resources");
    }
}

void ProgramExecution::validate_request_locked(
    NiuAdmission& admission, const NiuAdmission::Guard& guard, const HandoffSnapshot& snapshot) const {
    TT_FATAL(managed && token && !simulated && state == State::Issued && !resources_retired &&
                 preparation.owned() && !preparation.cancelled() && owner.lock().get() == &admission,
             "Managed handoff request requires its original issued host preparation");
    TT_FATAL(!footprint.empty() && snapshot.footprint == footprint && snapshot.boots == boots &&
                 snapshot.epochs.size() == footprint.size() && attached_chips.size() == footprint.size(),
             "Managed handoff request lost its original footprint or boot owners");
    std::string error;
    TT_FATAL(admission.validate_managed_locked(guard, snapshot.token, snapshot.boots, error),
             "Managed handoff request binding changed: {}", error);
    auto* record = admission.find_locked(snapshot.token, error);
    TT_FATAL(record && record == admission.find_locked(*token, error),
             "Managed handoff request lost its original token: {}", error);
    std::set<NiuKey> expected;
    for (const auto& [chip, workers] : footprint) {
        const auto epoch = admission.device_epochs_.find(chip);
        const auto frozen = snapshot.epochs.find(chip);
        TT_FATAL(attached_chips.contains(chip) && frozen != snapshot.epochs.end() &&
                     frozen->second == (epoch == admission.device_epochs_.end() ? 0 : epoch->second),
                 "Managed handoff request belongs to another Device epoch");
        for (const auto& worker : workers)
            for (auto noc : {NiuNoc::Noc0, NiuNoc::Noc1}) expected.insert({chip, worker, noc});
    }
    const std::set<NiuKey> actual(record->nius.begin(), record->nius.end());
    TT_FATAL(actual.size() == record->nius.size() && actual == expected,
             "Managed handoff request changed its exact physical NIUs");
    if (!snapshot.expected.empty()) {
        for (const auto& [chip, workers] : footprint) {
            const auto expected = snapshot.expected.find(chip);
            TT_FATAL(
                expected != snapshot.expected.end() && expected->second.size() == workers.size(),
                "Managed handoff request lost its complete Worker journal");
            const auto& journals = *admission.boots_.at(chip).handoffs;
            for (const auto& worker : workers) {
                const auto journal = journals.find(worker);
                const auto request = expected->second.find(worker);
                TT_FATAL(
                    journal != journals.end() && request != expected->second.end() &&
                        journal->second.journal.matches_request(request->second),
                    "Managed handoff request lost its original retained Worker journal");
            }
        }
    }
}

void ProgramExecution::validate_worker_state_admission(MetalContext& context) const {
    WorkerStates required;
    for (const auto& member : members) {
        for (const auto& [chip, workers] : member.worker_states) {
            for (const auto& [worker, states] : workers) required[chip][worker] |= states;
        }
    }
    if (required.empty()) return;

    auto admission = owner.lock();
    TT_FATAL(admission && token && state == State::Reserved && invocation_identity,
             "Worker-state admission requires the original managed reservation");
    const auto epochs = [&](const NiuAdmission::Guard& guard) {
        std::string error;
        TT_FATAL(admission->validate_managed_locked(guard, *token, boots, error),
                 "Worker-state admission lost its managed reservation: {}", error);
        std::map<ChipId, uint64_t> result;
        for (const auto& [chip, workers] : required) {
            const auto epoch = admission->device_epochs_.find(chip);
            result.emplace(chip, epoch == admission->device_epochs_.end() ? 0 : epoch->second);
        }
        return result;
    };
    const auto original_epochs = epochs(admission->lock());
    std::vector<HandoffObservation> predecessors;
    for (const auto& [chip, workers] : required) {
        for (const auto& [worker, states] : workers) {
            const auto& boot = *boots.at(chip);
            if ((states & TT_NATIVE_FLAG_STACK_EMPTY) && boot.reset_origin_ &&
                boot.reset_origin_->physical_worker() == worker &&
                !boot.worker_reset_identity(context.get_cluster(), chip, worker))
                throw MissingWorkerState(chip, worker, boot.boot_cookie(), boot.tensix_boot_generation_,
                                         invocation_identity, TT_NATIVE_FLAG_STACK_EMPTY);
            TT_FATAL(NiuHandoffReceiver::completed_tensix_reset(
                         context.get_cluster(), context.hal(), chip, worker, boots.at(chip)->tensix_boot_generation_),
                     "Worker-state admission requires the original physical Worker's completed reset generation");
            auto result = NiuHandoffReceiver::read(context.get_cluster(), context.hal(), chip, worker);
            TT_FATAL(result.status == NiuHandoffReadStatus::Observed && result.observation,
                     "Worker-state admission has no stable predecessor mailbox");
            predecessors.push_back({chip, worker, std::move(*result.observation)});
        }
    }
    const auto guard = admission->lock();
    TT_FATAL(original_epochs == epochs(guard), "Worker-state admission belongs to another Device epoch");
    const NiuHandoffJournal initial;
    for (const auto& [chip, worker, mailbox] : predecessors) {
        const auto& journals = *admission->boots_.at(chip).handoffs;
        const auto previous = journals.find(worker);
        if (previous != journals.end() && !previous->second.journal.initial()) {
            std::string error;
            TT_FATAL(admission->validate_worker_clean_locked(guard, previous->second, error),
                     "Worker-state admission lost its original clean terminal: {}", error);
        }
        const auto& journal = previous == journals.end() ? initial : previous->second.journal;
        const auto& boot = *boots.at(chip);
        const auto missing = journal.missing_worker_states(
            mailbox, boot.boot_cookie(), invocation_identity, required.at(chip).at(worker), firmware_traffic_contract(boot));
        TT_FATAL(missing.has_value(), "Worker-state admission requires the actual boot or retained clean predecessor");
        if (*missing) throw MissingWorkerState(
            chip, worker, boot.boot_cookie(), boot.tensix_boot_generation_, invocation_identity, *missing);
    }
}

void ProgramExecution::prepare_handoff() {
    if (!managed || simulated) return;
    auto admission = owner.lock();
    TT_FATAL(admission, "Managed handoff request context has closed");
    std::optional<Preparation> lifetime;
    std::shared_ptr<ProgramImpl> original_program;
    std::shared_ptr<HandoffSnapshot> frozen;
    Cores payload;
    {
        auto guard = admission->lock();
        if (issued_handoff) {
            validate_request_locked(*admission, guard, *issued_handoff);
            return;
        }
        TT_FATAL(token && !retained_programs.empty() && groups.size() == 1 && invocation_identity,
                 "Managed handoff request requires its original single-group invocation journal");
        frozen = std::make_shared<HandoffSnapshot>(HandoffSnapshot{*token, boots, footprint, {}, {}, {}});
        for (const auto& [chip, workers] : footprint) {
            const auto epoch = admission->device_epochs_.find(chip);
            frozen->epochs.emplace(chip, epoch == admission->device_epochs_.end() ? 0 : epoch->second);
        }
        validate_request_locked(*admission, guard, *frozen);
        for (const auto& member : members) {
            for (const auto& [chip, workers] : member.cores) {
                auto& assigned = payload[chip];
                const auto declared = member.worker_states.find(chip);
                for (const auto& worker : workers) {
                    TT_FATAL(assigned.insert(worker).second,
                             "Managed overlapping members require an owned multi-GO handoff journal");
                    if (declared != member.worker_states.end() && declared->second.contains(worker))
                        frozen->worker_states[chip].emplace(worker, declared->second.at(worker));
                }
            }
        }
        original_program = retained_programs.front();
        TT_FATAL(original_program && preparation.acquire(),
                 "Managed handoff request lost its original host preparation owner");
        lifetime.emplace(Preparation(shared_from_this(), true));
    }
    // Preparation retains the original Programs/resources while IO occurs
    // outside the admission lock. The immutable journal describes the actual
    // scheduled one-GO/non-reload submission, including empty FD recipients.
    auto& context = MetalContext::instance(original_program->get_context_id());
    TT_FATAL(context.niu_admission_owner().lock() == admission,
             "Managed handoff request resolved another context owner");
    const auto& cluster = context.get_cluster();
    const auto& hal = context.hal();
    std::vector<HandoffObservation> predecessors;
    for (const auto& [chip, workers] : frozen->footprint) {
        for (const auto& worker : workers) {
            const auto required = frozen->worker_states.find(chip);
            if (required != frozen->worker_states.end() && required->second.contains(worker)) {
                if (required->second.at(worker) & TT_NATIVE_FLAG_STACK_EMPTY) {
                    const auto& boot = *frozen->boots.at(chip);
                    TT_FATAL(boot.worker_reset_identity(cluster, chip, worker),
                             "Managed FlagStack handoff lost its original live worker reset");
                }
                TT_FATAL(NiuHandoffReceiver::completed_tensix_reset(cluster, hal, chip, worker,
                             frozen->boots.at(chip)->tensix_boot_generation_),
                         "Managed worker-state handoff lost the original physical Worker's completed reset generation");
            }
            auto result = NiuHandoffReceiver::read(cluster, hal, chip, worker);
            TT_FATAL(
                result.status == NiuHandoffReadStatus::Observed && result.observation,
                "Managed handoff request has no stable predecessor mailbox");
            predecessors.push_back({chip, worker, std::move(*result.observation)});
        }
    }
    {
        auto guard = admission->lock();
        validate_request_locked(*admission, guard, *frozen);
        for (const auto& predecessor : predecessors) {
            const auto chip = predecessor.chip;
            const auto& worker = predecessor.physical_worker;
            const auto& boot = frozen->boots.at(chip);
            auto& journals = *admission->boots_.at(chip).handoffs;
            const auto previous = journals.find(worker);
            NiuHandoffJournal initial;
            NiuHandoffJournal* journal = &initial;
            if (previous != journals.end()) {
                if (!previous->second.journal.initial()) {
                    std::string error;
                    TT_FATAL(admission->validate_worker_clean_locked(guard, previous->second, error),
                             "Managed handoff successor lost its original live clean terminal: {}", error);
                }
                journal = &previous->second.journal;
            }
            const auto sources = payload.find(chip);
            const bool has_payload = sources != payload.end() && sources->second.contains(worker);
            const auto required = frozen->worker_states.find(chip);
            uint8_t requirements = 0;
            if (required != frozen->worker_states.end() && required->second.contains(worker))
                requirements = required->second.at(worker);
            auto expected = journal->prepare_request(
                predecessor.mailbox, boot->boot_cookie(), invocation_identity, has_payload, requirements,
                firmware_traffic_contract(*boot));
            TT_FATAL(
                expected,
                "Managed handoff requires its actual boot initial state or retained clean Worker journal; "
                "unreceived control/GO is unsupported");
            if (previous == journals.end()) {
                journals.emplace(worker, NiuAdmission::WorkerHandoff{std::move(initial), nullptr});
            }
            frozen->expected[chip].emplace(worker, *expected);
        }
        validate_request_locked(*admission, guard, *frozen);
    }
    for (const auto& [chip, workers] : frozen->expected)
        for (const auto& [worker, expected] : workers)
            TT_FATAL(NiuHandoffReceiver::write_request(cluster, hal, chip, worker, expected.request) ==
                         NiuHandoffWriteStatus::Published,
                     "Managed handoff request publication failed");
    auto guard = admission->lock();
    validate_request_locked(*admission, guard, *frozen);
    issued_handoff = std::move(frozen);
    // Failure at any point unwinds the actual Submission, quarantining its
    // entire exclusion even if only a prefix of requests reached the device.
}

void ProgramExecution::validate_handoff_locked(
    NiuAdmission& admission, const NiuAdmission::Guard& guard, const HandoffSnapshot& snapshot) const {
    TT_FATAL(
        managed && token && !simulated && state == State::Stopped && !resources_retired &&
            owner.lock().get() == &admission,
        "Managed handoff observation requires its original stopped invocation");
    TT_FATAL(issued_handoff && issued_handoff.get() == &snapshot && snapshot.expected.size() == footprint.size(),
             "Managed handoff observation has no original issued request journal");
    TT_FATAL(
        !footprint.empty() && snapshot.footprint == footprint && snapshot.epochs.size() == footprint.size() &&
            attached_chips.size() == footprint.size(),
        "Managed handoff observation lost its complete physical footprint");
    TT_FATAL(
        !groups.empty() && std::all_of(groups.begin(), groups.end(), [](const auto& group) {
            return group.state == GroupState::Stopped;
        }) && !leaves.empty() && std::all_of(leaves.begin(), leaves.end(), [](const auto& entry) {
            return entry.second.state == State::Stopped && entry.second.pending.empty();
        }),
        "Managed handoff observation requires every original group and member to have stopped");
    std::string error;
    TT_FATAL(
        admission.validate_stopped_managed_locked(guard, snapshot.token, snapshot.boots, error),
        "Managed handoff observation binding changed: {}", error);
    auto* record = admission.find_locked(snapshot.token, error);
    TT_FATAL(
        record && record == admission.find_locked(*token, error) &&
            admission.validate_stopped_managed_locked(guard, *token, boots, error),
        "Managed handoff observation lost its original execution token: {}", error);
    std::set<NiuKey> expected;
    for (const auto& [chip, workers] : footprint) {
        const auto epoch = admission.device_epochs_.find(chip);
        const auto frozen = snapshot.epochs.find(chip);
        TT_FATAL(
            attached_chips.contains(chip) && frozen != snapshot.epochs.end() &&
                frozen->second == (epoch == admission.device_epochs_.end() ? 0 : epoch->second),
            "Managed handoff observation belongs to another Device epoch");
        for (const auto& worker : workers)
            for (auto noc : {NiuNoc::Noc0, NiuNoc::Noc1}) expected.insert({chip, worker, noc});
        const auto journal = snapshot.expected.find(chip);
        TT_FATAL(journal != snapshot.expected.end() && journal->second.size() == workers.size(),
                 "Managed handoff observation lost its complete request journal");
        for (const auto& worker : workers)
            TT_FATAL(
                journal->second.contains(worker) && admission.boots_.at(chip).handoffs->contains(worker) &&
                    admission.boots_.at(chip).handoffs->at(worker).journal.matches_request(journal->second.at(worker)),
                "Managed handoff observation lost its original physical Worker request journal");
    }
    const std::set<NiuKey> actual(record->nius.begin(), record->nius.end());
    TT_FATAL(
        actual.size() == record->nius.size() && actual == expected,
        "Managed handoff observation token changed its exact physical NIUs");
}

void ProgramExecution::observe_handoff() {
    auto admission = owner.lock();
    TT_FATAL(admission, "Managed handoff observation context has closed");
    auto self = shared_from_this();
    // Destroy the temporary Program owner before releasing the retirement
    // gate, so its final resource cleanup cannot outlive that gate.
    std::optional<Preparation> lifetime;
    std::shared_ptr<ProgramImpl> original_program;
    std::shared_ptr<const HandoffSnapshot> frozen;
    {
        auto guard = admission->lock();
        TT_FATAL(
            managed && token && !simulated && state == State::Stopped && !retained_programs.empty(),
            "Managed handoff observation requires its original stopped invocation and actual boot");
        TT_FATAL(issued_handoff, "Managed handoff observation has no issued request journal");
        validate_handoff_locked(*admission, guard, *issued_handoff);
        original_program = retained_programs.front();
        TT_FATAL(original_program, "Managed handoff observation lost its original Program owner");
        TT_FATAL(preparation.acquire(), "Managed handoff observation already has another host owner");
        // Reuse the existing host lifetime gate. Withdrawal may invalidate the
        // observation immediately, but cannot retire retained resources until
        // this RAII scope releases, including on every failure path.
        lifetime.emplace(Preparation(self, true));
        frozen = issued_handoff;
    }
    try {
        // Context IDs are only lookup keys. Recycled IDs cannot replace the
        // original admission owner. Existing SDK Context/Device caller-lifetime
        // requirements still apply; this does not authorize concurrent teardown.
        auto& context = MetalContext::instance(original_program->get_context_id());
        TT_FATAL(
            context.niu_admission_owner().lock() == admission,
            "Managed handoff observation resolved another context owner");
        const auto& cluster = context.get_cluster();
        const auto& hal = context.hal();
        std::vector<HandoffObservation> observed;
        for (const auto& [chip, workers] : frozen->footprint) {
            for (const auto& worker : workers) {
                auto result = NiuHandoffReceiver::read(cluster, hal, chip, worker);
                TT_FATAL(
                    result.status == NiuHandoffReadStatus::Observed && result.observation,
                    "Managed handoff mailbox has no stable observation");
                TT_FATAL(NiuHandoffReceiver::check(
                             *result.observation, frozen->expected.at(chip).at(worker)) == NiuHandoffCheck::Match,
                         "Managed handoff mailbox differs from its original invocation request or GO journal");
                observed.push_back({chip, worker, std::move(*result.observation)});
            }
        }
        auto guard = admission->lock();
        validate_handoff_locked(*admission, guard, *frozen);
        // Publish the entire batch only after the original token, live boots,
        // epochs and physical footprint still agree. No clean transition occurs.
        observed_handoffs.swap(observed);
        handoff_snapshot = std::move(frozen);
    } catch (...) {
        auto guard = admission->lock();
        observed_handoffs.clear();
        handoff_snapshot.reset();
        if (state == State::Stopped) {
            std::string ignored;
            admission->quarantine_locked(guard, frozen->token, ignored);
            state = State::Quarantined;
        }
        // A concurrent withdrawal keeps its Withdrawn state. The lifetime
        // scope then releases normally; quarantine owns any retained exclusion.
        throw;
    }
}

ProgramExecution::ManagedInvocation::~ManagedInvocation() {
    try {
        (void)retire_native_resources();
    } catch (...) {
        // Allocation failure cannot manufacture terminal proof or detach an
        // unverified owner. Preserve the original fail-closed abandonment.
    }
    execution->abandon_managed();
}

void ProgramExecution::abandon_managed(bool preparation_owner_only) noexcept {
    auto admission = owner.lock();
    NiuAdmission::Retirement retired;
    if (!admission || !token) {
        return;
    }
    auto guard = admission->lock();
    std::string ignored;
    if (preparation_owner_only && preparation.occupied() && !preparation.owned()) {
        return;
    }
    if (state == State::Reserved) {
        preparation.cancel();
        // Invalidate immediately, but the reservation still excludes new owners
        // until the last nested preparation has left all device writes.
        if (preparation.occupied()) {
            return;
        }
        admission->cancel_unissued_locked(guard, *token, ignored);
        state = State::Withdrawn;
        attached_chips.clear();
        admission->retire_managed_locked(*this, retired);
    } else if (state == State::Issued) {
        admission->quarantine_locked(guard, *token, ignored);
        state = State::Quarantined;
    }
}

ProgramExecution::~ProgramExecution() {
    if (state != State::Reserved) {
        return;
    }
    auto admission = owner.lock();
    if (!admission || !token) {
        return;
    }
    auto guard = admission->lock();
    if (state != State::Reserved) {
        return;
    }
    std::string ignored;
    admission->cancel_unissued_locked(guard, *token, ignored);
}

ProgramExecution::Submission::Submission(
    ProgramExecution& execution,
    internal::ServiceCoreManagerImpl* services,
    std::optional<LeafKey> leaf,
    std::optional<GroupKey> group) :
    execution(execution) {
    auto admission = execution.owner.lock();
    TT_FATAL(admission, "Program NIU admission context has closed");
    auto& owner = *admission;
    if (!execution.token || execution.simulated) {
        return;
    }
    auto guard = owner.lock();
    const bool first_issue = execution.state == State::Reserved;
    if (execution.managed) {
        TT_FATAL(!execution.captured_for_trace, "Managed NIU invocation captured for trace cannot be submitted directly");
        TT_FATAL(group, "Managed invocation requires its actual workload group");
        execution.validate_group_locked(*group);
        execution.validate_payload_issue_locked();
        const bool has_payload = execution.payload_bindings != nullptr || execution.native_payload != nullptr ||
                                 !execution.replay_payload_bindings.empty() || !execution.replay_native_payloads.empty();
        for (auto member : execution.groups.at(group->index).members)
            validate_managed_traffic(execution.members.at(member), execution.boots, execution.managed_endpoints,
                                     execution.mesh_owner.lock().get(), has_payload);
        TT_FATAL(execution.preparation.owned(), "Managed issue requires its actual host preparation owner");
        if (execution.origin == Origin::Direct) {
            TT_FATAL(
                leaf && execution.leaves.at(*leaf).state == State::Reserved &&
                    execution.members.at(leaf->first).group == *group,
                "Managed invocation requires one previously unsubmitted actual member");
            execution.validate_leaf_overlap_locked(*leaf);
        } else {
            TT_FATAL(
                !leaf && execution.groups.at(group->index).state == GroupState::Reserved,
                "Managed FD invocation can only submit each complete workload group once");
        }
    }
    std::vector<internal::ServiceCoreManagerImpl::CoreState*> service_claims;
    if (services) {
        service_claims = services->prepare_launch_locked(guard, execution);
    }
    if (first_issue && !execution.managed) {
        owner.executions_.reserve(owner.executions_.size() + 1);
    }
    auto self = execution.shared_from_this();
    std::string error;
    auto* record = owner.find_locked(*execution.token, error);
    TT_FATAL(record, "Program NIU issue failed: {}", error);
    NiuAdmission::Boots captured;
    for (const auto& [chip, binding] : record->bindings) {
        captured.emplace(chip, binding.boot.firmware);
    }
    TT_FATAL(
        !execution.replay_boots || *execution.replay_boots == captured,
        "Program NIU replay belongs to another firmware boot");
    TT_FATAL(
        !execution.managed || execution.boots == captured, "Managed invocation firmware boot changed before issue");
    if (first_issue) {
        TT_FATAL(owner.mark_issued_locked(guard, *execution.token, error), "Program NIU issue failed: {}", error);
    } else {
        TT_FATAL(
            execution.managed && record->state == NiuAdmission::State::Issued &&
                owner.validate_managed_locked(guard, *execution.token, execution.boots, error),
            "Managed invocation binding changed during submission: {}",
            error);
    }
    execution.boots = std::move(captured);
    execution.state = State::Issued;
    if (execution.managed) {
        execution.groups.at(group->index).state = GroupState::Issued;
        if (leaf) {
            execution.leaves.at(*leaf).state = State::Issued;
        } else {
            for (auto member : execution.groups.at(group->index).members) {
                for (const auto& [chip, workers] : execution.members[member].cores) {
                    execution.leaves.at({member, chip}).state = State::Issued;
                }
            }
        }
    }
    if (services) {
        services->commit_launch_locked(service_claims);
    }
    if (first_issue && !execution.managed) {
        owner.executions_.push_back(std::move(self));
    }
}

ProgramExecution::Submission::~Submission() {
    if (!committed) {
        execution.quarantine();
    }
}

ProgramExecution::Submission ProgramExecution::issue(internal::ServiceCoreManagerImpl* services) {
    return Submission(*this, services);
}

ProgramExecution::Submission ProgramExecution::issue(GroupKey group) {
    std::optional<Preparation> replay_prep;
    if (replay_managed) {
        auto admission = owner.lock();
        TT_FATAL(admission, "Managed trace replay context has closed");
        auto guard = admission->lock();
        TT_FATAL(preparation.acquire(), "Managed trace replay preparation already has another host owner");
        replay_prep.emplace(Preparation(shared_from_this(), true));
    }
    auto submission = Submission(*this, nullptr, std::nullopt, group);
    prepare_handoff();
    if (simulated && replay_managed) {
        replay_prep.reset();
        abandon_managed();
    }
    return submission;
}

ProgramExecution::Submission ProgramExecution::issue(
    Program& program, IDevice& device, internal::ServiceCoreManagerImpl* services) {
    const auto leaf = managed ? std::optional(leaf_key(program, device.id())) : std::nullopt;
    auto submission = Submission(*this, services, leaf, leaf ? std::optional(members[leaf->first].group) : std::nullopt);
    prepare_handoff();
    return submission;
}

std::shared_ptr<const ProgramExecution::DispatchFootprint> ProgramExecution::snapshot(
    std::span<const SubDeviceId> subdevices) const {
    auto admission = owner.lock();
    TT_FATAL(admission, "Program NIU trace context has closed");
    if (managed) {
        std::shared_ptr<DispatchFootprint> result;
        bool retire_now = false;
        {
            auto guard = admission->lock();
            TT_FATAL(
                token && state == State::Reserved && !preparation.cancelled() && !resources_retired &&
                    !captured_for_trace,
                "Managed NIU trace capture requires an unsubmitted live invocation");
            TT_FATAL(
                !has_dynamic_managed_leases(),
                "Managed NIU invocation with dynamic SelectorLease or ItemWitnessLease does not support trace capture");
            TT_FATAL(
                origin == Origin::Queue && groups.size() == 1 && !retained_programs.empty() && !footprint.empty(),
                "Managed NIU trace capture requires a single-group queue workload invocation");
            std::string error;
            TT_FATAL(
                admission->validate_managed_locked(guard, *token, boots, error),
                "Managed NIU trace capture failed: {}",
                error);
            validate_group_locked(GroupKey{0});
            validate_payload_issue_locked();
            auto mesh = mesh_owner.lock();
            TT_FATAL(mesh != nullptr, "Managed NIU trace capture lost its MeshDevice owner");
            TT_FATAL(
                groups[0].cores == footprint &&
                    std::set<SubDeviceId>(groups[0].subdevices.begin(), groups[0].subdevices.end()) ==
                        std::set<SubDeviceId>(subdevices.begin(), subdevices.end()),
                "Managed NIU trace capture changed its GO footprint");
            const bool has_payload = payload_bindings != nullptr || native_payload != nullptr;
            Cores assigned;
            for (auto member_idx : groups[0].members) {
                const auto& member = members.at(member_idx);
                validate_managed_traffic(member, boots, managed_endpoints, mesh.get(), has_payload);
                for (const auto& [chip, workers] : member.cores) {
                    for (const auto& worker : workers) {
                        TT_FATAL(
                            assigned[chip].insert(worker).second,
                            "Managed overlapping members require an owned multi-GO handoff journal");
                    }
                }
            }
            auto mf = std::make_shared<ManagedFootprint>();
            mf->members = members;
            mf->groups = groups;
            mf->managed_endpoints = managed_endpoints;
            mf->retained_programs = retained_programs;
            mf->retained_workloads = retained_workloads;
            mf->mesh_owner = mesh_owner;
            mf->subdevice_manager = subdevice_manager;
            mf->payload_bindings = payload_bindings;
            mf->native_payload = native_payload;

            result = std::shared_ptr<DispatchFootprint>(new DispatchFootprint);
            result->owner = owner;
            result->cores = footprint;
            result->subdevices.assign(subdevices.begin(), subdevices.end());
            for (const auto& [chip, _] : footprint) {
                result->epochs.emplace(chip, admission->device_epochs_[chip]);
            }
            result->boots = boots;
            result->managed_footprint = std::move(mf);

            captured_for_trace = true;
            preparation.cancel();
            retire_now = !preparation.occupied();
        }
        if (retire_now) {
            const_cast<ProgramExecution*>(this)->abandon_managed();
        }
        return result;
    }

    auto guard = admission->lock();
    auto result = std::shared_ptr<DispatchFootprint>(new DispatchFootprint);
    result->owner = owner;
    result->cores = pending;
    result->subdevices.assign(subdevices.begin(), subdevices.end());
    for (const auto& [chip, cores] : pending) {
        result->epochs.emplace(chip, admission->device_epochs_[chip]);
    }
    if (token) {
        std::string error;
        TT_FATAL(admission->validate_ordinary_locked(guard, *token, error), "Program NIU capture failed: {}", error);
        auto* record = admission->find_locked(*token, error);
        for (const auto& [chip, binding] : record->bindings) {
            result->boots.emplace(chip, binding.boot.firmware);
        }
    }
    return result;
}

std::shared_ptr<ProgramExecution> ProgramExecution::reserve_replay(
    distributed::MeshDevice& mesh,
    std::span<const std::shared_ptr<const DispatchFootprint>> footprints,
    std::span<const SubDeviceId> subdevices) {
    TT_FATAL(!footprints.empty(), "Program NIU replay requires its captured physical dispatch footprint");
    const bool has_managed = std::any_of(footprints.begin(), footprints.end(), [](const auto& footprint) {
        return footprint != nullptr && footprint->managed_footprint != nullptr;
    });
    if (!has_managed) {
        auto result = reserve_dispatch(mesh, subdevices);
        auto admission = result->owner.lock();
        TT_FATAL(admission, "Program NIU replay context has closed");
        auto guard = admission->lock();
        Cores captured;
        NiuAdmission::Boots boots;
        std::set<SubDeviceId> captured_subdevices;
        for (const auto& footprint : footprints) {
            TT_FATAL(footprint && footprint->owner.lock() == admission, "Program NIU trace belongs to another context");
            captured_subdevices.insert(footprint->subdevices.begin(), footprint->subdevices.end());
            for (const auto& [chip, cores] : footprint->cores) {
                TT_FATAL(
                    footprint->epochs.at(chip) == admission->device_epochs_[chip],
                    "Program NIU trace belongs to a closed Device generation");
                captured[chip].insert(cores.begin(), cores.end());
            }
            for (const auto& [chip, boot] : footprint->boots) {
                auto [it, inserted] = boots.emplace(chip, boot);
                TT_FATAL(inserted || it->second == boot, "Program NIU trace mixes firmware boots");
            }
        }
        TT_FATAL(
            captured_subdevices == std::set<SubDeviceId>(subdevices.begin(), subdevices.end()) &&
                captured == result->pending,
            "Program NIU trace dispatch recipients changed after capture");
        if (result->token) {
            std::string error;
            auto* record = admission->find_locked(*result->token, error);
            TT_FATAL(
                record && admission->validate_boots_locked(*record, boots, error),
                "Program NIU replay failed: {}",
                error);
        }
        result->replay_boots = std::move(boots);
        return result;
    }

    auto& context = MetalContext::instance(mesh.impl().get_context_id());
    auto admission = context.niu_admission_owner().lock();
    TT_FATAL(admission && mesh.is_initialized(), "Managed NIU trace replay context or MeshDevice has closed");
    const auto expected_cores = dispatch_cores(mesh, subdevices);

    Cores captured_cores;
    std::map<ChipId, uint64_t> captured_epochs;
    NiuAdmission::Boots captured_boots;
    std::set<SubDeviceId> captured_subdevices;
    std::vector<std::shared_ptr<const ManagedFootprint>> managed_footprints;
    {
        auto guard = admission->lock();
        for (const auto& footprint : footprints) {
            TT_FATAL(
                footprint && footprint->owner.lock() == admission,
                "Managed NIU trace belongs to another context");
            if (!footprint->managed_footprint) {
                TT_FATAL(
                    footprint->cores.empty() && footprint->subdevices.empty(),
                    "Trace cannot mix ordinary and managed NIU workloads");
                continue;
            }
            managed_footprints.push_back(footprint->managed_footprint);
            captured_subdevices.insert(footprint->subdevices.begin(), footprint->subdevices.end());
            for (const auto& [chip, workers] : footprint->cores) {
                const auto epoch = admission->device_epochs_.find(chip);
                const uint64_t current_epoch = (epoch == admission->device_epochs_.end()) ? 0 : epoch->second;
                TT_FATAL(
                    footprint->epochs.at(chip) == current_epoch,
                    "Managed NIU trace belongs to a closed Device generation");
                captured_epochs[chip] = current_epoch;
                captured_cores[chip].insert(workers.begin(), workers.end());
            }
            for (const auto& [chip, boot] : footprint->boots) {
                auto [it, inserted] = captured_boots.emplace(chip, boot);
                TT_FATAL(inserted || it->second == boot, "Managed NIU trace mixes firmware boots");
            }
        }
    }

    TT_FATAL(
        captured_subdevices == std::set<SubDeviceId>(subdevices.begin(), subdevices.end()) &&
            captured_cores == expected_cores && !captured_cores.empty(),
        "Managed NIU trace dispatch recipients changed after capture");

    std::vector<NiuRequest> requests;
    for (const auto& [chip, workers] : captured_cores) {
        auto live_boot = context.native_firmware(chip);
        const auto expected_boot = captured_boots.find(chip);
        TT_FATAL(
            expected_boot != captured_boots.end() && live_boot != nullptr && live_boot->live() &&
                live_boot == expected_boot->second,
            "Managed NIU trace firmware boot expired or changed since capture");
        TT_FATAL(
            context.device_manager() && context.device_manager()->is_device_active(chip),
            "Managed NIU trace replay requires active SDK DeviceManager devices");
        for (const auto& core : workers) {
            for (auto noc : {NiuNoc::Noc0, NiuNoc::Noc1}) {
                requests.push_back({{chip, core, noc}, niu_selector_count});
            }
        }
    }

    auto endpoints = freeze_managed_endpoints(context, captured_cores);

    std::vector<Member> replay_members;
    std::vector<std::shared_ptr<ProgramImpl>> replay_programs;
    std::vector<std::shared_ptr<distributed::MeshWorkloadImpl>> replay_workloads;
    std::vector<std::shared_ptr<const PayloadBindings::Storage>> validated_payload_bindings;
    std::vector<std::pair<
        std::shared_ptr<const NativePayloadProjection::Storage>,
        std::unique_ptr<NativePayloadInspectionBatch::Storage>>>
        validated_native_payloads;
    Group replay_group;
    replay_group.cores = captured_cores;
    replay_group.subdevices.assign(subdevices.begin(), subdevices.end());
    replay_group.state = GroupState::Reserved;

    std::set<const ProgramImpl*> seen_programs;
    std::set<const distributed::MeshWorkloadImpl*> seen_workloads;
    Cores assigned_workers;

    for (const auto& mf : managed_footprints) {
        TT_FATAL(
            mf->mesh_owner.lock().get() == &mesh && mf->subdevice_manager == mesh.get_active_sub_device_manager_id(),
            "Managed NIU trace MeshDevice or active SubDeviceManager changed after capture");
        for (const auto& [chip, expected_ep] : mf->managed_endpoints) {
            const auto found_ep = endpoints.find(chip);
            const bool same_ep =
                found_ep != endpoints.end() &&
                std::equal(
                    found_ep->second.begin(),
                    found_ep->second.end(),
                    expected_ep.begin(),
                    expected_ep.end(),
                    [](const tt_native_noc_endpoint& lhs, const tt_native_noc_endpoint& rhs) {
                        return lhs.noc == rhs.noc && lhs.x == rhs.x && lhs.y == rhs.y &&
                               lhs.reserved == rhs.reserved;
                    });
            TT_FATAL(same_ep, "Managed NIU trace worker endpoints changed after capture");
        }
        const bool mf_has_payload = mf->payload_bindings != nullptr || mf->native_payload != nullptr;
        if (mf->payload_bindings) {
            validate_payload_bindings_for_replay(mesh, *mf->payload_bindings);
            validated_payload_bindings.push_back(mf->payload_bindings);
        }
        if (mf->native_payload) {
            auto batch = mf->native_payload->inspect_outer();
            validate_native_payload_for_replay(mesh, *mf->native_payload, batch->inspections);
            validated_native_payloads.emplace_back(mf->native_payload, std::move(batch));
        }
        for (const auto& workload : mf->retained_workloads) {
            TT_FATAL(workload != nullptr, "Managed NIU trace lost its retained MeshWorkload owner");
            if (seen_workloads.insert(workload.get()).second) {
                replay_workloads.push_back(workload);
            }
        }
        if (replay_group.workload.expired() && !mf->retained_workloads.empty()) {
            replay_group.workload = mf->retained_workloads.front();
        }
        for (const auto& group : mf->groups) {
            replay_group.placements.insert(
                replay_group.placements.end(), group.placements.begin(), group.placements.end());
        }
        for (size_t idx = 0; idx != mf->members.size(); ++idx) {
            Member member = mf->members[idx];
            member.group = GroupKey{0};
            auto program = member.program.lock();
            TT_FATAL(
                program != nullptr && idx < mf->retained_programs.size() && mf->retained_programs[idx] == program &&
                    seen_programs.insert(program.get()).second,
                "Managed NIU trace requires distinct live Program members");
            TT_FATAL(
                program->get_context_id() == context.get_context_id(),
                "Managed NIU trace Program belongs to another context");
            validate_managed_reload(*program);
            for (const auto& [chip, device] : member.devices) {
                TT_FATAL(
                    device != nullptr && device->is_initialized() &&
                        context.device_manager()->get_active_device(chip) == device,
                    "Managed NIU trace requires its original open SDK Device objects");
            }
            for (const auto& [chip, workers] : member.cores) {
                const auto found = captured_cores.find(chip);
                TT_FATAL(
                    found != captured_cores.end() &&
                        std::includes(found->second.begin(), found->second.end(), workers.begin(), workers.end()),
                    "Managed NIU trace dispatch footprint does not cover its Program members");
                for (const auto& worker : workers) {
                    TT_FATAL(
                        assigned_workers[chip].insert(worker).second,
                        "Managed overlapping members require an owned multi-GO handoff journal");
                }
            }
            validate_managed_traffic(member, captured_boots, endpoints, &mesh, mf_has_payload);
            replay_group.members.push_back(replay_members.size());
            replay_programs.push_back(std::move(program));
            replay_members.push_back(std::move(member));
        }
    }

    {
        auto guard = admission->lock();
        for (const auto& program : replay_programs) {
            if (auto previous = program->managed_niu_invocation_.lock()) {
                TT_FATAL(
                    previous->state == State::Withdrawn && previous->resources_retired,
                    "Managed NIU trace Program still belongs to an active invocation or unretired generation");
            }
        }
        for (const auto& workload : replay_workloads) {
            if (auto previous = workload->managed_niu_invocation_.lock()) {
                TT_FATAL(
                    previous->state == State::Withdrawn && previous->resources_retired,
                    "Managed NIU trace workload still belongs to an active invocation or unretired generation");
            }
        }
    }

    std::string error;
    auto allocation = context.niu_admission().acquire_managed(captured_boots, requests, error);
    TT_FATAL(allocation, "Managed NIU trace replay admission failed: {}", error);
    const auto rollback_token = allocation->token_;
    try {
        auto execution = std::shared_ptr<ProgramExecution>(
            new ProgramExecution(context, Origin::Queue, std::move(captured_cores), std::move(allocation)));
        execution->invocation_identity =
            ::tt::tt_metal::experimental::native_detail::next_handoff_identity(next_invocation_identity);
        execution->boots = std::move(captured_boots);
        execution->managed_endpoints = std::move(endpoints);
        execution->members = std::move(replay_members);
        execution->groups.push_back(std::move(replay_group));
        execution->retained_programs = std::move(replay_programs);
        execution->retained_workloads = std::move(replay_workloads);
        execution->replay_payload_bindings = std::move(validated_payload_bindings);
        execution->replay_native_payloads = std::move(validated_native_payloads);
        execution->replay_managed = true;
        execution->mesh_owner = mesh.shared_from_this();
        execution->subdevice_manager = mesh.get_active_sub_device_manager_id();
        for (const auto& [chip, _] : execution->footprint) {
            execution->attached_chips.insert(chip);
            execution->retirement_chips.insert(chip);
        }
        for (size_t index = 0; index != execution->members.size(); ++index) {
            for (const auto& [chip, workers] : execution->members[index].cores) {
                execution->leaves.emplace(LeafKey{index, chip}, Leaf{State::Reserved, workers});
            }
        }
        execution->validate_worker_state_admission(context);
        auto guard = admission->lock();
        TT_FATAL(
            admission->validate_managed_locked(guard, *execution->token, execution->boots, error),
            "Managed NIU trace replay changed before publication: {}",
            error);
        for (const auto& [chip, expected_epoch] : captured_epochs) {
            const auto epoch = admission->device_epochs_.find(chip);
            const uint64_t current_epoch = (epoch == admission->device_epochs_.end()) ? 0 : epoch->second;
            TT_FATAL(current_epoch == expected_epoch, "Managed NIU trace replay Device epoch changed before publication");
        }
        for (const auto& program : execution->retained_programs) {
            if (auto previous = program->managed_niu_invocation_.lock()) {
                TT_FATAL(
                    previous->state == State::Withdrawn && previous->resources_retired,
                    "Managed NIU trace Program was rebound before replay publication");
            }
        }
        for (const auto& workload : execution->retained_workloads) {
            if (auto previous = workload->managed_niu_invocation_.lock()) {
                TT_FATAL(
                    previous->state == State::Withdrawn && previous->resources_retired,
                    "Managed NIU trace workload was rebound before replay publication");
            }
        }
        for (auto chip : execution->attached_chips) {
            admission->retirements_.try_emplace(chip, 0);
        }
        admission->executions_.reserve(admission->executions_.size() + 1);
        admission->executions_.push_back(execution);
        for (const auto& program : execution->retained_programs) {
            program->managed_niu_invocation_ = execution;
            program->managed_niu_bound_ = true;
        }
        for (const auto& workload : execution->retained_workloads) {
            workload->managed_niu_invocation_ = execution;
            workload->managed_niu_bound_ = true;
        }
        return execution;
    } catch (...) {
        std::string ignored;
        context.niu_admission().cancel_unissued(rollback_token, ignored);
        throw;
    }
}

void ProgramExecution::quarantine() noexcept {
    auto admission = owner.lock();
    if (!admission || !token) {
        return;
    }
    auto guard = admission->lock();
    if (state != State::Issued) {
        return;
    }
    std::string ignored;
    admission->quarantine_locked(guard, *token, ignored);
    state = State::Quarantined;
}

void ProgramExecution::stop() {
    auto admission = this->owner.lock();
    TT_FATAL(admission, "Program NIU completion context has closed");
    auto& owner = *admission;
    auto guard = owner.lock();
    if (!token || state != State::Issued) {
        return;
    }
    TT_FATAL(!managed, "Managed completion must name its actual workload group or Program/device member");
    std::string error;
    TT_FATAL(owner.record_stop_locked(*token, boots, error), "Program NIU stop failed: {}", error);
    state = State::Stopped;
    std::erase_if(owner.executions_, [](const auto& execution) {
        return !execution->managed && execution->state == State::Stopped;
    });
}

void ProgramExecution::stop(GroupKey key) {
    auto admission = owner.lock();
    TT_FATAL(admission, "Managed queue completion context has closed");
    bool stopped = false;
    {
        auto guard = admission->lock();
        if (!token || state != State::Issued) {
            return;
        }
        TT_FATAL(managed && origin == Origin::Queue, "Managed group completion requires its original queue invocation");
        auto& group = groups.at(key.index);
        TT_FATAL(group.state == GroupState::Issued, "Managed queue completion has no issued workload group");
        for (auto member : group.members) {
            for (const auto& [chip, workers] : members[member].cores) {
                auto& leaf = leaves.at({member, chip});
                TT_FATAL(leaf.state == State::Issued, "Managed queue completion omitted an issued member");
                leaf.state = State::Stopped;
                leaf.pending.clear();
            }
        }
        receive_managed_stop_locked(*admission);
        stopped = state == State::Stopped;
    }
    if (stopped) {
        observe_handoff();
        if (replay_managed) {
            retire_replay_managed();
        }
    }
}

void ProgramExecution::receive_managed_stop_locked(NiuAdmission& admission) {
    for (auto& group : groups) {
        if (group.state != GroupState::Issued) {
            continue;
        }
        const bool stopped = std::all_of(group.members.begin(), group.members.end(), [&](auto member) {
            const auto& cores = members[member].cores;
            return std::all_of(cores.begin(), cores.end(), [&](const auto& entry) {
                return leaves.at({member, entry.first}).state == State::Stopped;
            });
        });
        if (stopped) {
            group.state = GroupState::Stopped;
        }
    }
    if (!std::all_of(groups.begin(), groups.end(), [](const auto& group) {
            return group.state == GroupState::Stopped || group.state == GroupState::Clean;
        })) {
        return;
    }
    std::string error;
    TT_FATAL(admission.record_stop_locked(*token, boots, error), "Managed NIU stop failed: {}", error);
    state = State::Stopped;
    // The same registry retains the stopped managed token until an actual
    // clean receiver or boot withdrawal. Stopped is never permission to reuse.
}

void ProgramExecution::stop(Program& program, IDevice& device) {
    if (!managed) {
        stop();
        return;
    }
    auto admission = owner.lock();
    TT_FATAL(admission, "Managed completion context has closed");
    bool stopped = false;
    {
        auto guard = admission->lock();
        TT_FATAL(state == State::Issued && origin == Origin::Direct, "Managed direct completion has no issued invocation");
        auto& leaf = leaves.at(leaf_key(program, device.id()));
        TT_FATAL(leaf.state == State::Issued, "Managed direct completion has no issued member");
        leaf.state = State::Stopped;
        leaf.pending.clear();
        receive_managed_stop_locked(*admission);
        stopped = state == State::Stopped;
    }
    if (stopped) {
        observe_handoff();
        if (replay_managed) {
            retire_replay_managed();
        }
    }
}

ProgramExecution::Completion ProgramExecution::observe_cores(
    MetalContext& context, ChipId chip, std::set<CoreCoord> physical) {
    Completion result;
    result.owner = context.niu_admission_owner();
    result.chip = chip;
    result.physical = std::move(physical);
    auto target = context.get_cluster().get_target_device_type();
    if (target == tt::TargetDevice::Mock || target == tt::TargetDevice::Emule) {
        return result;
    }
    auto& owner = context.niu_admission();
    auto guard = owner.lock();
    for (auto& execution : owner.executions_) {
        if (execution->origin != Origin::Direct || execution->state != State::Issued) {
            continue;
        }
        if (execution->managed) {
            for (const auto& [key, leaf] : execution->leaves) {
                if (key.second != chip || leaf.state != State::Issued) {
                    continue;
                }
                if (std::any_of(result.physical.begin(), result.physical.end(), [&](auto core) {
                        return leaf.pending.contains(core);
                    })) {
                    result.managed_leaves.emplace_back(execution, key);
                }
            }
            continue;
        }
        auto found = execution->pending.find(chip);
        if (found == execution->pending.end()) {
            continue;
        }
        if (std::none_of(result.physical.begin(), result.physical.end(), [&](auto core) {
                return found->second.contains(core);
            })) {
            continue;
        }
        result.executions.push_back(execution);
    }
    return result;
}

void ProgramExecution::Completion::receive() {
    auto admission = this->owner.lock();
    TT_FATAL(admission, "Program NIU completion context has closed");
    auto& owner = *admission;
    std::vector<std::shared_ptr<ProgramExecution>> stopped_managed;
    stopped_managed.reserve(managed_leaves.size());
    {
        auto guard = owner.lock();
        for (auto& [execution, key] : managed_leaves) {
            if (execution->state != State::Issued) {
                continue;
            }
            auto& leaf = execution->leaves.at(key);
            if (leaf.state != State::Issued) {
                continue;
            }
            for (auto core : physical) {
                leaf.pending.erase(core);
            }
            if (leaf.pending.empty()) {
                leaf.state = State::Stopped;
            }
            execution->receive_managed_stop_locked(owner);
            if (execution->state == State::Stopped) stopped_managed.push_back(execution);
        }
        for (auto& execution : executions) {
            if (execution->state != State::Issued) {
                continue;
            }
            auto found = execution->pending.find(chip);
            if (found == execution->pending.end()) {
                continue;
            }
            for (auto core : physical) {
                found->second.erase(core);
            }
            if (found->second.empty()) {
                execution->pending.erase(found);
            }
            if (!execution->pending.empty()) {
                continue;
            }
            std::string error;
            TT_FATAL(
                owner.record_stop_locked(*execution->token, execution->boots, error), "Program NIU stop failed: {}", error);
            execution->state = State::Stopped;
        }
        std::erase_if(owner.executions_, [](const auto& execution) {
            return !execution->managed && execution->state == State::Stopped;
        });
        received = true;
    }
    for (const auto& execution : stopped_managed) execution->observe_handoff();
}

ProgramExecution::Completion::~Completion() {
    if (!received) {
        for (auto& [execution, key] : managed_leaves) {
            execution->quarantine();
        }
        for (auto& execution : executions) {
            execution->quarantine();
        }
    }
}

ProgramExecution::Completion ProgramExecution::observe_logical_cores(
    MetalContext& context, ChipId chip, const std::vector<std::vector<CoreCoord>>& logical) {
    std::set<CoreCoord> physical;
    const auto& soc = context.get_cluster().get_soc_desc(chip);
    for (size_t index = 0; index != logical.size(); ++index) {
        if (context.hal().get_core_type(index) != CoreType::WORKER) {
            continue;
        }
        for (auto core : logical[index]) {
            physical.insert(soc.get_physical_tensix_core_from_logical(core));
        }
    }
    return observe_cores(context, chip, std::move(physical));
}

ProgramExecution::Completion ProgramExecution::observe_program(IDevice& device, Program& program) {
    auto& context = MetalContext::instance(extract_context_id(&device));
    return observe_logical_cores(context, device.id(), program.impl().logical_cores());
}
}  // namespace tt::tt_metal::detail
