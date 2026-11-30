// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "impl/context/niu_admission.hpp"
#include "impl/context/niu_handoff_receiver.hpp"
#include "impl/program/slow_dispatch.hpp"

#include <gtest/gtest.h>
#include <elf.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <limits>
#include <future>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include <internal/service/service_core_manager.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/dispatch_context.hpp>
#include <tt-metalium/experimental/native_kernel.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_device_view.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/sub_device.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "distributed/fd_mesh_command_queue.hpp"
#include "distributed/pinned_memory_impl.hpp"
#include "../api/metal2_host_api/test_helpers.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/device/device_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "impl/experimental/native_kernel/native_image.hpp"
#include "impl/dispatch/dispatch_core_manager.hpp"
#include "impl/dispatch/system_memory_manager.hpp"
#include "impl/internal/service/service_core_manager_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "impl/program/program_execution.hpp"
#include "impl/threading/thread_pool.hpp"
#include "llrt/tt_cluster.hpp"

#include "impl/memory_tracking/memory_stats_shm.hpp"
#include "impl/memory_tracking/shm_tracking_processor.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <mutex>
#include <new>

namespace {
thread_local size_t unexpected_handoff_reads = 0;
}

namespace tt::tt_metal::detail {
// The real Mock fixtures cannot create a successful firmware boot. Reject any
// attempt to reach mailbox transport rather than manufacture observation bytes.
__attribute__((visibility("default")))
NiuHandoffReadResult NiuHandoffReceiver::read(const Cluster&, const Hal&, ChipId, CoreCoord) {
    ++unexpected_handoff_reads;
    throw std::runtime_error("Unexpected mailbox transport without an actual managed boot");
}
}

namespace tt::tt_metal {
namespace {

template <class Allocation>
constexpr bool mutable_managed_token = requires(Allocation& allocation) {
    allocation.token = NiuAdmission::Token{};
};
template <class Allocation>
constexpr bool mutable_managed_selections = requires(Allocation& allocation) {
    allocation.selections.clear();
};

TEST(NiuManagedInvocationContractTest, AllocationProjectionCannotBeForgedOrMutated) {
    EXPECT_FALSE(std::is_default_constructible_v<NiuAdmission::Allocation>);
    EXPECT_FALSE(std::is_aggregate_v<NiuAdmission::Allocation>);
    EXPECT_FALSE(mutable_managed_token<NiuAdmission::Allocation>);
    EXPECT_FALSE(mutable_managed_selections<NiuAdmission::Allocation>);
    EXPECT_FALSE(std::is_copy_assignable_v<NiuAdmission::Allocation>);
    EXPECT_FALSE(std::is_move_assignable_v<NiuAdmission::Allocation>);
    using SelectionView = decltype(std::declval<const NiuAdmission::Allocation&>().selections());
    EXPECT_TRUE((std::is_same_v<SelectionView, std::span<const detail::NiuSelection>>));
}

template <class Binding>
concept exposes_completion_transaction_identity = requires(const Binding& binding) {
    binding.niuId;
    binding.trid;
};

TEST(NiuManagedInvocationContractTest, CompletionBindingCarriesOnlyActualAllocationAndBootCorrelation) {
    using Binding = detail::ProgramExecution::ManagedInvocation::CompletionBinding;
    EXPECT_FALSE(exposes_completion_transaction_identity<Binding>);
    EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Binding&>().niu), detail::NiuKey>));
    EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Binding&>().selectors), detail::NiuSelectorMask>));
    EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Binding&>().boot_cookie), uint64_t>));
    EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Binding&>().invocation_id), uint64_t>));
    // The SDK deliberately has no transaction-ID provider or per-item
    // completion observation yet. A runtime adapter must therefore reject a
    // nonempty package inventory instead of deriving NIU/TRID from a scope or
    // address. Aggregate mailbox observations remain separately typed.
    using Observation = detail::ProgramExecution::ManagedInvocation::CompletionObservation;
    EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Observation&>().binding), Binding>));
    EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Observation&>().handoff),
                                detail::ProgramExecution::HandoffObservation>));
}

template <class Allocation>
concept exposes_selector_sublease = requires(const Allocation& allocation, const detail::NiuKey& key) {
    allocation.acquire_selector(key);
};

template <class Invocation>
concept exposes_selector_observation = requires(
    const Invocation& invocation, const typename Invocation::SelectorLease& selector) {
    typename Invocation::SelectorObservation;
    invocation.observe_selector(selector);
    invocation.retire_selectors();
};

template <class Invocation>
void check_selector_observation_contract() {
    if constexpr (!exposes_selector_observation<Invocation>) {
        ADD_FAILURE() << "Managed invocation has no original-owner selector observation";
    } else {
        using Observation = typename Invocation::SelectorObservation;
        EXPECT_FALSE(std::is_default_constructible_v<Observation>);
        EXPECT_FALSE(std::is_aggregate_v<Observation>);
        EXPECT_TRUE((std::is_same_v<
            decltype(std::declval<const Invocation&>().observe_selector(
                std::declval<const typename Invocation::SelectorLease&>())),
            std::optional<Observation>>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Observation&>().niu()), detail::NiuKey>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Observation&>().selector()), uint8_t>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Observation&>().boot_cookie()), uint64_t>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Observation&>().invocation_id()), uint64_t>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Invocation&>().retire_selectors()), bool>));
    }
}

TEST(NiuManagedInvocationContractTest, SelectorObservationCannotBeMintedByTheRuntimeAdapter) {
    check_selector_observation_contract<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
concept exposes_item_witness_owner = requires(
    const Invocation& invocation, const typename Invocation::SelectorLease& selector,
    const typename Invocation::ItemWitnessLease& lease,
    const typename Invocation::ItemWitnessRequirement& requirement) {
    typename Invocation::ItemWitnessObservation;
    invocation.acquire_item_witness(selector, requirement);
    invocation.poll_item(lease);
};

template <class Invocation>
void check_item_witness_owner_contract() {
    if constexpr (!exposes_item_witness_owner<Invocation>) {
        ADD_FAILURE() << "Managed invocation has no owned item witness allocation/observer";
    } else {
        using Lease = typename Invocation::ItemWitnessLease;
        using Observation = typename Invocation::ItemWitnessObservation;
        EXPECT_FALSE(std::is_default_constructible_v<Lease>);
        EXPECT_FALSE(std::is_aggregate_v<Lease>);
        EXPECT_FALSE(std::is_copy_constructible_v<Lease>);
        EXPECT_TRUE(std::is_move_constructible_v<Lease>);
        EXPECT_FALSE(std::is_default_constructible_v<Observation>);
        EXPECT_FALSE(std::is_aggregate_v<Observation>);
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Lease&>().address()), uint32_t>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Lease&>().request()),
                                   const tt_niu_item_witness_request&>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Observation&>().request()),
                                   const tt_niu_item_witness_request&>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Invocation&>().poll_item(
                                       std::declval<const Lease&>())), typename Invocation::ItemWitnessResult>));
    }
}

TEST(NiuManagedInvocationContractTest, ItemWitnessCanOnlyComeFromOriginalSdkAllocationAndObserver) {
    check_item_witness_owner_contract<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
concept exposes_item_witness_poll = requires(
    const Invocation& invocation, const typename Invocation::ItemWitnessLease& lease) {
    typename Invocation::ItemWitnessStatus;
    typename Invocation::ItemWitnessResult;
    invocation.poll_item(lease);
};

template <class Invocation>
void check_item_witness_poll_contract() {
    if constexpr (!exposes_item_witness_poll<Invocation>) {
        ADD_FAILURE() << "Managed invocation cannot distinguish pending item progress from terminal failure";
    } else {
        using Lease = typename Invocation::ItemWitnessLease;
        using Observation = typename Invocation::ItemWitnessObservation;
        using Status = typename Invocation::ItemWitnessStatus;
        using Result = typename Invocation::ItemWitnessResult;
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Invocation&>().poll_item(
                                       std::declval<const Lease&>())), Result>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Result&>().status), Status>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Result&>().observation), std::optional<Observation>>));
        EXPECT_NE(Status::Pending, Status::Complete);
        EXPECT_NE(Status::Pending, Status::Rejected);
        EXPECT_NE(Status::Pending, Status::Invalidated);
        EXPECT_NE(Status::Pending, Status::IoFailure);
    }
}

TEST(NiuManagedInvocationContractTest, ItemWitnessPollSeparatesPendingFromTerminalFailure) {
    check_item_witness_poll_contract<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
concept exposes_item_acknowledgement_owner = requires(
    const Invocation& invocation, const typename Invocation::ItemWitnessObservation& observation) {
    typename Invocation::ItemAcknowledgementStatus;
    invocation.acknowledge_item(observation);
};

template <class Invocation, class Candidate>
concept accepts_item_acknowledgement = requires(const Invocation& invocation, const Candidate& candidate) {
    invocation.acknowledge_item(candidate);
};

template <class Invocation>
void check_item_acknowledgement_owner_contract() {
    if constexpr (!exposes_item_acknowledgement_owner<Invocation>) {
        ADD_FAILURE() << "Managed invocation lacks an original-owner opaque item acknowledgement receiver";
    } else {
        using Observation = typename Invocation::ItemWitnessObservation;
        using Status = typename Invocation::ItemAcknowledgementStatus;
        EXPECT_FALSE(std::is_default_constructible_v<Observation>);
        EXPECT_FALSE(std::is_aggregate_v<Observation>);
        EXPECT_FALSE((std::is_constructible_v<Observation, tt_niu_item_witness_receipt>));
        EXPECT_FALSE((std::is_constructible_v<Observation, tt_niu_item_witness_acknowledgement>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Invocation&>().acknowledge_item(
                                       std::declval<const Observation&>())), Status>));
        EXPECT_FALSE((accepts_item_acknowledgement<Invocation, tt_niu_item_witness_receipt>));
        EXPECT_FALSE((accepts_item_acknowledgement<Invocation, tt_niu_item_witness_acknowledgement>));
        EXPECT_FALSE((accepts_item_acknowledgement<Invocation, tt_niu_item_witness_request>));
        EXPECT_FALSE((accepts_item_acknowledgement<Invocation, bool>));
        EXPECT_NE(Status::Acknowledged, Status::Pending);
        EXPECT_NE(Status::Acknowledged, Status::Invalidated);
        EXPECT_NE(Status::Acknowledged, Status::Rejected);
        EXPECT_NE(Status::Acknowledged, Status::IoFailure);
    }
}

TEST(NiuManagedInvocationContractTest, ItemAcknowledgementRequiresOriginalOpaqueObservation) {
    check_item_acknowledgement_owner_contract<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
void check_item_series_terminal_contract() {
    if constexpr (requires(const typename Invocation::ItemWitnessResult& result) {
                      typename Invocation::ItemSeriesObservation;
                      Invocation::ItemWitnessStatus::NotExecuted;
                      Invocation::ItemWitnessStatus::Finished;
                      result.series;
                  }) {
        using Series = typename Invocation::ItemSeriesObservation;
        using Round = typename Invocation::ItemWitnessObservation;
        using Status = typename Invocation::ItemWitnessStatus;
        using Result = typename Invocation::ItemWitnessResult;
        EXPECT_FALSE(std::is_default_constructible_v<Series>);
        EXPECT_FALSE(std::is_aggregate_v<Series>);
        EXPECT_FALSE((std::is_constructible_v<Series, uint64_t>));
        EXPECT_FALSE((std::is_constructible_v<Series, tt_niu_item_witness_receipt>));
        EXPECT_FALSE((std::is_constructible_v<Series, Round>));
        EXPECT_FALSE((std::is_convertible_v<Series, Round>));
        EXPECT_FALSE((accepts_item_acknowledgement<Invocation, Series>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Result&>().series), std::optional<Series>>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Series&>().final_count()), uint64_t>));
        EXPECT_TRUE(
            (std::is_same_v<decltype(std::declval<const Series&>().request()), const tt_niu_item_witness_request&>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Series&>().niu()), detail::NiuKey>));
        EXPECT_NE(Status::NotExecuted, Status::Pending);
        EXPECT_NE(Status::NotExecuted, Status::Complete);
        EXPECT_NE(Status::Finished, Status::Complete);
        EXPECT_NE(Status::Finished, Status::NotExecuted);
        const Result pending{Status::Pending, std::nullopt};
        EXPECT_FALSE(pending.observation);
        EXPECT_FALSE(pending.series) << "No item or source End may be fabricated by a status-only result";
    } else {
        ADD_FAILURE() << "Managed invocation loses source-series End or aliases it to item completion";
    }
}

TEST(NiuManagedInvocationContractTest, SeriesEndIsAnOriginalOwnedObservationDistinctFromItemCompletion) {
    check_item_series_terminal_contract<detail::ProgramExecution::ManagedInvocation>();
}

template <class Status>
concept exposes_retired_resource_status = requires { Status::Retired; };

template <class Invocation>
void check_resource_retirement_contract() {
    if constexpr (requires {
                      typename Invocation::ResourceRetirementReception;
                      typename Invocation::ResourceRetirementReception::Status;
                  }) {
        using Status = typename Invocation::ResourceRetirementReception::Status;
        EXPECT_FALSE(exposes_retired_resource_status<Status>);
        EXPECT_FALSE((std::is_convertible_v<Status, bool>));
        EXPECT_NE(Status::Pending, Status::Ready);
        EXPECT_NE(Status::Rejected, Status::Ready);
        EXPECT_NE(Status::Invalidated, Status::Ready);
    } else {
        ADD_FAILURE() << "Managed invocation has no read-only native resource retirement prerequisites";
    }
}

TEST(NiuManagedInvocationContractTest, ResourceRetirementReceptionCannotPublishNativeResourceTerminal) {
    check_resource_retirement_contract<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
concept exposes_native_resource_retirement = requires(const Invocation& invocation) {
    invocation.retire_native_resources();
};

template <class Invocation>
concept accepts_native_retirement_claim = requires(const Invocation& invocation) {
    invocation.retire_native_resources(true);
};

template <class Invocation, class Argument>
concept accepts_native_retirement_argument = requires(const Invocation& invocation, Argument argument) {
    invocation.retire_native_resources(argument);
};

template <class Invocation>
concept exposes_native_retirement_status = requires {
    typename Invocation::NativeResourceRetirementStatus;
};

template <class Invocation>
concept accepts_native_retirement_observation = requires(
    const Invocation& invocation,
    const typename Invocation::ItemWitnessObservation& item,
    const typename Invocation::ItemSeriesObservation& series) {
    invocation.retire_native_resources(item);
    invocation.retire_native_resources(series);
};

template <class Invocation>
void check_native_resource_retirement_contract() {
    if constexpr (!exposes_native_resource_retirement<Invocation> ||
                  !exposes_native_retirement_status<Invocation>) {
        ADD_FAILURE() << "Managed invocation has no normal native-resource retirement receiver";
    } else {
        using ExpectedStatus = typename Invocation::NativeResourceRetirementStatus;
        using Status = decltype(std::declval<Invocation&>().retire_native_resources());
        // Retirement is an original-owner action, not caller-supplied proof.
        // A bool cannot distinguish pending, invalidated, and completed work.
        EXPECT_TRUE((std::is_same_v<Status, ExpectedStatus>));
        EXPECT_TRUE(std::is_enum_v<Status>);
        EXPECT_FALSE((std::is_same_v<Status, bool>));
        EXPECT_FALSE((std::is_convertible_v<Status, bool>));
        EXPECT_NE(Status::Pending, Status::Retired);
        EXPECT_NE(Status::Rejected, Status::Retired);
        EXPECT_NE(Status::Invalidated, Status::Retired);
        EXPECT_FALSE(accepts_native_retirement_claim<Invocation>);
        EXPECT_FALSE(accepts_native_retirement_observation<Invocation>);
        EXPECT_FALSE((accepts_native_retirement_argument<Invocation, uint64_t>));
        EXPECT_FALSE((accepts_native_retirement_argument<Invocation, NiuAdmission::Token>));
        EXPECT_FALSE((accepts_native_retirement_argument<Invocation, NiuAdmission::Boots>));
    }
}

TEST(NiuManagedInvocationContractTest, NativeResourceRetirementIsTypedAndHasNoCallerProofInput) {
    check_native_resource_retirement_contract<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
concept exposes_native_backing_terminal = requires {
    typename Invocation::NativeBackingTerminal;
};

TEST(NiuManagedInvocationContractTest, NativeBackingTerminalCannotBeMintedFromItemOrEndEvidence) {
    // The sealed terminal is intentionally private to ProgramExecution. Its
    // public consumer is the no-argument typed retirement method above; item
    // completion and source End observations cannot be passed as a substitute.
    EXPECT_FALSE((exposes_native_backing_terminal<detail::ProgramExecution::ManagedInvocation>));
    EXPECT_FALSE((exposes_native_backing_terminal<detail::ProgramExecution>));
}

template <class Admission>
concept exposes_clean_terminal = requires { typename Admission::CleanTerminal; };

TEST(NiuManagedInvocationContractTest, NativeCleanTerminalCannotBeMintedFromPublicLedgerOrToken) {
    EXPECT_FALSE((exposes_clean_terminal<NiuAdmission>));
}

template <class Invocation>
concept exposes_resource_retirement_reception = requires(
    const detail::ProgramPreparation& preparation,
    std::span<const detail::NiuHandoffReceiver::ItemReception* const> series) {
    typename Invocation::ResourceRetirementReception;
    typename Invocation::ResourceRetirementReception::Status;
    typename Invocation::ResourceRetirementReception::Identity;
    typename Invocation::ResourceRetirementReception::Inventory;
    Invocation::ResourceRetirementReception::receive(
        Invocation::ResourceRetirementReception::Identity::Current,
        preparation,
        series,
        Invocation::ResourceRetirementReception::Inventory::RequireSeries);
};

// Bytes exercise the actual SDK item decoder and ACK transport/readback. This
// fixture cannot create a firmware boot, a managed invocation, a live Device
// epoch, or resource-release authority. Ready below is reception only.
struct ResourceRetirementMailbox {
    using Receiver = detail::NiuHandoffReceiver;
    using Reception = Receiver::ItemReception;
    Receiver::ItemWitnessRegion region{};
    const Receiver::ItemWitnessRequest original;

    explicit ResourceRetirementMailbox(uint64_t item = 11) :
        original{TT_NIU_ITEM_WITNESS_VERSION, 7, 3, 5, item, 13, 1, 2, 1, 15, 2, 2, 0} {
        region.request = region.receipt.request = original;
    }
    detail::NiuHandoffIoStatus read(uint32_t offset, std::span<std::byte> bytes) const {
        if (offset > sizeof(region) || bytes.size() > sizeof(region) - offset) {
            return detail::NiuHandoffIoStatus::Failed;
        }
        std::memcpy(bytes.data(), reinterpret_cast<const std::byte*>(&region) + offset, bytes.size());
        return detail::NiuHandoffIoStatus::Complete;
    }
    detail::NiuItemWitnessReadResult observe() const {
        return Receiver::read_item([&](uint32_t offset, std::span<std::byte> bytes) { return read(offset, bytes); });
    }
    void closed() {
        region.receipt = {};
        region.receipt.request = original;
        region.receipt.publish_sequence = 8;
        region.receipt.state = TT_NIU_ITEM_WITNESS_CLOSED;
        region.receipt.item.issued_occurrence = region.receipt.item.closed_occurrence = 1;
    }
    void end(uint64_t count) {
        region.receipt = {};
        region.receipt.request = original;
        region.receipt.publish_sequence = count ? 10 : 4;
        region.receipt.state = TT_NIU_ITEM_WITNESS_SERIES_END;
        region.receipt.series.final_count = count;
        region.receipt.series.closed_sequence = count ? 8 : 0;
        region.receipt.series.acknowledgement_sequence = count ? 2 : 0;
    }
    bool acknowledge(Reception& reception) {
        const auto ack = reception.acknowledgement();
        if (!ack) {
            return false;
        }
        const auto status = Receiver::write_item_acknowledgement(
            [&](uint32_t offset, std::span<const std::byte> bytes) {
                if (offset > sizeof(region) || bytes.size() > sizeof(region) - offset) {
                    return detail::NiuHandoffIoStatus::Failed;
                }
                std::memcpy(reinterpret_cast<std::byte*>(&region) + offset, bytes.data(), bytes.size());
                return detail::NiuHandoffIoStatus::Complete;
            },
            [&](uint32_t offset, std::span<std::byte> bytes) { return read(offset, bytes); },
            *ack);
        return status == detail::NiuHandoffWriteStatus::Published && reception.acknowledge(*ack);
    }
};

template <class Invocation>
void check_resource_retirement_inventory() {
    if constexpr (!exposes_resource_retirement_reception<Invocation>) {
        ADD_FAILURE() << "Native resource retirement has no actual SDK reception seam";
    } else {
        using Receiver = typename Invocation::ResourceRetirementReception;
        using Status = typename Receiver::Status;
        using Identity = typename Receiver::Identity;
        using Inventory = typename Receiver::Inventory;
        using Reception = detail::NiuHandoffReceiver::ItemReception;
        using Issuer = typename Reception::IssuerState;
        ResourceRetirementMailbox mailbox;
        Reception reception(mailbox.original);
        mailbox.end(0);
        ASSERT_EQ(
            reception.receive(Issuer::Stopped, Issuer::Stopped, mailbox.observe()), Reception::Status::NotExecuted);
        detail::ProgramPreparation preparation;
        const std::array<const Reception*, 1> null_series{nullptr};
        const std::array<const Reception*, 2> duplicated{&reception, &reception};
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, {}, Inventory::RequireSeries), Status::Rejected);
        // Selector cleaning already supports invocations with no registered
        // source series. This profile waives only the nonempty obligation.
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, {}, Inventory::AllowEmpty), Status::Ready);
        ASSERT_TRUE(preparation.acquire());
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, {}, Inventory::AllowEmpty), Status::Pending);
        EXPECT_TRUE(preparation.owned());
        preparation.release();
        EXPECT_EQ(
            Receiver::receive(Identity::Invalidated, preparation, {}, Inventory::AllowEmpty), Status::Invalidated);
        EXPECT_EQ(
            Receiver::receive(Identity::Current, preparation, null_series, Inventory::RequireSeries), Status::Rejected);
        EXPECT_EQ(
            Receiver::receive(Identity::Current, preparation, null_series, Inventory::AllowEmpty), Status::Rejected);
        EXPECT_EQ(
            Receiver::receive(Identity::Current, preparation, duplicated, Inventory::RequireSeries), Status::Rejected);
        EXPECT_EQ(
            Receiver::receive(Identity::Current, preparation, duplicated, Inventory::AllowEmpty), Status::Rejected);
        EXPECT_FALSE(preparation.occupied());
        EXPECT_FALSE(preparation.cancelled());
        ASSERT_TRUE(reception.terminal());
        EXPECT_EQ(reception.terminal()->final_count(), 0u);
        EXPECT_FALSE(reception.accepted());
        EXPECT_EQ(reception.closed_prefix(), 0u);
        EXPECT_EQ(reception.acknowledged_prefix(), 0u);
    }
}

TEST(NiuManagedInvocationContractTest, ResourceRetirementRejectsEmptyNullAndDuplicateSeriesWithoutMutation) {
    check_resource_retirement_inventory<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
void check_resource_retirement_requires_end() {
    if constexpr (!exposes_resource_retirement_reception<Invocation>) {
        ADD_FAILURE() << "Native resource retirement has no actual SDK reception seam";
    } else {
        using Receiver = typename Invocation::ResourceRetirementReception;
        using Status = typename Receiver::Status;
        using Identity = typename Receiver::Identity;
        using Inventory = typename Receiver::Inventory;
        using Reception = detail::NiuHandoffReceiver::ItemReception;
        using Issuer = typename Reception::IssuerState;
        ResourceRetirementMailbox mailbox;
        Reception reception(mailbox.original);
        const std::array<const Reception*, 1> series{&reception};
        detail::ProgramPreparation preparation;
        mailbox.closed();
        ASSERT_EQ(reception.receive(Issuer::Issued, Issuer::Issued, mailbox.observe()), Reception::Status::Complete);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Pending);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Pending);
        ASSERT_TRUE(reception.accepted());
        EXPECT_EQ(reception.closed_prefix(), 1u);
        EXPECT_EQ(reception.acknowledged_prefix(), 0u);
        ASSERT_TRUE(mailbox.acknowledge(reception));
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Pending);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Pending);
        EXPECT_FALSE(reception.accepted());
        EXPECT_FALSE(reception.terminal());
        EXPECT_EQ(reception.closed_prefix(), 1u);
        EXPECT_EQ(reception.acknowledged_prefix(), 1u);
        EXPECT_FALSE(preparation.occupied());
        EXPECT_FALSE(preparation.cancelled());
        mailbox.end(1);
        ASSERT_EQ(reception.receive(Issuer::Stopped, Issuer::Stopped, mailbox.observe()), Reception::Status::Finished);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Ready);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Ready);
    }
}

TEST(NiuManagedInvocationContractTest, ResourceRetirementCannotReplaceSourceEndWithClosedAndAcknowledgement) {
    check_resource_retirement_requires_end<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
void check_resource_retirement_requires_all_series() {
    if constexpr (!exposes_resource_retirement_reception<Invocation>) {
        ADD_FAILURE() << "Native resource retirement has no actual SDK reception seam";
    } else {
        using Receiver = typename Invocation::ResourceRetirementReception;
        using Status = typename Receiver::Status;
        using Identity = typename Receiver::Identity;
        using Inventory = typename Receiver::Inventory;
        using Reception = detail::NiuHandoffReceiver::ItemReception;
        using Issuer = typename Reception::IssuerState;
        ResourceRetirementMailbox first(11), second(12);
        Reception first_reception(first.original), second_reception(second.original);
        const std::array<const Reception*, 2> series{&first_reception, &second_reception};
        detail::ProgramPreparation preparation;
        first.end(0);
        ASSERT_EQ(
            first_reception.receive(Issuer::Stopped, Issuer::Stopped, first.observe()), Reception::Status::NotExecuted);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Pending);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Pending);
        second.end(0);
        ASSERT_EQ(
            second_reception.receive(Issuer::Issued, Issuer::Stopped, second.observe()), Reception::Status::Pending);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Pending);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Pending);
        EXPECT_FALSE(second_reception.terminal());
        ASSERT_TRUE(first_reception.terminal());
        EXPECT_FALSE(preparation.occupied());
        ASSERT_EQ(
            second_reception.receive(Issuer::Stopped, Issuer::Stopped, second.observe()),
            Reception::Status::NotExecuted);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Ready);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Ready);
        EXPECT_EQ(first_reception.terminal()->final_count(), 0u);
        EXPECT_EQ(second_reception.terminal()->final_count(), 0u);
    }
}

TEST(NiuManagedInvocationContractTest, ResourceRetirementRequiresFreshStoppedEndForEveryRegisteredSeries) {
    check_resource_retirement_requires_all_series<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
void check_resource_retirement_preparation() {
    if constexpr (!exposes_resource_retirement_reception<Invocation>) {
        ADD_FAILURE() << "Native resource retirement has no actual SDK reception seam";
    } else {
        using Receiver = typename Invocation::ResourceRetirementReception;
        using Status = typename Receiver::Status;
        using Identity = typename Receiver::Identity;
        using Inventory = typename Receiver::Inventory;
        using Reception = detail::NiuHandoffReceiver::ItemReception;
        using Issuer = typename Reception::IssuerState;
        ResourceRetirementMailbox mailbox;
        Reception reception(mailbox.original);
        mailbox.end(0);
        ASSERT_EQ(
            reception.receive(Issuer::Stopped, Issuer::Stopped, mailbox.observe()), Reception::Status::NotExecuted);
        const std::array<const Reception*, 1> series{&reception};
        detail::ProgramPreparation preparation;
        ASSERT_TRUE(preparation.acquire());
        ASSERT_TRUE(preparation.acquire());
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Pending);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Pending);
        EXPECT_TRUE(preparation.owned());
        EXPECT_FALSE(preparation.cancelled());
        preparation.release();
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Pending);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Pending);
        EXPECT_TRUE(preparation.owned());
        preparation.release();
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Ready);
        EXPECT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Ready);
        EXPECT_FALSE(preparation.occupied());
        ASSERT_TRUE(reception.terminal());
        EXPECT_EQ(reception.terminal()->final_count(), 0u);
        preparation.cancel();
        EXPECT_EQ(
            Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Invalidated);
        EXPECT_EQ(
            Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Invalidated);
        EXPECT_TRUE(preparation.ready_to_cancel());
    }
}

TEST(NiuManagedInvocationContractTest, ResourceRetirementDefersUntilLastPreparationBorrowWithoutCancellingIt) {
    check_resource_retirement_preparation<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
void check_resource_retirement_identity_revalidation() {
    if constexpr (!exposes_resource_retirement_reception<Invocation>) {
        ADD_FAILURE() << "Native resource retirement has no actual SDK reception seam";
    } else {
        using Receiver = typename Invocation::ResourceRetirementReception;
        using Status = typename Receiver::Status;
        using Identity = typename Receiver::Identity;
        using Inventory = typename Receiver::Inventory;
        using Reception = detail::NiuHandoffReceiver::ItemReception;
        using Issuer = typename Reception::IssuerState;
        ResourceRetirementMailbox mailbox;
        Reception reception(mailbox.original);
        mailbox.end(0);
        ASSERT_EQ(
            reception.receive(Issuer::Stopped, Issuer::Stopped, mailbox.observe()), Reception::Status::NotExecuted);
        const std::array<const Reception*, 1> series{&reception};
        detail::ProgramPreparation preparation;
        ASSERT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::RequireSeries), Status::Ready);
        ASSERT_EQ(Receiver::receive(Identity::Current, preparation, series, Inventory::AllowEmpty), Status::Ready);
        // The actual invocation must freshly derive this input from original
        // owner/boot/epoch validation. Cached End cannot overrule its failure;
        // these CPU observations do not prove a real boot or native release.
        EXPECT_EQ(
            Receiver::receive(Identity::Invalidated, preparation, series, Inventory::RequireSeries),
            Status::Invalidated);
        EXPECT_EQ(
            Receiver::receive(Identity::Invalidated, preparation, series, Inventory::AllowEmpty), Status::Invalidated);
        EXPECT_FALSE(preparation.occupied());
        EXPECT_FALSE(preparation.cancelled());
        ASSERT_TRUE(reception.terminal());
        EXPECT_EQ(reception.terminal()->final_count(), 0u);
        EXPECT_EQ(reception.closed_prefix(), 0u);
        EXPECT_EQ(reception.acknowledged_prefix(), 0u);
    }
}

TEST(NiuManagedInvocationContractTest, ResourceRetirementReceptionRejectsInvalidatedIdentityDespiteCachedEnd) {
    check_resource_retirement_identity_revalidation<detail::ProgramExecution::ManagedInvocation>();
}

template <class Invocation>
concept exposes_invocation_selector_sublease = requires(const Invocation& invocation, const detail::NiuKey& key) {
    invocation.acquire_selector(key);
};

template <class Allocation>
void check_selector_sublease_contract() {
    EXPECT_TRUE(exposes_selector_sublease<Allocation>);
    if constexpr (exposes_selector_sublease<Allocation>) {
        using Lease = typename decltype(std::declval<const Allocation&>().acquire_selector(
            std::declval<const detail::NiuKey&>()))::value_type;
        EXPECT_FALSE(std::is_copy_constructible_v<Lease>);
        EXPECT_TRUE(std::is_move_constructible_v<Lease>);
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Lease&>().niu()), detail::NiuKey>));
        EXPECT_TRUE((std::is_same_v<decltype(std::declval<const Lease&>().selector()), uint8_t>));
    }
}

TEST(NiuManagedInvocationContractTest, ManagedInvocationIsTheOnlyPublicSelectorLeaseOwner) {
    // A retained allocation is an immutable inspection view. Only the live
    // invocation may mint a selector, after checking Reserved, cancellation,
    // the admission token, and the original firmware boot. An Allocation copy
    // must not bypass those checks after issue or retirement.
    EXPECT_FALSE(exposes_selector_sublease<NiuAdmission::Allocation>);
    check_selector_sublease_contract<detail::ProgramExecution::ManagedInvocation>();
    EXPECT_TRUE(exposes_invocation_selector_sublease<detail::ProgramExecution::ManagedInvocation>);
}

TEST(NiuManagedInvocationContractTest, PreparationHasOneHostOwnerAndSupportsNestedBorrowing) {
    detail::ProgramPreparation preparation;
    ASSERT_TRUE(preparation.acquire());
    ASSERT_TRUE(preparation.acquire());
    EXPECT_TRUE(preparation.owned());
    auto competing_acquire = [&] {
        bool acquired = false;
        std::thread contender([&] {
            acquired = preparation.acquire();
            if (acquired) preparation.release();
        });
        contender.join();
        return acquired;
    };
    EXPECT_FALSE(competing_acquire());
    EXPECT_TRUE(preparation.owned());
    preparation.release();
    EXPECT_FALSE(competing_acquire());
    preparation.release();
    EXPECT_FALSE(preparation.occupied());
    EXPECT_TRUE(competing_acquire());
    EXPECT_FALSE(preparation.occupied());
}

TEST(NiuManagedInvocationContractTest, PreparationCancellationWaitsForLastBorrow) {
    detail::ProgramPreparation preparation;
    ASSERT_TRUE(preparation.acquire());
    ASSERT_TRUE(preparation.acquire());
    preparation.cancel();
    EXPECT_TRUE(preparation.cancelled());
    EXPECT_FALSE(preparation.ready_to_cancel());
    EXPECT_FALSE(preparation.acquire());
    preparation.release();
    EXPECT_FALSE(preparation.ready_to_cancel());
    preparation.release();
    EXPECT_TRUE(preparation.ready_to_cancel());
    EXPECT_FALSE(preparation.acquire());
}

TEST(NiuManagedInvocationContractTest, HandoffCorrelationIdentitiesNeverWrapOrRepeat) {
    using experimental::native_detail::next_handoff_identity;
    std::atomic<uint64_t> next{1};
    EXPECT_EQ(next_handoff_identity(next), 1u);
    EXPECT_EQ(next_handoff_identity(next), 2u);
    next.store(std::numeric_limits<uint64_t>::max() - 1);
    EXPECT_EQ(next_handoff_identity(next), std::numeric_limits<uint64_t>::max() - 1);
    EXPECT_THROW((void)next_handoff_identity(next), std::overflow_error);
    EXPECT_THROW((void)next_handoff_identity(next), std::overflow_error);
    EXPECT_EQ(next.load(), std::numeric_limits<uint64_t>::max());
    next.store(0);
    EXPECT_THROW((void)next_handoff_identity(next), std::overflow_error);
    EXPECT_FALSE(std::is_default_constructible_v<experimental::native_detail::LoadedFirmware>);
    EXPECT_FALSE(std::is_copy_constructible_v<experimental::native_detail::LoadedFirmware>);
}

TEST(NiuManagedInvocationContractTest, ConcurrentHandoffCorrelationIdentitiesStayDistinct) {
    std::atomic<uint64_t> next{1};
    std::array<uint64_t, 32> identities{};
    std::vector<std::thread> threads;
    for (auto& identity : identities)
        threads.emplace_back([&next, &identity] {
            identity = experimental::native_detail::next_handoff_identity(next);
        });
    for (auto& thread : threads) thread.join();
    std::sort(identities.begin(), identities.end());
    for (size_t index = 0; index != identities.size(); ++index) EXPECT_EQ(identities[index], index + 1);
}

template <class Execution, class... Inputs>
void expect_unbooted_managed_rejection(Inputs&&... inputs) {
    if constexpr (requires { Execution::acquire_managed(std::forward<Inputs>(inputs)...); }) {
        try {
            auto invocation = Execution::acquire_managed(std::forward<Inputs>(inputs)...);
            FAIL() << "Managed invocation must require a successful actual SDK firmware boot";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string(error.what()).find("boot"), std::string::npos) << error.what();
        }
    } else {
        ADD_FAILURE() << "SDK has no token-bound managed invocation entrypoint";
    }
}

void expect_handoff_rejection(detail::ProgramExecution& execution) {
    const auto before = unexpected_handoff_reads;
    EXPECT_THROW(execution.observe_handoff(), std::runtime_error);
    EXPECT_EQ(unexpected_handoff_reads, before);
}

template <class Execution>
void expect_ordered_managed_rejection(
    distributed::MeshDevice& mesh,
    std::span<distributed::MeshWorkload* const> workloads,
    std::string_view expected_error) {
    if constexpr (requires { Execution::acquire_managed(mesh, workloads); }) {
        try {
            auto invocation = Execution::acquire_managed(mesh, workloads);
            FAIL() << "Managed ordered invocation must reject before publishing any member";
        } catch (const std::runtime_error& error) {
            const std::string diagnostic = error.what();
            EXPECT_NE(diagnostic.find(expected_error), std::string::npos) << diagnostic;
            if (expected_error != "boot") {
                EXPECT_EQ(diagnostic.find("boot"), std::string::npos)
                    << "Every workload must be structurally checked before looking up any firmware boot: "
                    << diagnostic;
            }
        }
    } else {
        ADD_FAILURE() << "SDK has no managed invocation entrypoint for an ordered workload collection";
    }
}

// Exercise the real SDK managers and SOC mapping. Minimal context/device setup
// stops before firmware compilation or launch and cannot publish LoadedFirmware.
class NiuInfrastructureTest : public ::testing::Test {
protected:
    void SetUp() override {
        MetalEnvDescriptor descriptor{.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)};
        descriptor.set_device_profiler_mode(DeviceProfilerMode::Disabled);
        environment = std::make_unique<MetalEnv>(std::move(descriptor));
        context_id = MetalContext::create_instance(*environment);
        context = &MetalContext::instance(*context_id);
        context->rtoptions().set_fast_dispatch(true);
        context->initialize(dispatch_config, 1, {}, DEFAULT_WORKER_L1_SIZE, true);
        const auto& cluster = MetalEnvAccessor(*environment).impl().get_cluster();
        ASSERT_EQ(cluster.get_target_device_type(), tt::TargetDevice::Mock);
        ASSERT_EQ(cluster.all_chip_ids().size(), 1u);
        chip = *cluster.all_chip_ids().begin();
        device = std::make_unique<Device>(
            environment.get(), context, chip, 1, 0, 0, ttsl::Span<const std::uint32_t>{}, true);
        ASSERT_FALSE(context->native_firmware(chip));
        free_cores = dispatch().get_available_dispatch_cores(chip);
        ASSERT_GE(free_cores.size(), 2u);
    }

    void TearDown() override {
        device.reset();
        if (context_id) {
            MetalContext::destroy_instance(false, *context_id);
        }
        environment.reset();
    }

    dispatch_core_manager& dispatch() { return context->get_dispatch_core_manager(); }
    internal::ServiceCoreManager& services() { return context->get_service_core_manager(); }

    void quarantine(CoreCoord logical_core, detail::NiuNoc noc = detail::NiuNoc::Noc0) {
        const auto& cluster = MetalEnvAccessor(*environment).impl().get_cluster();
        const auto physical = cluster.get_soc_desc(chip).get_physical_tensix_core_from_logical(logical_core);
        const std::array keys{detail::NiuKey{chip, physical, noc}};
        std::string error;
        auto token = context->niu_admission().reserve_ordinary(keys, error);
        ASSERT_TRUE(token) << error;
        ASSERT_TRUE(context->niu_admission().quarantine(*token, error)) << error;
    }

    template <typename Action>
    void expect_quarantined_program_rejection(Action&& action) {
        const CoreCoord worker{0, 0};
        ASSERT_NO_FATAL_FAILURE(quarantine(worker, detail::NiuNoc::Noc1));
        Program program;
        CreateKernelFromString(
            program,
            "void kernel_main() {}",
            worker,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0});
        ASSERT_FALSE(program.impl().is_compiled());
        ASSERT_FALSE(program.impl().is_finalized());
        try {
            action(program);
            FAIL() << "Quarantined physical NIU must reject before Program preparation or device configuration";
        } catch (const std::runtime_error& error) {
            const std::string diagnostic = error.what();
            EXPECT_NE(diagnostic.find("NIU"), std::string::npos) << diagnostic;
            EXPECT_NE(diagnostic.find("quarantin"), std::string::npos) << diagnostic;
        }
        EXPECT_FALSE(program.impl().is_compiled());
        EXPECT_FALSE(program.impl().is_finalized());
        EXPECT_FALSE(context->native_firmware(chip));
    }

    Program worker_program(CoreCoord core = {0, 0}) {
        Program program(std::make_shared<detail::ProgramImpl>(*context_id));
        EXPECT_EQ(program.impl().get_context_id(), *context_id);
        CreateKernelFromString(program, "void kernel_main() {}", core,
                               DataMovementConfig{.processor = DataMovementProcessor::RISCV_0});
        return program;
    }

    void open_device() {
        ASSERT_TRUE(device->initialize(1, 0, 0, DEFAULT_WORKER_L1_SIZE, {}, false));
        ASSERT_TRUE(device->is_initialized());
        ASSERT_FALSE(context->native_firmware(chip));
    }

    const DispatchCoreConfig dispatch_config{DispatchCoreType::WORKER, DispatchCoreAxis::COL};
    std::unique_ptr<MetalEnv> environment;
    std::optional<ContextId> context_id;
    MetalContext* context = nullptr;
    std::unique_ptr<Device> device;
    ChipId chip = -1;
    std::vector<CoreCoord> free_cores;
};

TEST_F(NiuInfrastructureTest, QuarantinedProgramRejectsLaunchBeforeCompilation) {
    expect_quarantined_program_rejection(
        [&](Program& program) { slow_dispatch::LaunchProgramAsync(*device, program, true); });
}

TEST_F(NiuInfrastructureTest, ManagedDirectInvocationRequiresActualBootBeforePreparation) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    auto program = worker_program();
    const std::array<IDevice*, 1> devices{device.get()};
    expect_unbooted_managed_rejection<detail::ProgramExecution>(program, std::span<IDevice* const>(devices));
    // A rejected acquisition must not publish a stale Program binding or keep
    // any ordinary/full-NIU ownership behind.
    EXPECT_NO_THROW(detail::ProgramExecution::reserve(program, devices));
    expect_unbooted_managed_rejection<detail::ProgramExecution>(program, std::span<IDevice* const>(devices));
    EXPECT_FALSE(program.impl().is_compiled());
    EXPECT_FALSE(program.impl().is_finalized());
    EXPECT_FALSE(context->native_firmware(chip));
}

TEST_F(NiuInfrastructureTest, ManagedReloadWithoutOwnedStageJournalRejectsBeforeBootOrIo) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    auto program = worker_program();
    program.impl().set_reload_table(0x10000, CoreRangeSet(CoreRange({0, 0}, {0, 0})));
    const std::array<IDevice*, 1> devices{device.get()};
    try {
        auto invocation = detail::ProgramExecution::acquire_managed(program, devices);
        FAIL() << "Unjournaled reload must reject before admission";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("reload"), std::string::npos) << error.what();
    }
    EXPECT_FALSE(program.impl().is_compiled());
    EXPECT_FALSE(program.impl().is_finalized());
    EXPECT_FALSE(context->native_firmware(chip));
}

TEST_F(NiuInfrastructureTest, OrdinaryExecutionRejectsHandoffObservationBeforeMailboxIo) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    auto program = worker_program();
    auto execution = detail::ProgramExecution::reserve(program, std::array<IDevice*, 1>{device.get()});
    ASSERT_TRUE(execution);
    expect_handoff_rejection(*execution);
    EXPECT_FALSE(context->native_firmware(chip));
    EXPECT_FALSE(program.impl().is_compiled());
}

TEST_F(NiuInfrastructureTest, ClosedDeviceExecutionRejectsHandoffObservationBeforeMailboxIo) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    auto program = worker_program();
    auto execution = detail::ProgramExecution::reserve(program, std::array<IDevice*, 1>{device.get()});
    ASSERT_TRUE(execution);
    ASSERT_TRUE(device->close());
    expect_handoff_rejection(*execution);
    EXPECT_FALSE(context->native_firmware(chip));
}

TEST_F(NiuInfrastructureTest, ExpiredContextExecutionRejectsHandoffObservationBeforeMailboxIo) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    std::shared_ptr<detail::ProgramExecution> execution;
    {
        auto program = worker_program();
        execution = detail::ProgramExecution::reserve(program, std::array<IDevice*, 1>{device.get()});
    }
    device.reset();
    MetalContext::destroy_instance(false, *context_id);
    context_id.reset();
    environment.reset();
    expect_handoff_rejection(*execution);
    EXPECT_NO_THROW(execution.reset());
}

TEST_F(NiuInfrastructureTest, QuarantinedProgramRejectsConfigureOnlyBeforeCompilation) {
    expect_quarantined_program_rejection(
        [&](Program& program) { experimental::ConfigureProgramWithoutLaunch(device.get(), program); });
}

TEST_F(NiuInfrastructureTest, QuarantinedProgramRejectsDirectDispatchBeforePreparedProgramChecks) {
    expect_quarantined_program_rejection(
        [&](Program& program) { experimental::DispatchCompiledProgramToDevice(device.get(), program); });
}

TEST_F(NiuInfrastructureTest, QuarantinedProgramRejectsDeviceConfigurationBeforeAllocation) {
    expect_quarantined_program_rejection(
        [&](Program& program) { detail::ConfigureDeviceWithProgram(device.get(), program, true); });
}

TEST_F(NiuInfrastructureTest, QuarantinedProgramRejectsRuntimeArgumentsBeforeDeviceWrites) {
    expect_quarantined_program_rejection(
        [&](Program& program) { detail::WriteRuntimeArgsToDevice(device.get(), program, true); });
}

TEST_F(NiuInfrastructureTest, ActualDeviceCloseRetiresOrdinaryTokensWithoutNativeBoot) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    const auto physical = context->get_cluster().get_soc_desc(chip).get_physical_tensix_core_from_logical({0, 0});
    const std::array keys{detail::NiuKey{chip, physical, detail::NiuNoc::Noc0}};
    std::string error;
    auto token = context->niu_admission().reserve_ordinary(keys, error);
    ASSERT_TRUE(token) << error;
    ASSERT_TRUE(device->close());
    EXPECT_FALSE(context->niu_admission().mark_issued(*token, error));
    EXPECT_FALSE(context->niu_admission().cancel_unissued(*token, error));
    EXPECT_FALSE(context->native_firmware(chip));
}

TEST_F(NiuInfrastructureTest, ClosedActualDeviceRejectsNewExecutionReservation) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    auto program = worker_program();
    ASSERT_TRUE(device->close());
    EXPECT_THROW(detail::ProgramExecution::reserve(program, std::array<IDevice*, 1>{device.get()}), std::runtime_error);
    EXPECT_THROW(detail::WriteRuntimeArgsToDevice(device.get(), program, true), std::runtime_error);
    EXPECT_FALSE(program.impl().is_compiled());
}

TEST_F(NiuInfrastructureTest, ExecutionReservationCanOutliveItsContextWithoutFirmware) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    std::shared_ptr<detail::ProgramExecution> execution;
    {
        auto program = worker_program();
        execution = detail::ProgramExecution::reserve(program, std::array<IDevice*, 1>{device.get()});
    }
    device.reset();
    MetalContext::destroy_instance(false, *context_id);
    context_id.reset();
    environment.reset();
    EXPECT_NO_THROW(execution.reset());
}

TEST_F(NiuInfrastructureTest, DirectPreparationFailureDoesNotPoisonEitherPhysicalNiu) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    auto program = worker_program();
    EXPECT_THROW(experimental::DispatchCompiledProgramToDevice(device.get(), program), std::runtime_error);
    const auto physical = context->get_cluster().get_soc_desc(chip).get_physical_tensix_core_from_logical({0, 0});
    const std::array keys{detail::NiuKey{chip, physical, detail::NiuNoc::Noc0},
                          detail::NiuKey{chip, physical, detail::NiuNoc::Noc1}};
    std::string error;
    auto next = context->niu_admission().reserve_ordinary(keys, error);
    ASSERT_TRUE(next) << error;
    EXPECT_TRUE(context->niu_admission().cancel_unissued(*next, error)) << error;
    EXPECT_FALSE(program.impl().is_compiled());
}

TEST_F(NiuInfrastructureTest, EthernetProgramDoesNotClaimWorkerNius) {
    ASSERT_NO_FATAL_FAILURE(open_device());
    ASSERT_NO_FATAL_FAILURE(quarantine({0, 0}, detail::NiuNoc::Noc0));
    ASSERT_NO_FATAL_FAILURE(quarantine({1, 0}, detail::NiuNoc::Noc1));
    const auto ethernet = device->get_inactive_ethernet_cores();
    ASSERT_FALSE(ethernet.empty());
    Program program;
    CreateKernelFromString(program, "void kernel_main() {}", *ethernet.begin(), EthernetConfig{.eth_mode = Eth::IDLE});
    EXPECT_NO_THROW(detail::ProgramExecution::reserve(program, std::array<IDevice*, 1>{device.get()}));
    EXPECT_FALSE(program.impl().is_compiled());
}

class NiuExecutionMeshTest : public ::testing::Test {
protected:
    void SetUp() override {
        MetalEnvDescriptor descriptor{.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 2)};
        descriptor.set_device_profiler_mode(DeviceProfilerMode::Disabled);
        environment = std::make_unique<MetalEnv>(std::move(descriptor));
        context_id = MetalContext::create_instance(*environment);
        context = &MetalContext::instance(*context_id);
        const DispatchCoreConfig dispatch_config{DispatchCoreType::WORKER, DispatchCoreAxis::COL};
        // Use the existing minimal context seam before creating actual Mesh,
        // Device and command-queue objects. Matching initialization parameters
        // preserve that context and never enter the firmware JIT/build phase.
        context->initialize(dispatch_config, 1, {}, DEFAULT_WORKER_L1_SIZE, true);
        mesh = distributed::MeshDeviceImpl::create(
            *context_id,
            distributed::MeshDeviceConfig(distributed::MeshShape{1, 2}),
            DEFAULT_L1_SMALL_SIZE,
            DEFAULT_TRACE_REGION_SIZE,
            1,
            dispatch_config,
            {},
            DEFAULT_WORKER_L1_SIZE);
        ASSERT_EQ(context->get_cluster().get_target_device_type(), tt::TargetDevice::Mock);
        ASSERT_EQ(mesh->get_devices().size(), 2u);
        for (auto* device : mesh->get_devices()) {
            ASSERT_FALSE(context->native_firmware(device->id()));
        }
    }
    void TearDown() override {
        if (mesh) {
            const auto devices = mesh->get_devices();
            // Actual-chip withdrawal tests deliberately close one member in
            // the body. Complete physical close before releasing the uniform
            // mesh facade; its state queries require matching member states.
            if (std::any_of(devices.begin(), devices.end(), [](auto* device) { return !device->is_initialized(); })) {
                for (auto* device : devices) {
                    if (device->is_initialized()) {
                        EXPECT_TRUE(device->close());
                    }
                }
            }
            mesh->close();
            mesh.reset();
        }
        if (context_id) {
            MetalContext::destroy_instance(false, *context_id);
        }
        environment.reset();
    }
    void quarantine(IDevice* device, CoreCoord logical) {
        const auto core =
            context->get_cluster().get_soc_desc(device->id()).get_physical_tensix_core_from_logical(logical);
        const std::array keys{detail::NiuKey{device->id(), core, detail::NiuNoc::Noc1}};
        std::string error;
        auto token = context->niu_admission().reserve_ordinary(keys, error);
        ASSERT_TRUE(token) << error;
        ASSERT_TRUE(context->niu_admission().quarantine(*token, error)) << error;
    }
    distributed::MeshWorkload workload() {
        Program program(std::make_shared<detail::ProgramImpl>(*context_id));
        EXPECT_EQ(program.impl().get_context_id(), *context_id);
        CreateKernelFromString(
            program,
            "void kernel_main() {}",
            CoreCoord{0, 0},
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0});
        distributed::MeshWorkload result;
        result.add_program(distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 0}), std::move(program));
        return result;
    }
    void expect_rejected_before_compile(distributed::MeshWorkload& work) {
        try {
            distributed::EnqueueMeshWorkload(mesh->mesh_command_queue(), work, false);
            FAIL() << "Quarantined FD GO recipient must reject before compilation";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string(error.what()).find("NIU"), std::string::npos) << error.what();
            EXPECT_NE(std::string(error.what()).find("quarantin"), std::string::npos) << error.what();
        }
        for (const auto& [range, program] : work.get_programs()) {
            EXPECT_FALSE(program.impl().is_compiled());
        }
    }
    void expect_ordered_rejection_before_preparation(
        std::span<distributed::MeshWorkload* const> workloads,
        std::string_view expected_error,
        std::span<distributed::MeshWorkload* const> intact_workloads) {
        for (unsigned attempt = 0; attempt != 2; ++attempt) {
            SCOPED_TRACE(attempt);
            expect_ordered_managed_rejection<detail::ProgramExecution>(*mesh, workloads, expected_error);
            for (auto* work : intact_workloads) {
                EXPECT_EQ(detail::ProgramExecution::validate_workload(*mesh, *work), nullptr);
                EXPECT_NO_THROW(
                    detail::ProgramExecution::reserve_dispatch(*mesh, std::array{SubDeviceId{0}}, *work));
                for (const auto& [range, program] : work->get_programs()) {
                    EXPECT_FALSE(program.impl().is_compiled());
                    EXPECT_FALSE(program.impl().is_finalized());
                }
            }
            EXPECT_NO_THROW(detail::ProgramExecution::reserve_dispatch(*mesh, std::array{SubDeviceId{0}}));
            for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
        }
    }
    std::shared_ptr<distributed::MeshDevice> mesh;
    std::unique_ptr<MetalEnv> environment;
    std::optional<ContextId> context_id;
    MetalContext* context = nullptr;
};

// These are real SDK allocation/lifetime checks on the existing CPU-only
// MeshDevice fixture. No firmware boot, handoff transport or GO is fabricated.
class ScopedHybridAllocatorMode {
public:
    ScopedHybridAllocatorMode() {
        if (const auto* value = std::getenv("TT_METAL_ALLOCATOR_MODE_HYBRID")) {
            previous = value;
        }
        setenv("TT_METAL_ALLOCATOR_MODE_HYBRID", "1", 1);
    }
    ~ScopedHybridAllocatorMode() {
        if (previous) {
            setenv("TT_METAL_ALLOCATOR_MODE_HYBRID", previous->c_str(), 1);
        } else {
            unsetenv("TT_METAL_ALLOCATOR_MODE_HYBRID");
        }
    }

private:
    std::optional<std::string> previous;
};

BufferShardingArgs l1_pin_sharding() {
    BufferShardingArgs args(
        ShardSpecBuffer(
            CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(1, 0))),
            {1, 1},
            ShardOrientation::ROW_MAJOR,
            {1, 1},
            {2, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(args, true);
    return args;
}

class L1AllocationPinTest : public NiuExecutionMeshTest {
protected:
    void SetUp() override {
        ScopedHybridAllocatorMode option;
        NiuExecutionMeshTest::SetUp();
    }

    BufferShardingArgs sharding() { return l1_pin_sharding(); }

    std::shared_ptr<Buffer> allocate(IDevice* device) {
        return BufferImpl::create(device, 2048, 1024, BufferType::L1, sharding());
    }
};

// Closing a physical Device is tested without a parent MeshDevice owner, whose
// separate close would intentionally try to close that physical Device again.
class L1AllocationPinWithdrawalTest : public NiuInfrastructureTest {
protected:
    void SetUp() override {
        ScopedHybridAllocatorMode option;
        NiuInfrastructureTest::SetUp();
        ASSERT_NO_FATAL_FAILURE(open_device());
    }
    std::shared_ptr<Buffer> allocate(IDevice* device) {
        return BufferImpl::create(device, 2048, 1024, BufferType::L1, l1_pin_sharding());
    }
};

TEST_F(L1AllocationPinTest, PinnedAllocationRejectsExplicitAndGlobalReleaseWithoutPartialEffects) {
    auto* device = mesh->get_devices().front();
    auto buffer = allocate(device);
    auto unrelated = allocate(device);
    auto& allocator = *device->allocator_impl();
    auto pin = allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{64, 128});
    const auto before = allocator.get_allocated_buffers();
    EXPECT_THROW(buffer->impl().deallocate(*buffer), std::runtime_error);
    EXPECT_THROW(allocator.deallocate_buffer(buffer.get()), std::runtime_error);
    EXPECT_THROW(allocator.deallocate_buffers(), std::runtime_error);
    EXPECT_THROW(allocator.clear(), std::runtime_error);
    EXPECT_EQ(allocator.get_allocated_buffers(), before);
    EXPECT_TRUE(buffer->is_allocated());
    EXPECT_TRUE(unrelated->is_allocated());
    EXPECT_NO_THROW(unrelated->impl().deallocate(*unrelated));
    EXPECT_FALSE(unrelated->is_allocated());
    EXPECT_TRUE(pin.live());
}

TEST_F(L1AllocationPinTest, ExactAllocationCoreAndSubrangeSurviveMovesUntilLastPin) {
    auto* device = mesh->get_devices().front();
    auto buffer = allocate(device);
    const auto base = experimental::per_core_allocation::get_per_core_address(*buffer, {1, 0});
    auto& allocator = *device->allocator_impl();
    using Pin = decltype(allocator.pin_l1(buffer, CoreCoord{1, 0}, BufferRegion{64, 128}));
    EXPECT_FALSE(std::is_default_constructible_v<Pin>);
    EXPECT_FALSE(std::is_copy_constructible_v<Pin>);
    EXPECT_TRUE(std::is_nothrow_move_constructible_v<Pin>);
    EXPECT_TRUE(std::is_nothrow_destructible_v<Pin>);
    std::optional<Pin> first(allocator.pin_l1(buffer, CoreCoord{1, 0}, BufferRegion{64, 128}));
    std::optional<Pin> second(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{0, 32}));
    EXPECT_EQ(&first->buffer(), buffer.get());
    EXPECT_EQ(first->allocation_id(), buffer->unique_id());
    EXPECT_EQ(first->device(), device);
    EXPECT_EQ(first->core(), CoreCoord(1, 0));
    EXPECT_EQ(first->begin(), base + 64);
    EXPECT_EQ(first->end(), base + 192);
    std::optional<Pin> moved(std::move(*first));
    first.reset();
    second.reset();
    EXPECT_THROW(buffer->impl().deallocate(*buffer), std::runtime_error);
    EXPECT_TRUE(moved->live());
    EXPECT_NO_THROW(moved.reset());
    EXPECT_NO_THROW(buffer->impl().deallocate(*buffer));
    EXPECT_FALSE(buffer->is_allocated());
}

TEST_F(L1AllocationPinTest, LastPinRetainsAndDestroysOriginalBufferOutsideAllocatorLock) {
    auto* device = mesh->get_devices().front();
    auto buffer = allocate(device);
    const auto before = device->allocator_impl()->get_num_allocated_buffers();
    std::weak_ptr<Buffer> retained = buffer;
    auto& allocator = *device->allocator_impl();
    using Pin = decltype(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{0, 32}));
    std::optional<Pin> pin(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{0, 32}));
    buffer.reset();
    EXPECT_FALSE(retained.expired());
    EXPECT_TRUE(retained.lock()->is_allocated());
    EXPECT_EQ(allocator.get_num_allocated_buffers(), before);
    EXPECT_NO_THROW(pin.reset());
    EXPECT_TRUE(retained.expired());
    EXPECT_EQ(allocator.get_num_allocated_buffers(), before - 1);
}

TEST_F(L1AllocationPinTest, PinRetainsTheSdkOwnerWhenTheCallerSuppliesAnotherControlBlock) {
    auto* device = mesh->get_devices().front();
    auto buffer = allocate(device);
    const auto original_owners = buffer.use_count();
    // Keep the same actual registered object, but do not grant this caller's
    // unrelated control block authority over the SDK allocation's lifetime.
    std::shared_ptr<Buffer> caller(buffer.get(), [](Buffer*) {});
    auto pin = device->allocator_impl()->pin_l1(caller, CoreCoord{0, 0}, BufferRegion{0, 32});
    EXPECT_EQ(&pin.buffer(), buffer.get());
    EXPECT_EQ(pin.allocation_id(), buffer->unique_id());
    EXPECT_EQ(buffer.use_count(), original_owners + 1);
    caller.reset();
    EXPECT_TRUE(pin.live());
}

TEST_F(L1AllocationPinWithdrawalTest, AllocatorWithdrawalWaitsForTheLastPinsOriginalBufferDeallocation) {
    IDevice* device = this->device.get();
    auto buffer = allocate(device);
    auto* original = buffer.get();
    std::weak_ptr<Buffer> retained = buffer;
    auto& allocator = *device->allocator_impl();
    using Pin = decltype(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{0, 32}));
    std::optional<Pin> pin(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{0, 32}));

    struct FinalDeallocationGate final : IGraphProcessor, IGraphHooks {
        explicit FinalDeallocationGate(Buffer* original) : original(original), resume(resumed.get_future().share()) {}
        bool is_capture_processor() const override { return false; }
        void track_deallocate(Buffer* buffer) override {
            if (buffer == original) {
                entered.set_value();
                timed_out.store(
                    resume.wait_for(std::chrono::seconds(5)) != std::future_status::ready,
                    std::memory_order_release);
            }
        }
        bool hook_allocate(const Buffer*) override { return false; }
        bool hook_program(Program*) override { return false; }
        bool hook_write_to_device(const Buffer*) override { return false; }
        bool hook_read_from_device(Buffer*) override { return false; }
        bool hook_read_from_device(const distributed::MeshBuffer*) override { return false; }
        bool hook_write_to_device(const distributed::MeshBuffer*) override { return false; }
        bool hook_deallocate(Buffer* buffer) override {
            // Only the failing candidate can finish withdrawal while the real
            // Buffer destructor is paused. Protect that RED run from calling
            // its already-destroyed allocator. A correct implementation takes
            // the ordinary, actual allocator deallocation path below.
            const bool unsafe = withdrawal_passed.load(std::memory_order_acquire) ||
                                timed_out.load(std::memory_order_acquire);
            if (buffer == original && unsafe) {
                bypass_used.store(true, std::memory_order_release);
                return true;
            }
            return false;
        }
        Buffer* const original;
        std::promise<void> entered;
        std::promise<void> resumed;
        const std::shared_future<void> resume;
        std::atomic<bool> withdrawal_passed{false};
        std::atomic<bool> timed_out{false};
        std::atomic<bool> bypass_used{false};
    };
    auto gate = std::make_shared<FinalDeallocationGate>(original);
    auto entered = gate->entered.get_future();
    buffer.reset();
    auto released = std::async(std::launch::async, [pin = std::move(pin), gate]() mutable {
        auto& tracker = GraphTracker::instance();
        tracker.push_processor(gate);
        EXPECT_TRUE(tracker.add_hook(gate));
        pin.reset();
        tracker.clear_hook();
        tracker.pop_processor();
    });
    const auto entered_status = entered.wait_for(std::chrono::seconds(5));
    EXPECT_EQ(entered_status, std::future_status::ready);
    if (entered_status != std::future_status::ready) {
        gate->resumed.set_value();
        EXPECT_EQ(released.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        return;
    }
    auto withdrawn = std::async(std::launch::async, [&] { return device->close(); });
    const auto withdrawal_status = withdrawn.wait_for(std::chrono::milliseconds(100));
    gate->withdrawal_passed.store(withdrawal_status == std::future_status::ready, std::memory_order_release);
    EXPECT_EQ(withdrawal_status, std::future_status::timeout);
    gate->resumed.set_value();
    EXPECT_EQ(released.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_NO_THROW(released.get());
    EXPECT_EQ(withdrawn.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_TRUE(withdrawn.get());
    EXPECT_FALSE(gate->timed_out.load(std::memory_order_acquire));
    EXPECT_FALSE(gate->bypass_used.load(std::memory_order_acquire));
    EXPECT_TRUE(retained.expired());
}

TEST_F(L1AllocationPinTest, RejectsViewsForeignAllocationsMissingCoresAndInvalidSubranges) {
    auto* device = mesh->get_devices().front();
    auto buffer = allocate(device);
    auto foreign = allocate(mesh->get_devices().back());
    auto dram = BufferImpl::create(device, 1024, 1024, BufferType::DRAM);
    auto view = BufferImpl::create(device, buffer->address(), 1024, 1024, BufferType::L1);
    auto& allocator = *device->allocator_impl();
    const auto before = allocator.get_allocated_buffers();
    EXPECT_THROW(allocator.pin_l1(view, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    EXPECT_THROW(allocator.pin_l1(foreign, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    EXPECT_THROW(allocator.pin_l1(dram, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    EXPECT_THROW(allocator.pin_l1(buffer, CoreCoord{2, 0}, BufferRegion{0, 32}), std::runtime_error);
    EXPECT_THROW(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{0, 0}), std::runtime_error);
    EXPECT_THROW(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{1024, 1}), std::runtime_error);
    EXPECT_THROW(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{UINT64_MAX, 2}), std::runtime_error);
    EXPECT_THROW(allocator.pin_l1(std::shared_ptr<Buffer>{}, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    EXPECT_EQ(allocator.get_allocated_buffers(), before);
    EXPECT_NO_THROW(buffer->impl().deallocate(*buffer));
}

TEST_F(L1AllocationPinTest, RejectsMeshDeviceProxyBeforePinningItsRegisteredAllocation) {
    // A MeshDevice's allocator owns proxy bookkeeping, rather than one
    // physical device reservation. Its manager teardown clears that allocator
    // before the allocator withdrawal boundary, so it cannot issue a physical
    // allocation pin even when this is an original registered Buffer.
    auto buffer = allocate(mesh.get());
    auto& allocator = *mesh->allocator_impl();
    const auto before = allocator.get_allocated_buffers();
    EXPECT_THROW(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    EXPECT_EQ(allocator.get_allocated_buffers(), before);
    EXPECT_TRUE(buffer->is_allocated());
    EXPECT_NO_THROW(buffer->impl().deallocate(*buffer));
}

TEST_F(L1AllocationPinTest, MeshPinRetainsExactDeviceWithoutSharedBackingAndRejectsDestructiveMutation) {
    distributed::DeviceLocalBufferConfig local;
    local.page_size = 1024;
    local.buffer_type = BufferType::L1;
    local.sharding_args = sharding();
    auto allocation = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local, mesh.get());
    ASSERT_EQ(allocation->get_backing_buffer(), nullptr);
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* device = mesh->impl().get_device(coordinate);
    auto* child = allocation->get_device_buffer(coordinate);
    auto* other = allocation->get_device_buffer(distributed::MeshCoordinate{0, 0});
    const auto base = experimental::per_core_allocation::get_per_core_address(*child, {0, 0});
    std::weak_ptr<distributed::MeshBuffer> retained = allocation;
    auto& allocator = *device->allocator_impl();
    using Pin = decltype(allocator.pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{32, 64}));
    std::optional<Pin> pin(allocator.pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{32, 64}));
    EXPECT_EQ(&pin->buffer(), child);
    EXPECT_EQ(pin->device(), device);
    EXPECT_EQ(pin->begin(), base + 32);
    EXPECT_EQ(pin->end(), base + 96);
    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
    EXPECT_THROW({ distributed::MeshBuffer moved(std::move(*allocation)); }, std::runtime_error);
    EXPECT_TRUE(allocation->is_allocated());
    EXPECT_TRUE(child->is_allocated());
    EXPECT_TRUE(other->is_allocated());
    allocation.reset();
    EXPECT_FALSE(retained.expired());
    EXPECT_TRUE(pin->live());
    EXPECT_NO_THROW(pin.reset());
    EXPECT_TRUE(retained.expired());
}

TEST_F(L1AllocationPinTest, MeshPinRetainsTheSdkOwnerFromBothFactoriesWithAnotherCallerControlBlock) {
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* device = mesh->impl().get_device(coordinate);
    distributed::DeviceLocalBufferConfig local;
    local.page_size = 1024;
    local.buffer_type = BufferType::L1;
    local.sharding_args = sharding();
    for (const bool single_device : {false, true}) {
        SCOPED_TRACE(single_device);
        auto allocation = single_device
                              ? experimental::per_core_allocation::create_on_single_device(
                                    distributed::ReplicatedBufferConfig{2048}, local, mesh.get(), coordinate)
                              : distributed::MeshBuffer::create(
                                    distributed::ReplicatedBufferConfig{2048}, local, mesh.get());
        auto* original_child = allocation->get_device_buffer(coordinate);
        const auto original_owners = allocation.use_count();
        std::shared_ptr<distributed::MeshBuffer> caller(allocation.get(), [](distributed::MeshBuffer*) {});
        auto pin = device->allocator_impl()->pin_l1(caller, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32});
        EXPECT_EQ(&pin.buffer(), original_child);
        EXPECT_EQ(pin.allocation_id(), original_child->unique_id());
        EXPECT_EQ(allocation.use_count(), original_owners + 1);
        caller.reset();
        EXPECT_TRUE(pin.live());
    }
}

TEST_F(L1AllocationPinTest, MeshPinRejectsAnUnregisteredMovedObjectWithoutChangingItsAllocation) {
    distributed::DeviceLocalBufferConfig local;
    local.page_size = 1024;
    local.buffer_type = BufferType::L1;
    local.sharding_args = sharding();
    auto allocation = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local, mesh.get());
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* child = allocation->get_device_buffer(coordinate);
    auto moved = std::make_shared<distributed::MeshBuffer>(std::move(*allocation));
    auto& allocator = *mesh->impl().get_device(coordinate)->allocator_impl();
    const auto before = allocator.get_allocated_buffers();
    // Moving an allocation is supported, but a caller-created control block
    // does not become an SDK factory lifetime owner capable of issuing pins.
    EXPECT_FALSE(allocation->is_allocated());
    EXPECT_TRUE(moved->is_allocated());
    EXPECT_THROW(allocator.pin_l1(moved, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    EXPECT_EQ(allocator.get_allocated_buffers(), before);
    EXPECT_EQ(moved->get_device_buffer(coordinate), child);
    EXPECT_TRUE(child->is_allocated());
    EXPECT_NO_THROW(moved->deallocate());
}

TEST_F(L1AllocationPinTest, MeshMoveAssignmentRetainsTheFactoryDestinationLifetimeOwner) {
    distributed::DeviceLocalBufferConfig local;
    local.page_size = 1024;
    local.buffer_type = BufferType::L1;
    local.sharding_args = sharding();
    auto destination = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local, mesh.get());
    auto source = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local, mesh.get());
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* child = source->get_device_buffer(coordinate);
    *destination = std::move(*source);
    const auto destination_owners = destination.use_count();
    EXPECT_FALSE(source->is_allocated());
    EXPECT_EQ(destination->get_device_buffer(coordinate), child);
    auto pin = mesh->impl().get_device(coordinate)->allocator_impl()->pin_l1(
        destination, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32});
    EXPECT_EQ(&pin.buffer(), child);
    EXPECT_EQ(destination.use_count(), destination_owners + 1);
    EXPECT_TRUE(pin.live());
}

TEST_F(L1AllocationPinWithdrawalTest, OriginalAllocatorWithdrawalInvalidatesPinAndLeavesNoThrowingLateDestructor) {
    IDevice* device = this->device.get();
    auto buffer = allocate(device);
    auto& allocator = *device->allocator_impl();
    using Pin = decltype(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{0, 32}));
    std::optional<Pin> pin(allocator.pin_l1(buffer, CoreCoord{0, 0}, BufferRegion{0, 32}));
    ASSERT_TRUE(pin->live());
    EXPECT_TRUE(device->close());
    EXPECT_FALSE(pin->live());
    EXPECT_FALSE(buffer->is_allocated());
    EXPECT_NO_THROW(pin.reset());
    EXPECT_NO_THROW(buffer.reset());
}

TEST_F(L1AllocationPinTest, DirectChildPinRejectsWholeMeshReleaseBeforeAnyOtherDeviceAllocationIsDropped) {
    distributed::DeviceLocalBufferConfig local;
    local.page_size = 1024;
    local.buffer_type = BufferType::L1;
    local.sharding_args = sharding();
    auto allocation = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local, mesh.get());
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* device = mesh->impl().get_device(coordinate);
    auto child = allocation->get_device_buffer(coordinate)->shared_from_this();
    auto* other = allocation->get_device_buffer(distributed::MeshCoordinate{0, 0});
    auto& allocator = *device->allocator_impl();
    auto pin = allocator.pin_l1(child, CoreCoord{0, 0}, BufferRegion{0, 32});
    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
    EXPECT_TRUE(allocation->is_allocated());
    EXPECT_TRUE(child->is_allocated());
    EXPECT_TRUE(other->is_allocated());
    EXPECT_TRUE(pin.live());
}

// Draft insertion into test_niu_infrastructure.cpp, inside its existing namespace.
// Reuses the real minimal MockMesh fixture; no firmware, pin, or retirement is fabricated.
class MeshOwnedL1AllocationPinTest : public L1AllocationPinTest, public ::testing::WithParamInterface<bool> {
protected:
    using Pin = AllocatorImpl::L1AllocationPin;

    struct AllocationSnapshot {
        AllocatorImpl* allocator;
        std::unordered_set<Buffer*> buffers;
        Statistics statistics;
        std::vector<std::pair<DeviceAddr, DeviceAddr>> lockstep_ranges;
    };

    void SetUp() override {
        L1AllocationPinTest::SetUp();
        if (HasFatalFailure()) {
            return;
        }
        if (GetParam()) {
            const auto manager = mesh->create_sub_device_manager(
                {SubDevice(std::array{CoreRangeSet(CoreRange({0, 0}, {1, 0}))})}, 4 * 1024);
            mesh->load_sub_device_manager(manager);
            sub_device_id = SubDeviceId{0};
        }
    }

    distributed::DeviceLocalBufferConfig local_config() const {
        BufferShardingArgs args(
            ShardSpecBuffer(
                CoreRangeSet(CoreRange({0, 0}, {1, 0})),
                std::array<uint32_t, 2>{32, 32},
                ShardOrientation::ROW_MAJOR,
                std::array<uint32_t, 2>{32, 32},
                std::array<uint32_t, 2>{2, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
        return distributed::DeviceLocalBufferConfig{
            .page_size = 1024,
            .buffer_type = BufferType::L1,
            .sharding_args = args,
            .sub_device_id = sub_device_id,
        };
    }

    std::shared_ptr<distributed::MeshBuffer> allocate_mesh() {
        return distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local_config(), mesh.get());
    }

    AllocatorImpl& owner() { return sub_device_id ? *mesh->allocator_impl(*sub_device_id) : *mesh->allocator_impl(); }

    std::vector<AllocationSnapshot> snapshot() {
        std::vector<AllocatorImpl*> allocators{&owner()};
        if (&owner() != mesh->allocator_impl().get()) {
            allocators.push_back(mesh->allocator_impl().get());
        }
        for (auto* device : mesh->get_devices()) {
            allocators.push_back(device->allocator_impl().get());
        }
        std::vector<AllocationSnapshot> result;
        for (auto* allocator : allocators) {
            result.push_back(
                AllocationSnapshot{
                    allocator,
                    allocator->get_allocated_buffers(),
                    allocator->get_statistics(BufferType::L1),
                    allocator->get_l1_allocated_ranges()});
        }
        return result;
    }

    void expect_unchanged(const std::vector<AllocationSnapshot>& before) {
        for (const auto& original : before) {
            SCOPED_TRACE(original.allocator);
            EXPECT_EQ(original.allocator->get_allocated_buffers(), original.buffers);
            const auto current = original.allocator->get_statistics(BufferType::L1);
            EXPECT_EQ(current.total_allocatable_size_bytes, original.statistics.total_allocatable_size_bytes);
            EXPECT_EQ(current.total_allocated_bytes, original.statistics.total_allocated_bytes);
            EXPECT_EQ(current.total_free_bytes, original.statistics.total_free_bytes);
            EXPECT_EQ(current.largest_free_block_bytes, original.statistics.largest_free_block_bytes);
            EXPECT_EQ(original.allocator->get_l1_allocated_ranges(), original.lockstep_ranges);
        }
    }

    std::optional<SubDeviceId> sub_device_id;
};

TEST_P(MeshOwnedL1AllocationPinTest, RegisteredBackingOwnerPinsExactPhysicalChildSubrange) {
    auto allocation = allocate_mesh();
    auto* backing = allocation->get_backing_buffer();
    ASSERT_NE(backing, nullptr);
    ASSERT_EQ(backing->device(), mesh.get());
    ASSERT_EQ(backing->allocator(), owner().view().get());
    ASSERT_TRUE(owner().get_allocated_buffers().contains(backing));
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* child = allocation->get_device_buffer(coordinate);
    ASSERT_NE(child, nullptr);
    ASSERT_NE(child, backing);
    ASSERT_FALSE(experimental::per_core_allocation::is_per_core_allocation(*child));
    ASSERT_EQ(child->aligned_size_per_bank(), 1024u);
    const auto base = child->address();
    const auto before = snapshot();
    std::optional<Pin> pin;
    ASSERT_NO_THROW(pin.emplace(owner().pin_l1(allocation, coordinate, CoreCoord{1, 0}, BufferRegion{64, 128})));
    ASSERT_TRUE(pin->live());
    EXPECT_EQ(&pin->buffer(), child);
    EXPECT_EQ(pin->allocation_id(), child->unique_id());
    EXPECT_NE(pin->allocation_id(), backing->unique_id());
    EXPECT_EQ(pin->device(), mesh->impl().get_device(coordinate));
    EXPECT_NE(pin->device(), mesh.get());
    EXPECT_EQ(pin->core(), CoreCoord(1, 0));
    EXPECT_EQ(pin->begin(), base + 64);
    EXPECT_EQ(pin->end(), base + 192);
    auto inspection = pin->view().inspect();
    ASSERT_TRUE(inspection.has_value());
    EXPECT_TRUE(inspection->live());
    EXPECT_EQ(&inspection->buffer(), child);
    EXPECT_EQ(inspection->allocation_id(), child->unique_id());
    EXPECT_EQ(inspection->device(), mesh->impl().get_device(coordinate));
    EXPECT_EQ(inspection->core(), CoreCoord(1, 0));
    EXPECT_EQ(inspection->begin(), base + 64);
    EXPECT_EQ(inspection->end(), base + 192);
    expect_unchanged(before);
}

TEST_P(MeshOwnedL1AllocationPinTest, PhysicalAllocatorCannotSilentlyRedispatchBackingOwnership) {
    auto allocation = allocate_mesh();
    ASSERT_NE(allocation->get_backing_buffer(), nullptr);
    const auto before = snapshot();
    for (const auto coordinate : {distributed::MeshCoordinate{0, 0}, distributed::MeshCoordinate{0, 1}}) {
        auto* physical = mesh->impl().get_device(coordinate);
        EXPECT_THROW(
            physical->allocator_impl()->pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32}),
            std::runtime_error);
        EXPECT_TRUE(allocation->is_allocated());
        EXPECT_TRUE(allocation->get_device_buffer(coordinate)->is_allocated());
        expect_unchanged(before);
    }
    if (sub_device_id) {
        EXPECT_THROW(
            mesh->allocator_impl()->pin_l1(
                allocation, distributed::MeshCoordinate{0, 0}, CoreCoord{0, 0}, BufferRegion{0, 32}),
            std::runtime_error);
        expect_unchanged(before);
    }
    EXPECT_NO_THROW(allocation->deallocate());
}

TEST_P(MeshOwnedL1AllocationPinTest, MultipleCoordinatesRetainTheirOwnPhysicalIdentitiesUntilLastToken) {
    const auto initial = snapshot();
    auto allocation = allocate_mesh();
    const distributed::MeshCoordinate first_coordinate{0, 0};
    const distributed::MeshCoordinate second_coordinate{0, 1};
    auto* first_child = allocation->get_device_buffer(first_coordinate);
    auto* second_child = allocation->get_device_buffer(second_coordinate);
    std::optional<Pin> first;
    std::optional<Pin> second;
    ASSERT_NO_THROW(first.emplace(owner().pin_l1(allocation, first_coordinate, CoreCoord{0, 0}, BufferRegion{32, 64})));
    ASSERT_NO_THROW(
        second.emplace(owner().pin_l1(allocation, second_coordinate, CoreCoord{1, 0}, BufferRegion{256, 128})));
    EXPECT_EQ(&first->buffer(), first_child);
    EXPECT_EQ(&second->buffer(), second_child);
    EXPECT_EQ(first->device(), mesh->impl().get_device(first_coordinate));
    EXPECT_EQ(second->device(), mesh->impl().get_device(second_coordinate));
    EXPECT_NE(first->device(), second->device());
    EXPECT_EQ(first->allocation_id(), first_child->unique_id());
    EXPECT_EQ(second->allocation_id(), second_child->unique_id());
    EXPECT_NE(first->allocation_id(), second->allocation_id());
    EXPECT_EQ(first->begin(), first_child->address() + 32);
    EXPECT_EQ(second->begin(), second_child->address() + 256);
    std::optional<Pin> moved(std::move(*first));
    first.reset();
    EXPECT_TRUE(moved->live());
    moved.reset();
    EXPECT_TRUE(second->live());
    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
    EXPECT_TRUE(first_child->is_allocated());
    EXPECT_TRUE(second_child->is_allocated());
    second.reset();
    EXPECT_NO_THROW(allocation->deallocate());
    expect_unchanged(initial);
}

TEST_P(MeshOwnedL1AllocationPinTest, ExplicitMeshAndBackingReleaseRejectBeforeAnySideEffect) {
    auto allocation = allocate_mesh();
    auto unrelated = allocate_mesh();
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* backing = allocation->get_backing_buffer();
    auto* child = allocation->get_device_buffer(coordinate);
    std::optional<Pin> pin;
    ASSERT_NO_THROW(pin.emplace(owner().pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32})));
    const auto before = snapshot();
    EXPECT_THROW(allocation->deallocate(), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(backing->impl().deallocate(*backing), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(owner().deallocate_buffer(backing), std::runtime_error);
    expect_unchanged(before);
    EXPECT_TRUE(allocation->is_allocated());
    EXPECT_TRUE(backing->is_allocated());
    EXPECT_TRUE(child->is_allocated());
    EXPECT_TRUE(allocation->get_device_buffer(distributed::MeshCoordinate{0, 0})->is_allocated());
    EXPECT_TRUE(pin->live());
    EXPECT_NO_THROW(unrelated->deallocate());
    EXPECT_FALSE(unrelated->is_allocated());
    EXPECT_TRUE(pin->live());
}

TEST_P(MeshOwnedL1AllocationPinTest, OwnerBulkReleaseAndClearRejectWithoutDroppingUnrelatedReservations) {
    auto allocation = allocate_mesh();
    auto unrelated = allocate_mesh();
    std::optional<Pin> pin;
    ASSERT_NO_THROW(pin.emplace(
        owner().pin_l1(allocation, distributed::MeshCoordinate{0, 1}, CoreCoord{0, 0}, BufferRegion{0, 32})));
    const auto before = snapshot();
    EXPECT_THROW(owner().deallocate_buffers(), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(owner().clear(), std::runtime_error);
    expect_unchanged(before);
    EXPECT_TRUE(allocation->get_backing_buffer()->is_allocated());
    EXPECT_TRUE(unrelated->get_backing_buffer()->is_allocated());
    EXPECT_TRUE(pin->live());
    EXPECT_NO_THROW(unrelated->deallocate());
    EXPECT_TRUE(pin->live());
}

TEST_P(MeshOwnedL1AllocationPinTest, MoveConstructionAndBothAssignmentDirectionsPreservePinnedOwners) {
    auto allocation = allocate_mesh();
    auto other = allocate_mesh();
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* original_backing = allocation->get_backing_buffer();
    auto* original_child = allocation->get_device_buffer(coordinate);
    auto* other_backing = other->get_backing_buffer();
    auto* other_child = other->get_device_buffer(coordinate);
    std::optional<Pin> pin;
    ASSERT_NO_THROW(pin.emplace(owner().pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32})));
    const auto before = snapshot();
    EXPECT_THROW({ distributed::MeshBuffer moved(std::move(*allocation)); }, std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(*other = std::move(*allocation), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(*allocation = std::move(*other), std::runtime_error);
    expect_unchanged(before);
    EXPECT_EQ(allocation->get_backing_buffer(), original_backing);
    EXPECT_EQ(allocation->get_device_buffer(coordinate), original_child);
    EXPECT_EQ(other->get_backing_buffer(), other_backing);
    EXPECT_EQ(other->get_device_buffer(coordinate), other_child);
    EXPECT_TRUE(pin->live());
    pin.reset();
    EXPECT_NO_THROW(*other = std::move(*allocation));
    EXPECT_FALSE(allocation->is_allocated());
    EXPECT_EQ(other->get_device_buffer(coordinate), original_child);
    ASSERT_NO_THROW(pin.emplace(owner().pin_l1(other, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32})));
    EXPECT_EQ(&pin->buffer(), original_child);
    EXPECT_TRUE(pin->live());
}

TEST_P(MeshOwnedL1AllocationPinTest, LastTokenRetainsBackingAndChildrenThenRestoresCapacity) {
    const auto initial = snapshot();
    auto allocation = allocate_mesh();
    const auto allocated = snapshot();
    std::weak_ptr<distributed::MeshBuffer> retained_mesh = allocation;
    std::weak_ptr<Buffer> retained_backing = allocation->get_backing_buffer()->shared_from_this();
    std::weak_ptr<Buffer> first_child =
        allocation->get_device_buffer(distributed::MeshCoordinate{0, 0})->shared_from_this();
    std::weak_ptr<Buffer> second_child =
        allocation->get_device_buffer(distributed::MeshCoordinate{0, 1})->shared_from_this();
    std::optional<Pin> first;
    std::optional<Pin> last;
    ASSERT_NO_THROW(first.emplace(
        owner().pin_l1(allocation, distributed::MeshCoordinate{0, 0}, CoreCoord{0, 0}, BufferRegion{0, 32})));
    ASSERT_NO_THROW(last.emplace(
        owner().pin_l1(allocation, distributed::MeshCoordinate{0, 1}, CoreCoord{1, 0}, BufferRegion{64, 32})));
    allocation.reset();
    EXPECT_FALSE(retained_mesh.expired());
    EXPECT_FALSE(retained_backing.expired());
    EXPECT_FALSE(first_child.expired());
    EXPECT_FALSE(second_child.expired());
    if (sub_device_id) {
        EXPECT_THROW(mesh->load_sub_device_manager(mesh->get_default_sub_device_manager_id()), std::runtime_error);
    }
    expect_unchanged(allocated);
    first.reset();
    EXPECT_TRUE(last->live());
    EXPECT_FALSE(retained_mesh.expired());
    EXPECT_FALSE(retained_backing.expired());
    expect_unchanged(allocated);
    EXPECT_NO_THROW(last.reset());
    EXPECT_TRUE(retained_mesh.expired());
    EXPECT_TRUE(retained_backing.expired());
    EXPECT_TRUE(first_child.expired());
    EXPECT_TRUE(second_child.expired());
    expect_unchanged(initial);
    auto retry = allocate_mesh();
    EXPECT_TRUE(retry->is_allocated());
    EXPECT_NO_THROW(retry->deallocate());
    expect_unchanged(initial);
    if (sub_device_id) {
        EXPECT_NO_THROW(mesh->load_sub_device_manager(mesh->get_default_sub_device_manager_id()));
        EXPECT_EQ(mesh->get_active_sub_device_manager_id(), mesh->get_default_sub_device_manager_id());
    }
}

TEST_P(MeshOwnedL1AllocationPinTest, LastInspectionOwnsTheAllocationAfterTheOriginalTokenIsReleased) {
    const auto initial = snapshot();
    auto allocation = allocate_mesh();
    std::weak_ptr<distributed::MeshBuffer> retained_mesh = allocation;
    std::weak_ptr<Buffer> retained_backing = allocation->get_backing_buffer()->shared_from_this();
    std::optional<Pin> pin;
    ASSERT_NO_THROW(pin.emplace(
        owner().pin_l1(allocation, distributed::MeshCoordinate{0, 1}, CoreCoord{0, 0}, BufferRegion{32, 64})));
    const auto view = pin->view();
    auto inspection = view.inspect();
    ASSERT_TRUE(inspection.has_value());
    allocation.reset();
    pin.reset();
    EXPECT_TRUE(inspection->live());
    EXPECT_FALSE(retained_mesh.expired());
    EXPECT_FALSE(retained_backing.expired());
    EXPECT_NO_THROW(inspection.reset());
    EXPECT_TRUE(retained_mesh.expired());
    EXPECT_TRUE(retained_backing.expired());
    EXPECT_FALSE(view.inspect().has_value());
    expect_unchanged(initial);
}

TEST_P(MeshOwnedL1AllocationPinTest, InvalidCoreRangeAndNonOwningViewRequestsLeaveNoPinOrReservation) {
    auto allocation = allocate_mesh();
    auto view = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{2048}, local_config(), mesh.get(), allocation->address());
    ASSERT_EQ(view->get_backing_buffer(), nullptr);
    const distributed::MeshCoordinate coordinate{0, 0};
    const auto before = snapshot();
    EXPECT_THROW(owner().pin_l1(view, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(owner().pin_l1(allocation, coordinate, CoreCoord{2, 0}, BufferRegion{0, 32}), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(owner().pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{0, 0}), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(owner().pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{1024, 1}), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(
        owner().pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{UINT64_MAX, 2}), std::runtime_error);
    expect_unchanged(before);
    EXPECT_TRUE(allocation->get_backing_buffer()->is_allocated());
    EXPECT_TRUE(allocation->get_device_buffer(coordinate)->is_allocated());
    EXPECT_NO_THROW(view->deallocate());
    EXPECT_NO_THROW(allocation->deallocate());
    const auto released = snapshot();
    EXPECT_THROW(owner().pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    expect_unchanged(released);
}

// Additional ordinary MeshDevice-owned pin cases. Insert before the original
// MeshOwnedL1AllocationPinTest instantiation; preserve its first nine tests.
TEST_P(MeshOwnedL1AllocationPinTest, RemoteCoordinateRejectsBeforePinOrReservationChanges) {
    const auto initial = snapshot();
    auto capture_all_allocators = [&] {
        auto result = initial;
        for (auto& entry : result) {
            entry.buffers = entry.allocator->get_allocated_buffers();
            entry.statistics = entry.allocator->get_statistics(BufferType::L1);
            entry.lockstep_ranges = entry.allocator->get_l1_allocated_ranges();
        }
        return result;
    };
    // Existing SDK view construction exercises a valid remote coordinate with
    // one real local owner. ScopedDevices continues owning both actual Devices.
    // This is a software branch test, not multi-rank execution qualification.
    struct ScopedMixedView {
        std::shared_ptr<distributed::MeshDevice> owner;
        distributed::MeshDeviceView& view;
        distributed::MeshDeviceView saved;
        explicit ScopedMixedView(const std::shared_ptr<distributed::MeshDevice>& mesh) :
            owner(mesh), view(const_cast<distributed::MeshDeviceView&>(owner->get_view())), saved(view) {
            view = distributed::MeshDeviceView(
                saved.shape(),
                std::vector<distributed::MaybeRemote<IDevice*>>{
                    distributed::MaybeRemote<IDevice*>::local(owner->impl().get_device({0, 0})),
                    distributed::MaybeRemote<IDevice*>::remote()},
                saved.get_fabric_node_ids());
        }
        ~ScopedMixedView() { view = std::move(saved); }
    };
    {
        // Build the real allocation with the valid single-rank topology. Only
        // pin admission observes the temporary remote coordinate; constructing
        // a new mesh allocation in that view would require real MPI co-owners.
        auto allocation = allocate_mesh();
        ASSERT_NE(allocation->get_backing_buffer(), nullptr);
        ASSERT_TRUE(owner().get_allocated_buffers().contains(allocation->get_backing_buffer()));
        {
            ScopedMixedView mixed(mesh);
            ASSERT_TRUE(mesh->impl().is_local(distributed::MeshCoordinate{0, 0}));
            ASSERT_FALSE(mesh->impl().is_local(distributed::MeshCoordinate{0, 1}));
            const auto before = capture_all_allocators();
            EXPECT_THROW(
                owner().pin_l1(allocation, distributed::MeshCoordinate{0, 1}, CoreCoord{0, 0}, BufferRegion{0, 32}),
                std::runtime_error);
            expect_unchanged(before);
            EXPECT_TRUE(allocation->is_allocated());
            EXPECT_TRUE(allocation->get_device_buffer(distributed::MeshCoordinate{0, 0})->is_allocated());
        }
        // Restore before cleanup, including on fatal failure, so every actual
        // local reservation is released through its original owning view.
        EXPECT_NO_THROW(allocation->deallocate());
    }
    expect_unchanged(initial);
    EXPECT_TRUE(mesh->impl().is_local(distributed::MeshCoordinate{0, 1}));
}

TEST_P(MeshOwnedL1AllocationPinTest, ForeignCallerControlBlockRetainsTheActualFactoryOwner) {
    const auto initial = snapshot();
    auto allocation = allocate_mesh();
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* child = allocation->get_device_buffer(coordinate);
    std::weak_ptr<distributed::MeshBuffer> retained = allocation;
    std::weak_ptr<Buffer> retained_backing = allocation->get_backing_buffer()->shared_from_this();
    // This caller owns a different control block for the same real SDK object.
    std::shared_ptr<distributed::MeshBuffer> caller(allocation.get(), [](distributed::MeshBuffer*) {});
    std::weak_ptr<distributed::MeshBuffer> caller_control = caller;
    std::optional<Pin> pin;
    const auto before = snapshot();
    ASSERT_NO_THROW(pin.emplace(owner().pin_l1(caller, coordinate, CoreCoord{0, 0}, BufferRegion{32, 64})));
    EXPECT_EQ(&pin->buffer(), child);
    EXPECT_EQ(pin->allocation_id(), child->unique_id());
    EXPECT_EQ(pin->begin(), child->address() + 32);
    expect_unchanged(before);
    caller.reset();
    EXPECT_TRUE(caller_control.expired());
    allocation.reset();
    EXPECT_FALSE(retained.expired());
    EXPECT_FALSE(retained_backing.expired());
    EXPECT_TRUE(pin->live());
    EXPECT_NO_THROW(pin.reset());
    EXPECT_TRUE(retained.expired());
    EXPECT_TRUE(retained_backing.expired());
    expect_unchanged(initial);
}

TEST_P(MeshOwnedL1AllocationPinTest, CallerCreatedMovedOwnerAndNullMeshCannotIssuePins) {
    const auto initial = snapshot();
    auto allocation = allocate_mesh();
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* backing = allocation->get_backing_buffer();
    auto* child = allocation->get_device_buffer(coordinate);
    auto moved = std::make_shared<distributed::MeshBuffer>(std::move(*allocation));
    std::shared_ptr<distributed::MeshBuffer> caller(moved.get(), [](distributed::MeshBuffer*) {});
    ASSERT_FALSE(allocation->is_allocated());
    ASSERT_TRUE(moved->is_allocated());
    const auto before = snapshot();
    EXPECT_THROW(owner().pin_l1(moved, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(owner().pin_l1(caller, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32}), std::runtime_error);
    expect_unchanged(before);
    EXPECT_THROW(
        owner().pin_l1(std::shared_ptr<distributed::MeshBuffer>{}, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32}),
        std::runtime_error);
    expect_unchanged(before);
    EXPECT_EQ(moved->get_backing_buffer(), backing);
    EXPECT_EQ(moved->get_device_buffer(coordinate), child);
    EXPECT_TRUE(backing->is_allocated());
    EXPECT_TRUE(child->is_allocated());
    caller.reset();
    EXPECT_NO_THROW(moved->deallocate());
    expect_unchanged(initial);
}

// Subdevice allocation itself requires sharded L1. Exercise the two unsupported
// pin types with actual default-owner allocations so rejection reaches pin_l1.
class MeshOwnedL1PinTypeRejectionTest : public L1AllocationPinTest {
protected:
    struct Snapshot {
        AllocatorImpl* allocator;
        std::unordered_set<Buffer*> buffers;
        std::array<Statistics, 2> statistics;
        std::vector<std::pair<DeviceAddr, DeviceAddr>> ranges;
    };
    std::vector<Snapshot> snapshot() {
        std::vector<AllocatorImpl*> allocators{mesh->allocator_impl().get()};
        for (auto* device : mesh->get_devices()) {
            allocators.push_back(device->allocator_impl().get());
        }
        std::vector<Snapshot> result;
        for (auto* allocator : allocators) {
            result.push_back(
                {allocator,
                 allocator->get_allocated_buffers(),
                 {allocator->get_statistics(BufferType::L1), allocator->get_statistics(BufferType::DRAM)},
                 allocator->get_l1_allocated_ranges()});
        }
        return result;
    }
    void expect_unchanged(const std::vector<Snapshot>& before) {
        for (const auto& entry : before) {
            SCOPED_TRACE(entry.allocator);
            EXPECT_EQ(entry.allocator->get_allocated_buffers(), entry.buffers);
            size_t index = 0;
            for (const auto type : {BufferType::L1, BufferType::DRAM}) {
                const auto current = entry.allocator->get_statistics(type);
                const auto& original = entry.statistics[index++];
                EXPECT_EQ(current.total_allocatable_size_bytes, original.total_allocatable_size_bytes);
                EXPECT_EQ(current.total_allocated_bytes, original.total_allocated_bytes);
                EXPECT_EQ(current.total_free_bytes, original.total_free_bytes);
                EXPECT_EQ(current.largest_free_block_bytes, original.largest_free_block_bytes);
            }
            EXPECT_EQ(entry.allocator->get_l1_allocated_ranges(), entry.ranges);
        }
    }
    void expect_type_rejected(BufferType type, BufferShardingArgs args) {
        const auto initial = snapshot();
        const distributed::DeviceLocalBufferConfig local{
            .page_size = 1024,
            .buffer_type = type,
            .sharding_args = std::move(args),
        };
        auto allocation = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local, mesh.get());
        auto* backing = allocation->get_backing_buffer();
        ASSERT_NE(backing, nullptr);
        ASSERT_EQ(backing->device(), mesh.get());
        ASSERT_TRUE(mesh->allocator_impl()->get_allocated_buffers().contains(backing));
        ASSERT_EQ(backing->buffer_type(), type);
        const auto before = snapshot();
        EXPECT_THROW(
            mesh->allocator_impl()->pin_l1(
                allocation, distributed::MeshCoordinate{0, 1}, CoreCoord{0, 0}, BufferRegion{0, 32}),
            std::runtime_error);
        expect_unchanged(before);
        EXPECT_TRUE(backing->is_allocated());
        EXPECT_TRUE(allocation->is_allocated());
        EXPECT_NO_THROW(allocation->deallocate());
        expect_unchanged(initial);
    }
};

TEST_F(MeshOwnedL1PinTypeRejectionTest, ShardedDramRejectsBeforePinOrReservationChanges) {
    ASSERT_TRUE(mesh->allocator_impl()->has_bank(BufferType::DRAM, CoreCoord{0, 0}));
    ASSERT_TRUE(mesh->allocator_impl()->has_bank(BufferType::DRAM, CoreCoord{1, 0}));
    BufferShardingArgs args(
        ShardSpecBuffer(
            CoreRangeSet(CoreRange({0, 0}, {1, 0})),
            std::array<uint32_t, 2>{32, 32},
            ShardOrientation::ROW_MAJOR,
            std::array<uint32_t, 2>{32, 32},
            std::array<uint32_t, 2>{2, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    expect_type_rejected(BufferType::DRAM, std::move(args));
}

TEST_F(MeshOwnedL1PinTypeRejectionTest, InterleavedL1RejectsWithoutInventingAnExactCoreRange) {
    BufferShardingArgs args(std::nullopt, TensorMemoryLayout::INTERLEAVED);
    ASSERT_FALSE(is_sharded(args.buffer_layout()));
    expect_type_rejected(BufferType::L1, std::move(args));
}

INSTANTIATE_TEST_SUITE_P(
    BackingOwner,
    MeshOwnedL1AllocationPinTest,
    ::testing::Values(false, true),
    [](const ::testing::TestParamInfo<bool>& info) { return info.param ? "Subdevice" : "Default"; });

void drain_mesh_before_physical_close(distributed::MeshDevice& owner) {
    // Subdevice-manager loading can leave queues in use. Drain all CQs
    // while their original devices are live, before retiring any queue.
    for (uint8_t cq = 0; cq < owner.num_hw_cqs(); ++cq) {
        owner.impl().mesh_command_queue_base(cq).wait_for_completion(false);
    }
    for (uint8_t cq = 0; cq < owner.num_hw_cqs(); ++cq) {
        auto& queue = owner.impl().mesh_command_queue_base(cq);
        queue.finish_and_reset_in_use();
        ASSERT_FALSE(queue.in_use());
    }
}

// The parent mesh retains physical Devices while the owning submesh is withdrawn.
class MeshOwnedL1PinLifetimeTest : public L1AllocationPinTest, public ::testing::WithParamInterface<bool> {
protected:
    void drain_before_physical_close() {
        ASSERT_NO_FATAL_FAILURE(drain_mesh_before_physical_close(*owned_mesh));
        ASSERT_NO_FATAL_FAILURE(drain_mesh_before_physical_close(*mesh));
    }

    using Pin = AllocatorImpl::L1AllocationPin;
    using Inspection = Pin::Inspection;

    void SetUp() override {
        L1AllocationPinTest::SetUp();
        if (HasFatalFailure()) {
            return;
        }
        owned_mesh = make_owner_mesh();
    }

    void TearDown() override {
        // Keep actual physical Device ownership with the parent until every
        // withdrawn child mesh and late allocation in this fixture is gone.
        if (owned_mesh) {
            for (auto* device : mesh->get_devices()) {
                if (!device->is_initialized()) {
                    for (auto* member : mesh->get_devices()) {
                        if (member->is_initialized()) {
                            EXPECT_TRUE(member->close());
                        }
                    }
                    break;
                }
            }
            EXPECT_TRUE(owned_mesh->close());
            owned_mesh.reset();
        }
        L1AllocationPinTest::TearDown();
    }

    std::shared_ptr<distributed::MeshDevice> make_owner_mesh() {
        auto result = mesh->create_submesh(distributed::MeshShape{1, 2});
        if (GetParam()) {
            const auto manager = result->create_sub_device_manager(
                {SubDevice(std::array{CoreRangeSet(CoreRange({0, 0}, {1, 0}))})}, 4 * 1024);
            result->load_sub_device_manager(manager);
        }
        return result;
    }

    AllocatorImpl& allocator(distributed::MeshDevice& device) {
        return GetParam() ? *device.allocator_impl(SubDeviceId{0}) : *device.allocator_impl();
    }

    std::shared_ptr<distributed::MeshBuffer> allocate(distributed::MeshDevice& device) {
        const BufferShardingArgs sharding(
            ShardSpecBuffer(
                CoreRangeSet(CoreRange({0, 0}, {1, 0})),
                std::array<uint32_t, 2>{32, 32},
                ShardOrientation::ROW_MAJOR,
                std::array<uint32_t, 2>{32, 32},
                std::array<uint32_t, 2>{2, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
        const distributed::DeviceLocalBufferConfig local{
            .page_size = 1024,
            .buffer_type = BufferType::L1,
            .sharding_args = sharding,
            .sub_device_id = GetParam() ? std::optional<SubDeviceId>{SubDeviceId{0}} : std::nullopt,
        };
        return distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local, &device);
    }

    std::vector<std::vector<std::pair<DeviceAddr, DeviceAddr>>> physical_ranges() {
        std::vector<std::vector<std::pair<DeviceAddr, DeviceAddr>>> result;
        for (auto* device : mesh->get_devices()) {
            result.push_back(device->allocator_impl()->get_l1_allocated_ranges());
        }
        return result;
    }

    // Observes an actual owning Buffer destructor and pauses that destructor.
    // There is no IGraphHooks interception or deallocation/allocation bypass.
    struct BackingDeallocationBarrier final : IGraphProcessor {
        explicit BackingDeallocationBarrier(Buffer* backing) :
            backing(backing), resume(released.get_future().share()) {}
        bool is_capture_processor() const override { return false; }
        void track_deallocate(Buffer* buffer) override {
            if (buffer != backing || observed.exchange(true, std::memory_order_acq_rel)) {
                return;
            }
            entered.set_value();
            if (resume.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                timed_out.store(true, std::memory_order_release);
            }
        }
        Buffer* const backing;
        std::promise<void> entered;
        std::promise<void> released;
        std::shared_future<void> resume;
        std::atomic<bool> observed{false};
        std::atomic<bool> timed_out{false};
    };

    void expect_close_drains_last_release(bool last_owner_is_inspection) {
        auto allocation = allocate(*owned_mesh);
        std::weak_ptr<distributed::MeshBuffer> retained_mesh = allocation;
        std::weak_ptr<Buffer> retained_backing = allocation->get_backing_buffer()->shared_from_this();
        auto barrier = std::make_shared<BackingDeallocationBarrier>(allocation->get_backing_buffer());
        auto entered = barrier->entered.get_future();
        std::optional<Pin> pin;
        std::optional<Inspection> inspection;
        ASSERT_NO_THROW(pin.emplace(
            allocator(*owned_mesh)
                .pin_l1(allocation, distributed::MeshCoordinate{0, 1}, CoreCoord{0, 0}, BufferRegion{0, 32})));
        if (last_owner_is_inspection) {
            inspection = pin->view().inspect();
            ASSERT_TRUE(inspection.has_value());
            pin.reset();
        }
        // A separate real allocation witnesses revocation of this same owner.
        // Its strong pin remains alive, so an empty View cannot mean that the
        // witness State expired. No Inspection survives a full expression.
        auto witness_allocation = allocate(*owned_mesh);
        std::optional<Pin> witness_pin;
        ASSERT_NO_THROW(witness_pin.emplace(
            allocator(*owned_mesh)
                .pin_l1(witness_allocation, distributed::MeshCoordinate{0, 0}, CoreCoord{0, 0}, BufferRegion{0, 32})));
        const auto witness_view = witness_pin->view();
        ASSERT_TRUE(witness_pin->live());
        ASSERT_TRUE(witness_view.inspect().has_value());
        allocation.reset();
        auto release = std::async(
            std::launch::async, [pin = std::move(pin), inspection = std::move(inspection), barrier]() mutable {
                auto& tracker = GraphTracker::instance();
                tracker.push_processor(barrier);
                inspection.reset();
                pin.reset();
                tracker.pop_processor();
            });
        const auto entered_status = entered.wait_for(std::chrono::seconds(5));
        EXPECT_EQ(entered_status, std::future_status::ready);
        if (entered_status != std::future_status::ready) {
            barrier->released.set_value();
            EXPECT_EQ(release.wait_for(std::chrono::seconds(5)), std::future_status::ready);
            EXPECT_NO_THROW(release.get());
            return;
        }
        std::promise<void> close_started;
        auto started = close_started.get_future();
        auto close = std::async(std::launch::async, [&, owner = owned_mesh] {
            close_started.set_value();
            return owner->close();
        });
        EXPECT_EQ(started.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        const auto withdrawal_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        bool withdrawal_observed = false;
        do {
            // The temporary Inspection, when present, is destroyed here before
            // yielding. Holding the first allocation's Inspection would prevent
            // its last release from reaching the already observed destructor.
            if (!witness_view.inspect().has_value()) {
                withdrawal_observed = true;
                break;
            }
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < withdrawal_deadline);
        EXPECT_TRUE(withdrawal_observed) << "Owner close did not revoke the independently retained real pin";
        EXPECT_FALSE(witness_pin->live());
        // Revocation has been observed while the first real backing destructor
        // remains paused. Close must still be draining that active release.
        EXPECT_FALSE(barrier->timed_out.load(std::memory_order_acquire));
        EXPECT_EQ(close.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
        // No fatal assertion may bypass release and joining after threads start.
        barrier->released.set_value();
        EXPECT_EQ(release.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_NO_THROW(release.get());
        EXPECT_EQ(close.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_TRUE(close.get());
        EXPECT_FALSE(barrier->timed_out.load(std::memory_order_acquire));
        EXPECT_TRUE(retained_mesh.expired());
        EXPECT_TRUE(retained_backing.expired());
        EXPECT_FALSE(witness_view.inspect().has_value());
        EXPECT_NO_THROW(witness_pin.reset());
        EXPECT_NO_THROW(witness_allocation.reset());
        for (auto* device : mesh->get_devices()) {
            EXPECT_TRUE(device->is_initialized());
        }
    }

    void expect_late_release_preserves_reused_mirror(bool retain_pin) {
        const auto initial_ranges = physical_ranges();
        auto old_allocation = allocate(*owned_mesh);
        const auto old_address = old_allocation->address();
        std::weak_ptr<Buffer> old_backing = old_allocation->get_backing_buffer()->shared_from_this();
        std::optional<Pin> old_pin;
        std::optional<Inspection> old_inspection;
        if (retain_pin) {
            ASSERT_NO_THROW(old_pin.emplace(
                allocator(*owned_mesh)
                    .pin_l1(old_allocation, distributed::MeshCoordinate{0, 1}, CoreCoord{0, 0}, BufferRegion{32, 64})));
            old_inspection = old_pin->view().inspect();
            ASSERT_TRUE(old_inspection.has_value());
        }
        ASSERT_TRUE(owned_mesh->close());
        for (auto* device : mesh->get_devices()) {
            ASSERT_TRUE(device->is_initialized());
        }
        if (retain_pin) {
            EXPECT_FALSE(old_pin->live());
            EXPECT_FALSE(old_inspection->live());
            EXPECT_FALSE(old_pin->view().inspect().has_value());
        }

        auto replacement_mesh = make_owner_mesh();
        auto replacement = allocate(*replacement_mesh);
        ASSERT_EQ(replacement->address(), old_address)
            << "A fresh identical owner must exercise reuse of the old reservation address";
        auto* replacement_backing = replacement->get_backing_buffer();
        auto& replacement_allocator = allocator(*replacement_mesh);
        const auto before_buffers = replacement_allocator.get_allocated_buffers();
        const auto before_statistics = replacement_allocator.get_statistics(BufferType::L1);
        const auto before_ranges = physical_ranges();
        for (const auto& ranges : before_ranges) {
            EXPECT_TRUE(std::any_of(ranges.begin(), ranges.end(), [old_address](const auto& range) {
                return range.first == old_address;
            }));
        }
        EXPECT_NO_THROW(old_pin.reset());
        EXPECT_EQ(physical_ranges(), before_ranges);
        EXPECT_NO_THROW(old_inspection.reset());
        EXPECT_EQ(physical_ranges(), before_ranges);
        EXPECT_NO_THROW(old_allocation.reset());
        EXPECT_TRUE(old_backing.expired());
        EXPECT_EQ(physical_ranges(), before_ranges);
        EXPECT_EQ(replacement_allocator.get_allocated_buffers(), before_buffers);
        const auto after_statistics = replacement_allocator.get_statistics(BufferType::L1);
        EXPECT_EQ(after_statistics.total_allocated_bytes, before_statistics.total_allocated_bytes);
        EXPECT_EQ(after_statistics.total_free_bytes, before_statistics.total_free_bytes);
        EXPECT_TRUE(replacement->is_allocated());
        EXPECT_TRUE(replacement_backing->is_allocated());
        for (const auto coordinate : {distributed::MeshCoordinate{0, 0}, distributed::MeshCoordinate{0, 1}}) {
            EXPECT_TRUE(replacement->get_device_buffer(coordinate)->is_allocated());
        }
        EXPECT_NO_THROW(replacement->deallocate());
        EXPECT_EQ(physical_ranges(), initial_ranges);
        EXPECT_TRUE(replacement_mesh->close());
    }

    std::shared_ptr<distributed::MeshDevice> owned_mesh;
};

TEST_P(MeshOwnedL1PinLifetimeTest, OwnerCloseInvalidatesExistingPinInspectionAndViewBeforeLateDestruction) {
    auto allocation = allocate(*owned_mesh);
    std::weak_ptr<distributed::MeshBuffer> retained = allocation;
    std::weak_ptr<Buffer> backing = allocation->get_backing_buffer()->shared_from_this();
    std::optional<Pin> pin;
    ASSERT_NO_THROW(pin.emplace(
        allocator(*owned_mesh)
            .pin_l1(allocation, distributed::MeshCoordinate{0, 1}, CoreCoord{1, 0}, BufferRegion{64, 128})));
    const auto view = pin->view();
    auto inspection = view.inspect();
    ASSERT_TRUE(inspection.has_value());
    ASSERT_TRUE(pin->live());
    ASSERT_TRUE(inspection->live());
    ASSERT_TRUE(owned_mesh->close());
    for (auto* device : mesh->get_devices()) {
        EXPECT_TRUE(device->is_initialized());
    }
    EXPECT_FALSE(pin->live());
    EXPECT_FALSE(inspection->live());
    EXPECT_FALSE(view.inspect().has_value());
    EXPECT_TRUE(owned_mesh->close());
    EXPECT_NO_THROW(pin.reset());
    EXPECT_NO_THROW(inspection.reset());
    EXPECT_NO_THROW(allocation.reset());
    EXPECT_TRUE(retained.expired());
    EXPECT_TRUE(backing.expired());
}

TEST_P(MeshOwnedL1PinLifetimeTest, PhysicalDeviceCloseInvalidatesMeshOwnedPinAndOldInspection) {
    auto allocation = allocate(*owned_mesh);
    const distributed::MeshCoordinate coordinate{0, 1};
    auto* physical = mesh->impl().get_device(coordinate);
    const auto members = mesh->get_devices();
    std::optional<Pin> pin;
    ASSERT_NO_THROW(
        pin.emplace(allocator(*owned_mesh).pin_l1(allocation, coordinate, CoreCoord{0, 0}, BufferRegion{0, 32})));
    const auto view = pin->view();
    auto inspection = view.inspect();
    ASSERT_TRUE(inspection.has_value());
    ASSERT_NO_FATAL_FAILURE(drain_before_physical_close());
    ASSERT_TRUE(physical->close());
    EXPECT_FALSE(pin->live());
    EXPECT_FALSE(inspection->live());
    EXPECT_FALSE(view.inspect().has_value());
    // Uniform physical member state is an existing MeshDevice teardown
    // prerequisite. Do not query a mixed-state MeshDevice through Buffer.
    for (auto* member : members) {
        if (member != physical && member->is_initialized()) {
            EXPECT_TRUE(member->close());
        }
    }
    EXPECT_NO_THROW(pin.reset());
    EXPECT_NO_THROW(inspection.reset());
    EXPECT_NO_THROW(allocation.reset());
}

TEST_P(MeshOwnedL1PinLifetimeTest, OwnerCloseDrainsFinalPinBackingDeallocationOutsideAllocatorLock) {
    expect_close_drains_last_release(false);
}

TEST_P(MeshOwnedL1PinLifetimeTest, OwnerCloseDrainsFinalInspectionBackingDeallocationOutsideAllocatorLock) {
    expect_close_drains_last_release(true);
}

TEST_P(MeshOwnedL1PinLifetimeTest, WithdrawnOwnerLateBufferReleaseDoesNotUnmirrorNewAllocationAtSameAddress) {
    expect_late_release_preserves_reused_mirror(false);
}

TEST_P(MeshOwnedL1PinLifetimeTest, WithdrawnPinAndInspectionLateReleasePreserveReusedMirrorReservation) {
    expect_late_release_preserves_reused_mirror(true);
}

INSTANTIATE_TEST_SUITE_P(
    BackingOwner,
    MeshOwnedL1PinLifetimeTest,
    ::testing::Values(false, true),
    [](const ::testing::TestParamInfo<bool>& info) { return info.param ? "Subdevice" : "Default"; });

class MeshL1MirrorTest : public L1AllocationPinTest {
protected:
    using Ranges = std::vector<std::pair<DeviceAddr, DeviceAddr>>;

    struct Snapshot {
        AllocatorImpl* allocator;
        std::unordered_set<Buffer*> buffers;
        Statistics statistics;
        Ranges ranges;
        std::vector<Ranges> banks;
        std::vector<std::optional<DeviceAddr>> lowest;
    };

    struct Reservation {
        CoreCoord core;
        DeviceAddr address;
        DeviceAddr size;
    };

    void SetUp() override {
        L1AllocationPinTest::SetUp();
        if (HasFatalFailure()) {
            return;
        }
        for (auto* device : mesh->get_devices()) {
            auto initial = snapshot(*device->allocator_impl(), true);
            ASSERT_TRUE(initial.ranges.empty());
            ASSERT_EQ(initial.statistics.total_allocated_bytes, 0u);
            ASSERT_EQ(initial.statistics.total_free_bytes, initial.statistics.total_allocatable_size_bytes);
            ASSERT_EQ(initial.statistics.largest_free_block_bytes, initial.statistics.total_free_bytes);
            for (const auto& bank : initial.banks) {
                ASSERT_TRUE(bank.empty());
            }
            initial_physical.push_back(std::move(initial));
        }
    }

    void TearDown() override {
        // Loading a subdevice manager marks its mock CQ in use. Drain every
        // parent/child queue before resetting any shared physical event epoch,
        // then close the real child owners without overlapping CQ ownership.
        std::vector<distributed::MeshCommandQueueBase*> queues;
        const auto append_queues = [&queues](distributed::MeshDevice& owner) {
            for (uint8_t cq = 0; cq < owner.num_hw_cqs(); ++cq) {
                queues.push_back(&owner.impl().mesh_command_queue_base(cq));
            }
        };
        if (mesh) {
            append_queues(*mesh);
        }
        for (const auto& child : children) {
            append_queues(*child);
        }
        for (auto* queue : queues) {
            queue->wait_for_completion(false);
        }
        for (auto* queue : queues) {
            queue->finish_and_reset_in_use();
            EXPECT_FALSE(queue->in_use());
        }
        for (auto it = children.rbegin(); it != children.rend(); ++it) {
            EXPECT_TRUE((*it)->close());
        }
        children.clear();
        L1AllocationPinTest::TearDown();
    }

    static Ranges normalize(Ranges ranges) {
        std::sort(ranges.begin(), ranges.end());
        Ranges result;
        for (const auto& [begin, end] : ranges) {
            if (result.empty() || begin > result.back().second) {
                result.emplace_back(begin, end);
            } else {
                result.back().second = std::max(result.back().second, end);
            }
        }
        return result;
    }

    Snapshot snapshot(AllocatorImpl& allocator, bool physical = false) {
        Snapshot result{
            &allocator,
            allocator.get_allocated_buffers(),
            allocator.get_statistics(BufferType::L1),
            allocator.get_l1_allocated_ranges(),
            {},
            {}};
        if (physical) {
            for (const auto bank : allocator.l1_bank_ids()) {
                result.banks.push_back(allocator.get_l1_allocated_ranges(bank));
                result.lowest.push_back(allocator.get_lowest_occupied_l1_address(*bank));
            }
        }
        return result;
    }

    std::vector<Snapshot> physical_snapshot() {
        std::vector<Snapshot> result;
        for (auto* device : mesh->get_devices()) {
            result.push_back(snapshot(*device->allocator_impl(), true));
        }
        return result;
    }

    void expect_unchanged(const Snapshot& expected) {
        SCOPED_TRACE(expected.allocator);
        const auto current = snapshot(*expected.allocator, !expected.banks.empty());
        EXPECT_EQ(current.buffers, expected.buffers);
        EXPECT_EQ(current.statistics.total_allocatable_size_bytes, expected.statistics.total_allocatable_size_bytes);
        EXPECT_EQ(current.statistics.total_allocated_bytes, expected.statistics.total_allocated_bytes);
        EXPECT_EQ(current.statistics.total_free_bytes, expected.statistics.total_free_bytes);
        EXPECT_EQ(current.statistics.largest_free_block_bytes, expected.statistics.largest_free_block_bytes);
        EXPECT_EQ(current.ranges, expected.ranges);
        EXPECT_EQ(current.banks, expected.banks);
        EXPECT_EQ(current.lowest, expected.lowest);
    }

    void expect_unchanged(const std::vector<Snapshot>& expected) {
        for (const auto& original : expected) {
            expect_unchanged(original);
        }
    }

    void load_groups(distributed::MeshDevice& owner, const std::vector<CoreCoord>& cores) {
        std::vector<SubDevice> groups;
        for (const auto& core : cores) {
            groups.emplace_back(std::array{CoreRangeSet(CoreRange(core))});
        }
        const auto manager = owner.create_sub_device_manager(groups, 4 * 1024);
        owner.load_sub_device_manager(manager);
    }

    std::shared_ptr<distributed::MeshDevice> make_owner(
        const distributed::MeshShape& shape, const distributed::MeshCoordinate& offset) {
        auto child = mesh->create_submesh(shape, offset);
        children.push_back(child);
        load_groups(*child, {{0, 0}});
        return child;
    }

    std::shared_ptr<distributed::MeshBuffer> allocate(
        distributed::MeshDevice& owner, SubDeviceId subdevice, CoreCoord core, uint32_t bytes) {
        const uint32_t pages = bytes / 1024;
        const BufferShardingArgs sharding(
            ShardSpecBuffer(
                CoreRangeSet(CoreRange(core)),
                std::array<uint32_t, 2>{pages, 1},
                ShardOrientation::ROW_MAJOR,
                std::array<uint32_t, 2>{1, 1},
                std::array<uint32_t, 2>{pages, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
        const distributed::DeviceLocalBufferConfig local{
            .page_size = 1024,
            .buffer_type = BufferType::L1,
            .sharding_args = sharding,
            .bottom_up = true,
            .sub_device_id = subdevice,
        };
        return distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{bytes}, local, &owner);
    }

    void expect_physical_reservations(const std::vector<Reservation>& reservations) {
        for (const auto& initial : initial_physical) {
            auto& allocator = *initial.allocator;
            SCOPED_TRACE(&allocator);
            // Children are non-owning projections, never new Buffer allocation owners.
            EXPECT_EQ(allocator.get_allocated_buffers(), initial.buffers);
            Ranges global;
            std::vector<Ranges> banks(initial.banks.size());
            for (const auto& reservation : reservations) {
                const auto& ids = allocator.get_bank_ids_from_logical_core(BufferType::L1, reservation.core);
                ASSERT_EQ(ids.size(), 1u);
                ASSERT_LT(ids.front(), banks.size());
                const auto range = std::pair{reservation.address, reservation.address + reservation.size};
                global.push_back(range);
                banks[ids.front()].push_back(range);
            }
            global = normalize(std::move(global));
            EXPECT_EQ(allocator.get_l1_allocated_ranges(), global);
            for (const auto bank : allocator.l1_bank_ids()) {
                SCOPED_TRACE(*bank);
                const auto expected = normalize(std::move(banks.at(*bank)));
                EXPECT_EQ(allocator.get_l1_allocated_ranges(bank), expected);
                const std::optional<DeviceAddr> lowest =
                    expected.empty() ? std::nullopt : std::make_optional(expected.front().first);
                EXPECT_EQ(allocator.get_lowest_occupied_l1_address(*bank), lowest);
            }

            // The agreed reporting contract is the union in the active L1 aperture;
            // overlapping addresses on disjoint cores consume reporting bytes once.
            const DeviceAddr base = allocator.get_base_allocator_addr(HalMemType::L1);
            const DeviceAddr limit = base + initial.statistics.total_allocatable_size_bytes;
            DeviceAddr cursor = base;
            size_t allocated = 0;
            size_t largest_free = 0;
            for (const auto& [begin, end] : global) {
                ASSERT_GE(begin, cursor);
                ASSERT_LE(end, limit);
                largest_free = std::max(largest_free, static_cast<size_t>(begin - cursor));
                allocated += end - begin;
                cursor = end;
            }
            largest_free = std::max(largest_free, static_cast<size_t>(limit - cursor));
            const auto stats = allocator.get_statistics(BufferType::L1);
            EXPECT_EQ(stats.total_allocatable_size_bytes, initial.statistics.total_allocatable_size_bytes);
            EXPECT_EQ(stats.total_allocated_bytes, allocated);
            EXPECT_EQ(stats.total_free_bytes, initial.statistics.total_allocatable_size_bytes - allocated);
            EXPECT_EQ(stats.largest_free_block_bytes, largest_free);
        }
    }

    std::vector<Snapshot> initial_physical;
    std::vector<std::shared_ptr<distributed::MeshDevice>> children;
};

class DisjointSubdeviceL1MirrorTest : public MeshL1MirrorTest, public ::testing::WithParamInterface<bool> {
protected:
    void SetUp() override {
        MeshL1MirrorTest::SetUp();
        if (!HasFatalFailure()) {
            load_groups(*mesh, {{0, 0}, {1, 0}});
        }
    }
};

TEST_P(DisjointSubdeviceL1MirrorTest, EqualStartDifferentSizesRetainTheSurvivorOnEachPhysicalCore) {
    auto& first_owner = *mesh->allocator_impl(SubDeviceId{0});
    auto& second_owner = *mesh->allocator_impl(SubDeviceId{1});
    const auto initial_first = snapshot(first_owner);
    const auto initial_second = snapshot(second_owner);
    const auto initial_default = snapshot(*mesh->allocator_impl());
    auto first = allocate(*mesh, SubDeviceId{0}, {0, 0}, 1024);
    auto second = allocate(*mesh, SubDeviceId{1}, {1, 0}, 2048);
    ASSERT_NE(first->get_backing_buffer(), nullptr);
    ASSERT_NE(second->get_backing_buffer(), nullptr);
    ASSERT_EQ(first->get_backing_buffer()->aligned_size_per_bank(), 1024u);
    ASSERT_EQ(second->get_backing_buffer()->aligned_size_per_bank(), 2048u);
    ASSERT_EQ(first->address(), second->address());
    const auto base = first->address();
    EXPECT_TRUE(first_owner.get_allocated_buffers().contains(first->get_backing_buffer()));
    EXPECT_TRUE(second_owner.get_allocated_buffers().contains(second->get_backing_buffer()));
    ASSERT_NO_FATAL_FAILURE(expect_physical_reservations({{{0, 0}, base, 1024}, {{1, 0}, base, 2048}}));
    if (GetParam()) {
        const auto survivor = snapshot(first_owner);
        second.reset();
        expect_unchanged(survivor);
        expect_unchanged(initial_second);
        ASSERT_NO_FATAL_FAILURE(expect_physical_reservations({{{0, 0}, base, 1024}}));
        first.reset();
    } else {
        const auto survivor = snapshot(second_owner);
        first.reset();
        expect_unchanged(survivor);
        expect_unchanged(initial_first);
        ASSERT_NO_FATAL_FAILURE(expect_physical_reservations({{{1, 0}, base, 2048}}));
        second.reset();
    }
    expect_unchanged(initial_first);
    expect_unchanged(initial_second);
    expect_unchanged(initial_default);
    expect_unchanged(initial_physical);
}

TEST_P(DisjointSubdeviceL1MirrorTest, PartiallyOverlappingRangesRetainTheSurvivorAndItsRealPrefix) {
    auto& first_owner = *mesh->allocator_impl(SubDeviceId{0});
    auto& second_owner = *mesh->allocator_impl(SubDeviceId{1});
    const auto initial_first = snapshot(first_owner);
    const auto initial_second = snapshot(second_owner);
    const auto initial_default = snapshot(*mesh->allocator_impl());
    // Every range comes from an owning factory. The prefix places the second
    // target one page later without an explicit-address view or raw bank hook.
    auto prefix = allocate(*mesh, SubDeviceId{1}, {1, 0}, 1024);
    const auto prefix_only = snapshot(second_owner);
    auto first = allocate(*mesh, SubDeviceId{0}, {0, 0}, 2048);
    auto second = allocate(*mesh, SubDeviceId{1}, {1, 0}, 2048);
    const auto base = first->address();
    ASSERT_EQ(prefix->address(), base);
    ASSERT_EQ(second->address(), base + 1024);
    ASSERT_EQ(first->get_backing_buffer()->aligned_size_per_bank(), 2048u);
    ASSERT_EQ(second->get_backing_buffer()->aligned_size_per_bank(), 2048u);
    ASSERT_NO_FATAL_FAILURE(
        expect_physical_reservations({{{0, 0}, base, 2048}, {{1, 0}, base, 1024}, {{1, 0}, base + 1024, 2048}}));
    if (GetParam()) {
        const auto survivor = snapshot(first_owner);
        second.reset();
        expect_unchanged(survivor);
        expect_unchanged(prefix_only);
        ASSERT_NO_FATAL_FAILURE(expect_physical_reservations({{{0, 0}, base, 2048}, {{1, 0}, base, 1024}}));
        first.reset();
    } else {
        const auto survivor = snapshot(second_owner);
        first.reset();
        expect_unchanged(survivor);
        expect_unchanged(initial_first);
        ASSERT_NO_FATAL_FAILURE(expect_physical_reservations({{{1, 0}, base, 1024}, {{1, 0}, base + 1024, 2048}}));
        second.reset();
    }
    expect_unchanged(prefix_only);
    ASSERT_NO_FATAL_FAILURE(expect_physical_reservations({{{1, 0}, base, 1024}}));
    prefix.reset();
    expect_unchanged(initial_first);
    expect_unchanged(initial_second);
    expect_unchanged(initial_default);
    expect_unchanged(initial_physical);
}

INSTANTIATE_TEST_SUITE_P(
    ReleaseOrder,
    DisjointSubdeviceL1MirrorTest,
    ::testing::Values(false, true),
    [](const ::testing::TestParamInfo<bool>& info) { return info.param ? "SecondThenFirst" : "FirstThenSecond"; });

TEST_F(MeshL1MirrorTest, DifferentLiveBackingOnTheSameCoreRejectsWithoutChangingEitherOwner) {
    load_groups(*mesh, {{0, 0}});
    auto other = make_owner(distributed::MeshShape{1, 2}, distributed::MeshCoordinate{0, 0});
    auto& target_owner = *mesh->allocator_impl(SubDeviceId{0});
    auto& other_owner = *other->allocator_impl(SubDeviceId{0});
    ASSERT_EQ(
        target_owner.get_base_allocator_addr(HalMemType::L1), other_owner.get_base_allocator_addr(HalMemType::L1));
    auto existing = allocate(*other, SubDeviceId{0}, {0, 0}, 4096);
    const auto target_before = snapshot(target_owner);
    const auto other_before = snapshot(other_owner);
    const auto target_default = snapshot(*mesh->allocator_impl());
    const auto other_default = snapshot(*other->allocator_impl());
    const auto physical_before = physical_snapshot();
    std::shared_ptr<distributed::MeshBuffer> rejected;
    EXPECT_THROW(rejected = allocate(*mesh, SubDeviceId{0}, {0, 0}, 4096), std::exception);
    EXPECT_EQ(rejected, nullptr);
    expect_unchanged(target_before);
    expect_unchanged(other_before);
    expect_unchanged(target_default);
    expect_unchanged(other_default);
    expect_unchanged(physical_before);
    EXPECT_TRUE(existing->get_backing_buffer()->is_allocated());
    rejected.reset();
    existing.reset();
    expect_unchanged(initial_physical);
}

TEST_F(MeshL1MirrorTest, ConflictOnTheSecondPhysicalDeviceRollsBackEarlierMirrorsAndBacking) {
    load_groups(*mesh, {{0, 0}});
    auto other = make_owner(distributed::MeshShape{1, 1}, distributed::MeshCoordinate{0, 1});
    ASSERT_EQ(other->get_devices().size(), 1u);
    ASSERT_EQ(other->get_devices().front(), mesh->get_device(distributed::MeshCoordinate{0, 1}));
    auto& target_owner = *mesh->allocator_impl(SubDeviceId{0});
    auto& other_owner = *other->allocator_impl(SubDeviceId{0});
    const auto base = target_owner.get_base_allocator_addr(HalMemType::L1);
    ASSERT_EQ(base, other_owner.get_base_allocator_addr(HalMemType::L1));
    auto prefix = allocate(*other, SubDeviceId{0}, {0, 0}, 1024);
    auto blocker = allocate(*other, SubDeviceId{0}, {0, 0}, 2048);
    ASSERT_EQ(prefix->address(), base);
    ASSERT_EQ(blocker->address(), base + 1024);
    prefix.reset();
    const auto target_before = snapshot(target_owner);
    const auto other_before = snapshot(other_owner);
    const auto target_default = snapshot(*mesh->allocator_impl());
    const auto other_default = snapshot(*other->allocator_impl());
    const auto physical_before = physical_snapshot();
    // The 4 KiB target fills its entire subdevice aperture. Its first local
    // coordinate is free, while the second overlaps the real blocker's middle.
    // There is no legal alternate address for placement to choose.
    std::shared_ptr<distributed::MeshBuffer> rejected;
    EXPECT_THROW(rejected = allocate(*mesh, SubDeviceId{0}, {0, 0}, 4096), std::exception);
    EXPECT_EQ(rejected, nullptr);
    expect_unchanged(target_before);
    expect_unchanged(other_before);
    expect_unchanged(target_default);
    expect_unchanged(other_default);
    expect_unchanged(physical_before);
    EXPECT_TRUE(blocker->get_backing_buffer()->is_allocated());
    rejected.reset();
    blocker.reset();
    expect_unchanged(initial_physical);
    auto retry = allocate(*mesh, SubDeviceId{0}, {0, 0}, 4096);
    ASSERT_EQ(retry->address(), base);
    ASSERT_NO_FATAL_FAILURE(expect_physical_reservations({{{0, 0}, base, 4096}}));
    retry.reset();
    expect_unchanged(target_before);
    expect_unchanged(initial_physical);
}

TEST_F(MeshL1MirrorTest, PersistentAllocationRejectsOverlappingMirrorAndAllowsADisjointCore) {
    load_groups(*mesh, {{0, 0}, {1, 0}});
    auto& target_owner = *mesh->allocator_impl(SubDeviceId{0});
    auto& other_owner = *mesh->allocator_impl(SubDeviceId{1});
    auto& physical = *mesh->get_devices().front()->allocator_impl();
    auto& arena = physical.persistent_l1();
    const CoreRangeSet first_core(CoreRange(CoreCoord{0, 0}));
    const auto initial_arena = arena.occupied_ranges();
    const auto persistent = arena.allocate(first_core, 1024, physical.get_alignment(BufferType::L1));
    ASSERT_EQ(persistent.address, target_owner.get_base_allocator_addr(HalMemType::L1));
    ASSERT_EQ(persistent.address, other_owner.get_base_allocator_addr(HalMemType::L1));
    const auto target_before = snapshot(target_owner);
    const auto other_before = snapshot(other_owner);
    const auto default_before = snapshot(*mesh->allocator_impl());
    const auto physical_before = physical_snapshot();
    const auto arena_before = arena.occupied_ranges();
    std::shared_ptr<distributed::MeshBuffer> rejected;
    EXPECT_THROW(rejected = allocate(*mesh, SubDeviceId{0}, {0, 0}, 4096), std::exception);
    EXPECT_EQ(rejected, nullptr);
    expect_unchanged(target_before);
    expect_unchanged(other_before);
    expect_unchanged(default_before);
    expect_unchanged(physical_before);
    EXPECT_EQ(arena.occupied_ranges(), arena_before);
    rejected.reset();

    // The same numerical address is legal on the other subdevice's core.
    auto disjoint = allocate(*mesh, SubDeviceId{1}, {1, 0}, 4096);
    ASSERT_EQ(disjoint->address(), persistent.address);
    EXPECT_TRUE(disjoint->get_backing_buffer()->is_allocated());
    disjoint.reset();
    expect_unchanged(other_before);
    expect_unchanged(physical_before);
    EXPECT_EQ(arena.occupied_ranges(), arena_before);
    EXPECT_NO_THROW(arena.deallocate(persistent.id));
    EXPECT_EQ(arena.occupied_ranges(), initial_arena);
    expect_unchanged(initial_physical);
}

TEST_F(MeshL1MirrorTest, MirrorSealsOnlyItsPhysicalCoreAndLastReleaseRestoresPersistentAllocation) {
    load_groups(*mesh, {{0, 0}, {1, 0}});
    auto allocation = allocate(*mesh, SubDeviceId{0}, {0, 0}, 1024);
    const auto address = allocation->address();
    const auto mirrored = physical_snapshot();
    const CoreRangeSet first_core(CoreRange(CoreCoord{0, 0}));
    const CoreRangeSet second_core(CoreRange(CoreCoord{1, 0}));
    for (auto* device : mesh->get_devices()) {
        auto& allocator = *device->allocator_impl();
        auto& arena = allocator.persistent_l1();
        const auto alignment = allocator.get_alignment(BufferType::L1);
        const auto initial_arena = arena.occupied_ranges();
        uint64_t unexpected_id = 0;
        EXPECT_THROW(unexpected_id = arena.allocate(first_core, 1024, alignment).id, std::exception);
        if (unexpected_id != 0) {
            arena.deallocate(unexpected_id);
        }
        EXPECT_EQ(arena.occupied_ranges(), initial_arena);
        const auto disjoint = arena.allocate(second_core, 1024, alignment);
        EXPECT_EQ(disjoint.address, address);
        EXPECT_NO_THROW(arena.deallocate(disjoint.id));
        EXPECT_EQ(arena.occupied_ranges(), initial_arena);
    }
    expect_unchanged(mirrored);
    allocation.reset();
    expect_unchanged(initial_physical);
    for (auto* device : mesh->get_devices()) {
        auto& allocator = *device->allocator_impl();
        auto& arena = allocator.persistent_l1();
        const auto initial_arena = arena.occupied_ranges();
        const auto reclaimed = arena.allocate(first_core, 1024, allocator.get_alignment(BufferType::L1));
        EXPECT_EQ(reclaimed.address, address);
        EXPECT_NO_THROW(arena.deallocate(reclaimed.id));
        EXPECT_EQ(arena.occupied_ranges(), initial_arena);
    }
}

TEST_P(MeshOwnedL1AllocationPinTest, NoPinExplicitBackingReleaseRestoresMirrorsBeforeLateMeshDestruction) {
    const auto initial = snapshot();
    auto allocation = allocate_mesh();
    auto* backing = allocation->get_backing_buffer();
    ASSERT_NE(backing, nullptr);
    const auto address = allocation->address();
    ASSERT_NO_THROW(backing->impl().deallocate(*backing));
    EXPECT_FALSE(backing->is_allocated());
    EXPECT_FALSE(allocation->is_allocated());
    expect_unchanged(initial);
    auto replacement = allocate_mesh();
    ASSERT_EQ(replacement->address(), address);
    const auto replacement_live = snapshot();
    EXPECT_NO_THROW(allocation.reset());
    expect_unchanged(replacement_live);
    EXPECT_TRUE(replacement->get_backing_buffer()->is_allocated());
    EXPECT_NO_THROW(replacement.reset());
    expect_unchanged(initial);
}

class ScopedMeshReleaseProcessor {
public:
    explicit ScopedMeshReleaseProcessor(const std::shared_ptr<IGraphProcessor>& processor) {
        GraphTracker::instance().push_processor(processor);
    }
    ~ScopedMeshReleaseProcessor() { GraphTracker::instance().pop_processor(); }
    ScopedMeshReleaseProcessor(const ScopedMeshReleaseProcessor&) = delete;
    ScopedMeshReleaseProcessor& operator=(const ScopedMeshReleaseProcessor&) = delete;
};

// Observe the real provider's existing region through an independent read-only
// mapping. This neither replaces nor retains Device's provider. In a broken
// candidate, an early Device close cannot leave the observer with its raw pointer.
class MeshReleaseShmObservation {
public:
    explicit MeshReleaseShmObservation(const SharedMemoryStatsProvider& provider) {
        const auto name = "/tt_device_" + std::to_string(provider.asic_id()) + "_memory";
        const int fd = shm_open(name.c_str(), O_RDONLY, 0);
        if (fd < 0) {
            throw std::runtime_error("Cannot open the actual Device SHM region for observation");
        }
        void* mapping = mmap(nullptr, sizeof(DeviceMemoryRegion), PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (mapping == MAP_FAILED) {
            throw std::runtime_error("Cannot map the actual Device SHM region for observation");
        }
        region = static_cast<DeviceMemoryRegion*>(mapping);
    }
    ~MeshReleaseShmObservation() { munmap(region, sizeof(DeviceMemoryRegion)); }
    MeshReleaseShmObservation(const MeshReleaseShmObservation&) = delete;
    MeshReleaseShmObservation& operator=(const MeshReleaseShmObservation&) = delete;
    uint64_t l1_allocated() const {
        // Other mock clusters use the same ASIC's SHM region. This allocation
        // and its asynchronous release both belong to the observing process.
        const auto pid = getpid();
        for (const auto& process : region->processes) {
            if (process.pid.load(std::memory_order_relaxed) == pid) {
                return process.l1_allocated.load(std::memory_order_relaxed);
            }
        }
        throw std::runtime_error("Mesh release observation requires SHM tracking for the allocating process");
    }

private:
    DeviceMemoryRegion* region = nullptr;
};

struct MeshReleaseCallbackGate : IGraphProcessor {
    explicit MeshReleaseCallbackGate(Buffer* target) :
        target(target), entered(entered_promise.get_future().share()), resume(resume_promise.get_future().share()) {}
    bool is_capture_processor() const override { return false; }
    void track_deallocate(Buffer* buffer) override {
        if (buffer != target || observed.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        entered_promise.set_value();
        timed_out.store(resume.wait_for(std::chrono::seconds(10)) != std::future_status::ready);
    }
    void release() {
        std::call_once(released, [&] { resume_promise.set_value(); });
    }

    Buffer* const target;
    std::promise<void> entered_promise;
    std::promise<void> resume_promise;
    const std::shared_future<void> entered;
    const std::shared_future<void> resume;
    std::once_flag released;
    std::atomic<bool> observed{false};
    std::atomic<bool> timed_out{false};
};

struct MeshReleaseShmResultGate final : MeshReleaseCallbackGate {
    MeshReleaseShmResultGate(Buffer* target, std::vector<std::shared_ptr<MeshReleaseShmObservation>> observations) :
        MeshReleaseCallbackGate(target), observations(std::move(observations)) {}
    void track_deallocate(Buffer* buffer) override {
        if (buffer == target) {
            for (const auto& observation : observations) {
                after_shm.push_back(observation->l1_allocated());
            }
        }
        MeshReleaseCallbackGate::track_deallocate(buffer);
    }
    const std::vector<std::shared_ptr<MeshReleaseShmObservation>> observations;
    std::vector<uint64_t> after_shm;
};

// Open both gates before future destruction joins workers, including an early
// return or exception on the main thread. The test process also needs an outer
// timeout for a broken candidate that deadlocks after both gates are open.
struct MeshReleaseTasks {
    ~MeshReleaseTasks() {
        before_shm->release();
        after_shm->release();
    }
    std::shared_ptr<MeshReleaseCallbackGate> before_shm;
    std::shared_ptr<MeshReleaseShmResultGate> after_shm;
    std::future<void> release;
    std::future<bool> close;
};

class MeshOwnedL1ShmReleaseTest : public MeshOwnedL1PinLifetimeTest {
protected:
    void expect_physical_close_drains_shm(size_t close_index, bool pin_other_coordinate) {
        const auto devices = owned_mesh->get_devices();
        ASSERT_EQ(devices.size(), 2u);
        ASSERT_LT(close_index, devices.size());
        auto* closing_device = dynamic_cast<Device*>(devices[close_index]);
        ASSERT_NE(closing_device, nullptr);

        std::vector<std::shared_ptr<MeshReleaseShmObservation>> observations;
        for (auto* member : devices) {
            auto* physical = dynamic_cast<Device*>(member);
            ASSERT_NE(physical, nullptr);
            auto* provider = physical->get_shm_stats_provider();
            ASSERT_NE(provider, nullptr) << "This test requires real Device SHM tracking enabled";
            ASSERT_TRUE(provider->is_initialized());
            observations.push_back(std::make_shared<MeshReleaseShmObservation>(*provider));
        }

        // Device's automatic registration is thread-local and happens only once
        // process-wide. Reuse it when present, otherwise install the original
        // SDK processor for this thread's actual allocations.
        std::shared_ptr<ShmTrackingProcessor> shm;
        size_t existing_shm_processors = 0;
        for (const auto& processor : GraphTracker::instance().get_processors()) {
            if (auto original = std::dynamic_pointer_cast<ShmTrackingProcessor>(processor)) {
                shm = original;
                ++existing_shm_processors;
            }
        }
        ASSERT_LE(existing_shm_processors, 1u);
        std::unique_ptr<ScopedMeshReleaseProcessor> allocation_processor;
        if (!shm) {
            shm = std::make_shared<ShmTrackingProcessor>(false);
            allocation_processor = std::make_unique<ScopedMeshReleaseProcessor>(shm);
        }

        auto allocation = allocate(*owned_mesh);
        auto* backing = allocation->get_backing_buffer();
        const auto backing_size = backing->size();
        std::weak_ptr<Buffer> retained_backing = backing->shared_from_this();
        std::optional<Pin> pin;
        if (pin_other_coordinate) {
            ASSERT_NO_THROW(pin.emplace(allocator(*owned_mesh)
                                            .pin_l1(
                                                allocation,
                                                distributed::MeshCoordinate{0, static_cast<uint32_t>(1 - close_index)},
                                                CoreCoord{0, 0},
                                                BufferRegion{0, 32})));
        }

        // This different allocation's strong pin survives the close. Losing its
        // View therefore witnesses actual physical-domain withdrawal entry,
        // rather than worker scheduling or a destroyed weak pin State.
        auto witness_allocation = L1AllocationPinTest::allocate(closing_device);
        auto witness_pin =
            static_cast<IDevice*>(closing_device)->allocator_impl()->pin_l1(
                witness_allocation, CoreCoord{0, 0}, BufferRegion{0, 32});
        const auto witness_view = witness_pin.view();
        ASSERT_TRUE(witness_view.inspect().has_value());
        std::vector<uint64_t> before_shm;
        for (const auto& observation : observations) {
            before_shm.push_back(observation->l1_allocated());
            ASSERT_GE(before_shm.back(), backing_size);
        }
        // The target still has an independent live allocation after backing
        // release. A broken early provider destructor resetting counters to zero
        // cannot accidentally satisfy the required target counter delta.
        ASSERT_GE(before_shm[close_index], backing_size + witness_allocation->size());

        auto before = std::make_shared<MeshReleaseCallbackGate>(backing);
        auto after = std::make_shared<MeshReleaseShmResultGate>(backing, observations);
        MeshReleaseTasks tasks{before, after, {}, {}};
        tasks.release = std::async(
            std::launch::async,
            [allocation = std::move(allocation), pin = std::move(pin), before, shm, after]() mutable {
                // The exact dispatch order is before -> original SHM -> after.
                // There is no hook, fake provider, or skipped SDK deallocation.
                ScopedMeshReleaseProcessor before_scope(before);
                ScopedMeshReleaseProcessor shm_scope(shm);
                ScopedMeshReleaseProcessor after_scope(after);
                allocation.reset();
                pin.reset();
            });
        const auto entered = before->entered.wait_for(std::chrono::seconds(5));
        EXPECT_EQ(entered, std::future_status::ready);
        if (entered != std::future_status::ready) {
            return;
        }

        ASSERT_NO_FATAL_FAILURE(drain_before_physical_close());
        tasks.close = std::async(std::launch::async, [closing_device] { return closing_device->close(); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        bool withdrawn = false;
        do {
            if (!witness_view.inspect().has_value()) {
                withdrawn = true;
                break;
            }
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < deadline);
        EXPECT_TRUE(withdrawn) << "Physical withdrawal must be observed before asserting drain";
        EXPECT_FALSE(witness_pin.live());
        EXPECT_EQ(tasks.close.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
        EXPECT_FALSE(before->timed_out.load());

        before->release();
        const auto callback_done = after->entered.wait_for(std::chrono::seconds(5));
        EXPECT_EQ(callback_done, std::future_status::ready);
        if (callback_done != std::future_status::ready) {
            return;
        }
        EXPECT_EQ(after->after_shm.size(), devices.size());
        for (size_t index = 0; index < after->after_shm.size(); ++index) {
            EXPECT_EQ(after->after_shm[index], before_shm[index] - backing_size) << "physical index " << index;
        }
        EXPECT_EQ(tasks.close.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
        EXPECT_FALSE(after->timed_out.load());
        after->release();

        EXPECT_EQ(tasks.release.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_NO_THROW(tasks.release.get());
        EXPECT_EQ(tasks.close.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_TRUE(tasks.close.get());
        EXPECT_TRUE(retained_backing.expired());
        EXPECT_FALSE(before->timed_out.load());
        EXPECT_FALSE(after->timed_out.load());

        // Finish physical closure before querying/closing the Mesh facade. No
        // mixed-state MeshDevice::is_initialized() assumption is made here.
        for (auto* member : devices) {
            if (member != closing_device) {
                EXPECT_TRUE(member->close());
            }
        }
    }

    struct ThrowingBackingObserver final : IGraphProcessor {
        explicit ThrowingBackingObserver(Buffer* target) : target(target) {}
        bool is_capture_processor() const override { return false; }
        void track_deallocate(Buffer* buffer) override {
            if (buffer == target) {
                ++observed;
                throw std::bad_alloc();
            }
        }
        Buffer* const target;
        size_t observed = 0;
    };

    void expect_observer_error_reclaims_backing(bool final_pin_release) {
        const auto initial_ranges = physical_ranges();
        const auto initial_count = allocator(*owned_mesh).get_num_allocated_buffers();
        auto allocation = allocate(*owned_mesh);
        auto* backing = allocation->get_backing_buffer();
        std::weak_ptr<Buffer> retained_backing = backing->shared_from_this();
        auto observer = std::make_shared<ThrowingBackingObserver>(backing);
        if (final_pin_release) {
            std::optional<Pin> pin;
            ASSERT_NO_THROW(pin.emplace(
                allocator(*owned_mesh)
                    .pin_l1(allocation, distributed::MeshCoordinate{0, 1}, CoreCoord{0, 0}, BufferRegion{0, 32})));
            allocation.reset();
            ScopedMeshReleaseProcessor scope(observer);
            EXPECT_NO_THROW(pin.reset());
            EXPECT_TRUE(retained_backing.expired());
        } else {
            ScopedMeshReleaseProcessor scope(observer);
            EXPECT_THROW(backing->impl().deallocate(*backing), std::bad_alloc);
            EXPECT_FALSE(backing->is_allocated());
            EXPECT_FALSE(allocation->is_allocated());
        }
        EXPECT_EQ(observer->observed, 1u);
        EXPECT_EQ(allocator(*owned_mesh).get_num_allocated_buffers(), initial_count);
        EXPECT_EQ(physical_ranges(), initial_ranges);
        // Prove actual capacity can be reused, not only that registry counts fell.
        auto replacement = allocate(*owned_mesh);
        EXPECT_TRUE(replacement->is_allocated());
        EXPECT_NO_THROW(replacement.reset());
        EXPECT_EQ(physical_ranges(), initial_ranges);
    }
};

TEST_P(MeshOwnedL1ShmReleaseTest, NoPinReleaseDrainsFirstPhysicalShmProvider) {
    expect_physical_close_drains_shm(0, false);
}

TEST_P(MeshOwnedL1ShmReleaseTest, NoPinReleaseDrainsSecondPhysicalShmProvider) {
    expect_physical_close_drains_shm(1, false);
}

TEST_P(MeshOwnedL1ShmReleaseTest, PinOnSecondCoordinateStillDrainsFirstPhysicalShmProvider) {
    expect_physical_close_drains_shm(0, true);
}

TEST_P(MeshOwnedL1ShmReleaseTest, PinOnFirstCoordinateStillDrainsSecondPhysicalShmProvider) {
    expect_physical_close_drains_shm(1, true);
}

TEST_P(MeshOwnedL1ShmReleaseTest, ExplicitBackingReleaseReportsObserverErrorAfterReclamation) {
    expect_observer_error_reclaims_backing(false);
}

TEST_P(MeshOwnedL1ShmReleaseTest, FinalPinReleaseReclaimsBackingAfterObserverError) {
    expect_observer_error_reclaims_backing(true);
}

INSTANTIATE_TEST_SUITE_P(
    BackingOwner,
    MeshOwnedL1ShmReleaseTest,
    ::testing::Values(false, true),
    [](const ::testing::TestParamInfo<bool>& info) { return info.param ? "Subdevice" : "Default"; });

TEST_F(NiuExecutionMeshTest, EventAllocationRejectsExhaustionWithoutReusingZero) {
    auto& manager = mesh->get_devices().front()->sysmem_manager();
    constexpr auto maximum = std::numeric_limits<uint32_t>::max();
    manager.set_current_and_last_completed_event(0, maximum - 2, maximum - 2);
    EXPECT_EQ(manager.get_next_event(0), maximum - 1);
    for (unsigned attempt = 0; attempt != 2; ++attempt) {
        EXPECT_THROW(manager.get_next_event(0), std::runtime_error);
        EXPECT_EQ(manager.get_current_event(0), maximum - 1);
        EXPECT_EQ(manager.get_last_completed_event(0), maximum - 2);
    }
}

TEST_F(NiuExecutionMeshTest, EventIncrementRejectsOverflowWithoutChangingTheNextEvent) {
    auto& manager = mesh->get_devices().front()->sysmem_manager();
    constexpr auto maximum = std::numeric_limits<uint32_t>::max();
    manager.set_current_and_last_completed_event(0, maximum - 2, maximum - 2);
    EXPECT_THROW(manager.increment_event_id(0, 3), std::runtime_error);
    EXPECT_EQ(manager.get_current_event(0), maximum - 2);
    EXPECT_EQ(manager.get_next_event(0), maximum - 1);
    EXPECT_THROW(manager.increment_event_id(0, 1), std::runtime_error);
    EXPECT_EQ(manager.get_current_event(0), maximum - 1);
}

TEST_F(NiuExecutionMeshTest, QuiescenceWaitSerializesWithTheQueueApiBeforeInspectingPendingWork) {
    // The production constructor accepts its real API lock owner. Use that
    // public seam, with actual SDK queue/pools, without changing device state.
    std::mutex api_mutex;
    auto pool = create_passthrough_thread_pool(*context_id);
    auto shared_state = std::make_shared<CQSharedState>();
    distributed::FDMeshCommandQueue queue(
        mesh.get(), 0, pool, pool, shared_state,
        [&] { return std::lock_guard<std::mutex>(api_mutex); }, nullptr);
    std::promise<void> entered;
    auto started = entered.get_future();
    std::future<void> wait;
    {
        std::lock_guard api_lock(api_mutex);
        wait = std::async(std::launch::async, [&] {
            entered.set_value();
            queue.wait_for_completion(false);
        });
        started.wait();
        EXPECT_EQ(wait.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
    }
    EXPECT_NO_THROW(wait.get());
}

TEST_F(NiuExecutionMeshTest, NumericEventProgressCannotPrunePinnedMemoryBeforeSynchronization) {
    context->rtoptions().set_fast_dispatch(true);
    std::array<uint32_t, 16> host_data{};
    experimental::PinnedMemoryImpl pinned(
        MetalEnvAccessor(*environment).impl(),
        mesh->get_devices(),
        host_data.data(),
        sizeof(host_data),
        std::shared_ptr<void>(&host_data, [](void*) {}));
    const distributed::MeshEvent event(
        7, mesh->mesh_command_queue(), distributed::MeshCoordinateRange(mesh->shape()));
    // This updates ordinary host bookkeeping only. No device response or
    // firmware completion has been observed by the private event receiver.
    for (auto* device : mesh->get_devices())
        device->sysmem_manager().set_last_completed_event(0, 7);
    pinned.add_barrier_event(event);
    EXPECT_TRUE(pinned.lock_may_block());
    EXPECT_EQ(pinned.lock(), host_data.data());
    EXPECT_FALSE(pinned.lock_may_block());
    pinned.unlock();
    for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
}

TEST_F(NiuExecutionMeshTest, EventEpochResetSerializesWithTheQueueApiBeforeInspectingPendingWork) {
    std::mutex api_mutex;
    auto pool = create_passthrough_thread_pool(*context_id);
    auto shared_state = std::make_shared<CQSharedState>();
    distributed::FDMeshCommandQueue queue(
        mesh.get(), 0, pool, pool, shared_state,
        [&] { return std::lock_guard<std::mutex>(api_mutex); }, nullptr);
    std::promise<void> entered;
    auto started = entered.get_future();
    std::future<void> reset;
    {
        std::lock_guard api_lock(api_mutex);
        reset = std::async(std::launch::async, [&] {
            entered.set_value();
            queue.finish_and_reset_in_use();
        });
        started.wait();
        EXPECT_EQ(reset.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
    }
    EXPECT_NO_THROW(reset.get());
}

TEST_F(NiuExecutionMeshTest, FastDispatchAdmitsIdleWorkerGoRecipientsBeforeCompilation) {
    auto work = workload();
    ASSERT_NO_FATAL_FAILURE(quarantine(mesh->get_devices().front(), {1, 0}));
    expect_rejected_before_compile(work);
}

TEST_F(NiuExecutionMeshTest, ManagedMeshInvocationRequiresActualBootBeforePreparation) {
    auto work = workload();
    Program second(std::make_shared<detail::ProgramImpl>(*context_id));
    ASSERT_EQ(second.impl().get_context_id(), *context_id);
    CreateKernelFromString(second, "void kernel_main() {}", CoreCoord{1, 0},
                           DataMovementConfig{.processor = DataMovementProcessor::RISCV_0});
    work.add_program(distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 1}), std::move(second));
    const std::array workloads{&work};
    expect_unbooted_managed_rejection<detail::ProgramExecution>(*mesh, workloads);
    EXPECT_EQ(detail::ProgramExecution::validate_workload(*mesh, work), nullptr);
    EXPECT_NO_THROW(detail::ProgramExecution::reserve_dispatch(*mesh, std::array{SubDeviceId{0}}, work));
    expect_unbooted_managed_rejection<detail::ProgramExecution>(*mesh, workloads);
    for (const auto& [range, program] : work.get_programs()) {
        EXPECT_FALSE(program.impl().is_compiled());
        EXPECT_FALSE(program.impl().is_finalized());
    }
    for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
}

TEST_F(NiuExecutionMeshTest, ManagedOrderedWorkloadsRequireActualBootBeforePreparingEitherGroup) {
    auto first = workload();
    auto second = workload();
    const std::array ordered{&first, &second};
    expect_ordered_rejection_before_preparation(ordered, "boot", ordered);
}

TEST_F(NiuExecutionMeshTest, ManagedOrderedWorkloadsValidateTheLastGroupBeforeBootLookup) {
    auto first = workload();
    distributed::MeshWorkload empty;
    const std::array ordered{&first, &empty};
    expect_ordered_rejection_before_preparation(ordered, "empty workload", ordered);
}

TEST_F(NiuExecutionMeshTest, ManagedOrderedWorkloadsRejectAnEmptyCollection) {
    expect_ordered_rejection_before_preparation({}, "nonempty workload collection", {});
}

TEST_F(NiuExecutionMeshTest, ManagedOrderedWorkloadsRejectALaterNullWorkload) {
    auto first = workload();
    const std::array ordered{&first, static_cast<distributed::MeshWorkload*>(nullptr)};
    const std::array intact{&first};
    expect_ordered_rejection_before_preparation(ordered, "null workload", intact);
}

TEST_F(NiuExecutionMeshTest, ManagedOrderedWorkloadsRejectALaterMovedFromWorkload) {
    auto first = workload();
    auto source = workload();
    auto moved = std::move(source);
    const std::array ordered{&first, &source};
    const std::array intact{&first, &moved};
    expect_ordered_rejection_before_preparation(ordered, "moved-from workload", intact);
}

TEST_F(NiuExecutionMeshTest, ManagedOrderedWorkloadsRejectARepeatedWorkloadOwner) {
    auto first = workload();
    const std::array ordered{&first, &first};
    const std::array intact{&first};
    expect_ordered_rejection_before_preparation(ordered, "duplicate workload", intact);
}

TEST_F(NiuExecutionMeshTest, ManagedOrderedWorkloadsRejectTheSameProgramOwnerInDifferentGroups) {
    auto first = workload();
    auto& program = first.get_programs().begin()->second;
    Program alias(program.impl().shared_from_this());
    distributed::MeshWorkload second;
    second.add_program(distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 1}), std::move(alias));
    const std::array ordered{&first, &second};
    expect_ordered_rejection_before_preparation(ordered, "distinct", ordered);
}

TEST_F(NiuExecutionMeshTest, ManagedOrderedWorkloadsRejectAForeignProgramContextBeforeBootLookup) {
    auto first = workload();
    Program foreign;
    ASSERT_NE(foreign.impl().get_context_id(), *context_id);
    CreateKernelFromString(
        foreign, "void kernel_main() {}", CoreCoord{0, 0},
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0});
    distributed::MeshWorkload second;
    second.add_program(distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 1}), std::move(foreign));
    const std::array ordered{&first, &second};
    expect_ordered_rejection_before_preparation(ordered, "another context", ordered);
}

TEST_F(NiuExecutionMeshTest, ManagedOrderedWorkloadsRejectOverlappingRangesInALaterGroupBeforeBootLookup) {
    auto first = workload();
    auto second = workload();
    Program overlapping(std::make_shared<detail::ProgramImpl>(*context_id));
    CreateKernelFromString(
        overlapping, "void kernel_main() {}", CoreCoord{1, 0},
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0});
    // The public mutable map can bypass add_program's range check. Acquisition
    // must revalidate the actual complete workload, including late groups.
    second.get_programs().emplace(distributed::MeshCoordinateRange(mesh->shape()), std::move(overlapping));
    const std::array ordered{&first, &second};
    expect_ordered_rejection_before_preparation(ordered, "overlap", ordered);
}

TEST_F(NiuExecutionMeshTest, FastDispatchAdmitsLocalChipWithoutAProgramBeforeCompilation) {
    auto work = workload();
    ASSERT_NO_FATAL_FAILURE(quarantine(mesh->get_devices().back(), {0, 0}));
    expect_rejected_before_compile(work);
}

TEST_F(NiuExecutionMeshTest, ReplayMissingOrNullFootprintRejectsAndLeavesAdmissionReusable) {
    using Execution = detail::ProgramExecution;
    const std::array subdevices{SubDeviceId{0}};
    EXPECT_THROW(Execution::reserve_replay(*mesh, {}, subdevices), std::runtime_error);
    const std::array<std::shared_ptr<const Execution::DispatchFootprint>, 1> missing{};
    EXPECT_THROW(Execution::reserve_replay(*mesh, missing, subdevices), std::runtime_error);
    EXPECT_NO_THROW(Execution::reserve_dispatch(*mesh, subdevices));
    for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
}
TEST_F(NiuExecutionMeshTest, ReplayRetainsExactSubdeviceSnapshotAndRejectsChangedRecipients) {
    using Execution = detail::ProgramExecution;
    SubDevice first(std::array{CoreRangeSet(CoreRange({0, 0}, {0, 0}))});
    SubDevice second(std::array{CoreRangeSet(CoreRange({1, 0}, {1, 0}))});
    auto manager = mesh->create_sub_device_manager({first, second}, 0);
    mesh->load_sub_device_manager(manager);
    const std::array captured{SubDeviceId{0}};
    std::array<std::shared_ptr<const Execution::DispatchFootprint>, 1> footprints;
    {
        auto reservation = Execution::reserve_dispatch(*mesh, captured);
        footprints[0] = reservation->snapshot(captured);
    }
    EXPECT_NO_THROW(Execution::reserve_replay(*mesh, footprints, captured));
    EXPECT_THROW(Execution::reserve_replay(*mesh, footprints, std::array{SubDeviceId{1}}), std::runtime_error);
    EXPECT_THROW(Execution::reserve_replay(*mesh, footprints,
                                         std::array{SubDeviceId{0}, SubDeviceId{1}}), std::runtime_error);
    EXPECT_NO_THROW(Execution::reserve_replay(*mesh, footprints, captured));
}
TEST_F(NiuExecutionMeshTest, ReplayQuarantinedActualRecipientRejectsBeforeIssue) {
    using Execution = detail::ProgramExecution;
    const std::array subdevices{SubDeviceId{0}};
    std::array<std::shared_ptr<const Execution::DispatchFootprint>, 1> footprints;
    {
        auto reservation = Execution::reserve_dispatch(*mesh, subdevices);
        footprints[0] = reservation->snapshot(subdevices);
    }
    ASSERT_NO_FATAL_FAILURE(quarantine(mesh->get_devices().back(), {0, 0}));
    EXPECT_THROW(Execution::reserve_replay(*mesh, footprints, subdevices), std::runtime_error);
    for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
}
TEST_F(NiuExecutionMeshTest, UnknownTraceRejectsBeforeLookupDereferenceOrReplayIssue) {
    auto& queue = dynamic_cast<distributed::FDMeshCommandQueue&>(mesh->mesh_command_queue());
    EXPECT_THROW(queue.enqueue_trace(distributed::MeshTraceId{0xffffffffu}, false), std::runtime_error);
    EXPECT_NO_THROW(detail::ProgramExecution::reserve_dispatch(*mesh, std::array{SubDeviceId{0}}));
    for (auto* device : mesh->get_devices()) EXPECT_FALSE(context->native_firmware(device->id()));
}

TEST_F(NiuExecutionMeshTest, DispatchReservationExcludesUnrelatedSubdevice) {
    SubDevice first(std::array{CoreRangeSet(CoreRange({0, 0}, {0, 0}))});
    SubDevice second(std::array{CoreRangeSet(CoreRange({1, 0}, {1, 0}))});
    auto manager = mesh->create_sub_device_manager({first, second}, 0);
    mesh->load_sub_device_manager(manager);
    ASSERT_NO_FATAL_FAILURE(quarantine(mesh->get_devices().back(), {1, 0}));
    EXPECT_NO_THROW(detail::ProgramExecution::reserve_dispatch(*mesh, std::array{SubDeviceId{0}}));
    EXPECT_THROW(detail::ProgramExecution::reserve_dispatch(*mesh, std::array{SubDeviceId{1}}), std::runtime_error);
}

TEST_F(NiuExecutionMeshTest, SubmeshDispatchDoesNotAdmitUnrelatedLocalChip) {
    auto local = mesh->create_submesh(distributed::MeshShape{1, 1}, distributed::MeshCoordinate{0, 0});
    ASSERT_NO_FATAL_FAILURE(quarantine(mesh->get_devices().back(), {0, 0}));
    EXPECT_NO_THROW(detail::ProgramExecution::reserve_dispatch(*local, std::array{SubDeviceId{0}}));
    local->close();
}

TEST_F(NiuExecutionMeshTest, ManagerResetAdmitsOldWorkerAbsentFromNewManager) {
    SubDevice first(std::array{CoreRangeSet(CoreRange({0, 0}, {0, 0}))});
    SubDevice second(std::array{CoreRangeSet(CoreRange({1, 0}, {1, 0}))});
    const auto old_manager = mesh->create_sub_device_manager({first, second}, 0);
    const auto new_manager = mesh->create_sub_device_manager({first}, 0);
    mesh->load_sub_device_manager(old_manager);
    ASSERT_NO_FATAL_FAILURE(quarantine(mesh->get_devices().back(), {1, 0}));
    try {
        mesh->load_sub_device_manager(new_manager);
        FAIL() << "Reset GO must admit old-manager workers before remapping";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("quarantin"), std::string::npos) << error.what();
    }
    EXPECT_EQ(mesh->num_sub_devices(), 2u);
}

TEST_F(NiuExecutionMeshTest, MockManagerReductionDoesNotMintIssueOrStopOnClose) {
    SubDevice first(std::array{CoreRangeSet(CoreRange({0, 0}, {0, 0}))});
    SubDevice second(std::array{CoreRangeSet(CoreRange({1, 0}, {1, 0}))});
    const auto old_manager = mesh->create_sub_device_manager({first, second}, 0);
    const auto new_manager = mesh->create_sub_device_manager({first}, 0);
    mesh->load_sub_device_manager(old_manager);
    mesh->load_sub_device_manager(new_manager);
    mesh->mesh_command_queue().finish();
    ASSERT_NO_FATAL_FAILURE(drain_mesh_before_physical_close(*mesh));
    auto* device = mesh->get_devices().front();
    const auto physical =
        context->get_cluster().get_soc_desc(device->id()).get_physical_tensix_core_from_logical({1, 0});
    const std::array keys{
        detail::NiuKey{device->id(), physical, detail::NiuNoc::Noc0},
        detail::NiuKey{device->id(), physical, detail::NiuNoc::Noc1}};
    ASSERT_TRUE(device->close());
    std::string error;
    auto next = context->niu_admission().reserve_ordinary(keys, error);
    ASSERT_TRUE(next) << error;
    EXPECT_TRUE(context->niu_admission().cancel_unissued(*next, error)) << error;
}

TEST_F(NiuExecutionMeshTest, ServiceManagerRejectsMeshIdentityBeforeChipLookup) {
    auto& services = context->get_service_core_manager();
    try {
        services.get_claimable_cores(mesh.get());
        FAIL() << "Mesh identity must not be interpreted as ChipId";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("actual local Device"), std::string::npos) << error.what();
    }
    EXPECT_THROW(services.claim(mesh.get(), {{0, 0}}), std::runtime_error);
    EXPECT_THROW(services.release(mesh.get(), {{0, 0}}), std::runtime_error);
    EXPECT_THROW(services.allocate_l1(mesh.get(), {0, 0}, 32), std::runtime_error);
}

TEST_F(NiuExecutionMeshTest, ActualChipCloseQuarantinesIssuedCrossChipOwnerOnly) {
    const auto devices = mesh->get_devices();
    auto key = [&](IDevice* device, CoreCoord logical) {
        return detail::NiuKey{
            device->id(),
            context->get_cluster().get_soc_desc(device->id()).get_physical_tensix_core_from_logical(logical),
            detail::NiuNoc::Noc0};
    };
    const std::array cross{key(devices.front(), {0, 0}), key(devices.back(), {0, 0})};
    const std::array unrelated{key(devices.back(), {1, 0})};
    std::string error;
    auto issued = context->niu_admission().reserve_ordinary(cross, error);
    auto separate = context->niu_admission().reserve_ordinary(unrelated, error);
    ASSERT_TRUE(issued) << error;
    ASSERT_TRUE(separate) << error;
    // Coordinator bookkeeping deliberately models unknown issue; no native
    // firmware or successful hardware completion is manufactured.
    ASSERT_TRUE(context->niu_admission().mark_issued(*issued, error)) << error;
    ASSERT_TRUE(devices.front()->close());
    EXPECT_FALSE(context->niu_admission().mark_issued(*issued, error));
    EXPECT_FALSE(context->niu_admission().cancel_unissued(*issued, error));
    EXPECT_FALSE(context->niu_admission().reserve_ordinary(std::span(cross).last(1), error));
    EXPECT_TRUE(context->niu_admission().cancel_unissued(*separate, error)) << error;
}

class NiuExecutionSlowMeshTest : public NiuExecutionMeshTest {
protected:
    void SetUp() override {
        slow.emplace();
        NiuExecutionMeshTest::SetUp();
    }
    void TearDown() override {
        NiuExecutionMeshTest::TearDown();
        slow.reset();
    }
    std::optional<experimental::test_helpers::ScopedSlowDispatchOverride> slow;
};

TEST_F(NiuExecutionSlowMeshTest, MockQueueReturnDoesNotCreateIssuedQuarantineOnClose) {
    auto work = workload();
    ASSERT_NO_THROW(mesh->mesh_command_queue().enqueue_mesh_workload(work, false));
    auto* device = mesh->get_devices().front();
    const auto physical =
        context->get_cluster().get_soc_desc(device->id()).get_physical_tensix_core_from_logical({0, 0});
    const std::array keys{
        detail::NiuKey{device->id(), physical, detail::NiuNoc::Noc0},
        detail::NiuKey{device->id(), physical, detail::NiuNoc::Noc1}};
    ASSERT_TRUE(device->close());
    std::string error;
    auto next = context->niu_admission().reserve_ordinary(keys, error);
    ASSERT_TRUE(next) << error;
    EXPECT_TRUE(context->niu_admission().cancel_unissued(*next, error)) << error;
}

TEST_F(NiuInfrastructureTest, QuarantinedPhysicalNiuRejectsWholeServiceClaim) {
    ASSERT_NO_FATAL_FAILURE(quarantine(free_cores[1], detail::NiuNoc::Noc1));
    EXPECT_THROW(services().claim(device.get(), {free_cores[0], free_cores[1]}), std::runtime_error);
    EXPECT_TRUE(services().claimed_cores(chip).empty());
    EXPECT_EQ(dispatch().get_available_dispatch_cores(chip), free_cores);
    ASSERT_NO_THROW(services().claim(device.get(), {free_cores[0]}));
    EXPECT_EQ(services().claimed_cores(chip), std::unordered_set<CoreCoord>{free_cores[0]});
    EXPECT_FALSE(context->native_firmware(chip));
}

TEST_F(NiuInfrastructureTest, RejectedDuplicateClaimDoesNotPublishEarlierCore) {
    ASSERT_NO_THROW(services().claim(device.get(), {free_cores[1]}));
    EXPECT_THROW(services().claim(device.get(), {free_cores[0], free_cores[1]}), std::runtime_error);
    EXPECT_EQ(services().claimed_cores(chip), std::unordered_set<CoreCoord>{free_cores[1]});
    ASSERT_NO_THROW(services().claim(device.get(), {free_cores[0]}));
}

TEST_F(NiuInfrastructureTest, ServiceClaimRevalidatesDispatchAllocationAfterQuery) {
    const auto claimable = services().get_claimable_cores(device.get());
    ASSERT_FALSE(claimable.empty());
    const auto assigned = dispatch().prefetcher_core(chip, 0, 0);
    ASSERT_EQ(CoreCoord(assigned.x, assigned.y), claimable.front());
    EXPECT_THROW(services().claim(device.get(), {claimable.front()}), std::runtime_error);
    EXPECT_TRUE(services().claimed_cores(chip).empty());
}

TEST_F(NiuInfrastructureTest, QuarantinedPhysicalNiuRejectsDispatchWithoutConsumingPool) {
    ASSERT_NO_FATAL_FAILURE(quarantine(free_cores.front()));
    EXPECT_THROW(dispatch().prefetcher_core(chip, 0, 0), std::runtime_error);
    EXPECT_FALSE(dispatch().is_prefetcher_core_allocated(chip, 0, 0));
    EXPECT_EQ(dispatch().get_available_dispatch_cores(chip), free_cores);
}

TEST_F(NiuInfrastructureTest, QuarantinedPhysicalNiuRejectsFabricMuxWithoutPublishingAssignment) {
    ASSERT_NO_FATAL_FAILURE(quarantine(free_cores.front(), detail::NiuNoc::Noc1));
    EXPECT_THROW(dispatch().fabric_mux_core(chip, 0, 0, 0), std::runtime_error);
    EXPECT_FALSE(dispatch().is_fabric_mux_core_allocated(chip, 0, 0, 0));
    EXPECT_EQ(dispatch().get_available_dispatch_cores(chip), free_cores);
}

TEST_F(NiuInfrastructureTest, CachedDispatchAssignmentCannotBypassLaterQuarantine) {
    const auto assigned = dispatch().prefetcher_core(chip, 0, 0);
    ASSERT_NO_FATAL_FAILURE(quarantine({assigned.x, assigned.y}));
    EXPECT_THROW(dispatch().prefetcher_core(chip, 0, 0), std::runtime_error);
}

TEST_F(NiuInfrastructureTest, QuarantinedProfilerCoreRejectsDispatchManagerConstruction) {
    const auto profiler = dispatch().get_reserved_realtime_profiler_core(chip);
    ASSERT_TRUE(profiler);
    ASSERT_NO_FATAL_FAILURE(quarantine({profiler->x, profiler->y}));
    auto& env_impl = MetalEnvAccessor(*environment).impl();
    EXPECT_THROW((dispatch_core_manager{dispatch_config, 1, env_impl, *context}), std::runtime_error);
    EXPECT_FALSE(context->native_firmware(chip));
}

TEST_F(NiuInfrastructureTest, UnlaunchedServiceReleaseRestoresDispatchAvailability) {
    const CoreCoord core = free_cores.front();
    ASSERT_NO_THROW(services().claim(device.get(), {core}));
    const auto available = dispatch().get_available_dispatch_cores(chip);
    EXPECT_EQ(std::find(available.begin(), available.end(), core), available.end());
    ASSERT_NO_THROW(services().release(device.get(), {core}));
    EXPECT_EQ(dispatch().get_available_dispatch_cores(chip), free_cores);
    const auto assigned = dispatch().prefetcher_core(chip, 0, 0);
    EXPECT_EQ(CoreCoord(assigned.x, assigned.y), core);
}

TEST_F(NiuInfrastructureTest, ServiceClaimKeepsFastDispatchGridAfterSlowDispatchSwitch) {
    const auto fd_grid = device->compute_with_storage_grid_size();
    ASSERT_NO_THROW(services().claim(device.get(), {free_cores.front()}));
    context->rtoptions().set_fast_dispatch(false);
    EXPECT_EQ(services().impl().get_safe_compute_grid(chip), fd_grid);
    EXPECT_EQ(device->compute_with_storage_grid_size(), fd_grid);
    ASSERT_NO_THROW(services().release(device.get(), {free_cores.front()}));
    EXPECT_FALSE(services().impl().get_safe_compute_grid(chip));
}

TEST_F(NiuInfrastructureTest, ServiceClaimsSurviveDispatchManagerReconstruction) {
    const CoreCoord core = free_cores.front();
    const auto fd_grid = device->compute_with_storage_grid_size();
    ASSERT_NO_THROW(services().claim(device.get(), {core}));
    ASSERT_NO_THROW(context->set_fast_dispatch_mode(false));
    EXPECT_EQ(services().impl().get_safe_compute_grid(chip), fd_grid);
    EXPECT_EQ(device->compute_with_storage_grid_size(), fd_grid);
    ASSERT_NO_THROW(context->set_fast_dispatch_mode(true));
    EXPECT_EQ(services().claimed_cores(chip), std::unordered_set<CoreCoord>{core});
    const auto available = dispatch().get_available_dispatch_cores(chip);
    EXPECT_EQ(std::find(available.begin(), available.end(), core), available.end());
    ASSERT_NO_THROW(services().release(device.get(), {core}));
    EXPECT_EQ(dispatch().get_available_dispatch_cores(chip), free_cores);
    EXPECT_FALSE(context->native_firmware(chip));
}

TEST_F(NiuInfrastructureTest, RejectedProfilerReconstructionPreservesPublishedManager) {
    auto* published = &dispatch();
    const auto profiler = dispatch().get_reserved_realtime_profiler_core(chip);
    ASSERT_TRUE(profiler);
    ASSERT_NO_FATAL_FAILURE(quarantine({profiler->x, profiler->y}));
    EXPECT_THROW(context->set_fast_dispatch_mode(true), std::runtime_error);
    EXPECT_EQ(&dispatch(), published);
    EXPECT_EQ(dispatch().get_available_dispatch_cores(chip), free_cores);
    EXPECT_THROW(dispatch().get_reserved_realtime_profiler_core(chip), std::runtime_error);
    EXPECT_FALSE(context->native_firmware(chip));
}

TEST_F(NiuInfrastructureTest, LaunchedServiceReleaseDoesNotCertifyNiuClean) {
    const CoreCoord core = free_cores.front();
    ASSERT_NO_THROW(services().claim(device.get(), {core}));
    // A real coordinator bookkeeping owner is lost after issue. This is not a
    // device launch receipt; releasing an unrelated planning claim must retain
    // its unknown NIU exclusion.
    const auto physical = context->get_cluster().get_soc_desc(chip).get_physical_tensix_core_from_logical(core);
    const std::array keys{detail::NiuKey{chip, physical, detail::NiuNoc::Noc0}};
    std::string error;
    auto issued = context->niu_admission().reserve_ordinary(keys, error);
    ASSERT_TRUE(issued) << error;
    ASSERT_TRUE(context->niu_admission().mark_issued(*issued, error)) << error;
    issued.reset();
    ASSERT_NO_THROW(services().release(device.get(), {core}));
    EXPECT_TRUE(services().claimed_cores(chip).empty());
    EXPECT_THROW(services().claim(device.get(), {core}), std::runtime_error);
    EXPECT_THROW(dispatch().prefetcher_core(chip, 0, 0), std::runtime_error);
}

TEST_F(NiuInfrastructureTest, EthernetDispatchDoesNotReserveWorkerNius) {
    auto& env_impl = MetalEnvAccessor(*environment).impl();
    dispatch_core_manager ethernet(
        DispatchCoreConfig{DispatchCoreType::ETH, DispatchCoreAxis::COL}, 1, env_impl, *context);
    ASSERT_EQ(ethernet.get_dispatch_core_type(), CoreType::ETH);
    const auto available = ethernet.get_available_dispatch_cores(chip);
    ASSERT_FALSE(available.empty());
    // Poison the worker mapping at the same logical coordinate. It is a
    // different physical resource and must not govern an ethernet assignment.
    ASSERT_NO_FATAL_FAILURE(quarantine(available.front()));
    EXPECT_NO_THROW(ethernet.prefetcher_core(chip, 0, 0));
    EXPECT_FALSE(ethernet.get_reserved_realtime_profiler_core(chip));
}

}  // namespace

namespace detail {
struct NativeFirmwarePublicationTestAccess {
    static std::shared_ptr<const experimental::native_detail::LoadedFirmware> make_loaded(
        experimental::FirmwareBundle bundle, std::shared_ptr<NiuLedger> ledger) {
        return std::shared_ptr<const experimental::native_detail::LoadedFirmware>(
            new experimental::native_detail::LoadedFirmware(std::move(bundle), std::move(ledger)));
    }
    static uint64_t boot_cookie(const experimental::native_detail::LoadedFirmware& loaded) {
        return loaded.boot_cookie();
    }
    static void publish(
        NiuAdmission& admission,
        ChipId chip,
        const std::shared_ptr<const experimental::native_detail::LoadedFirmware>& loaded,
        const std::shared_ptr<NiuLedger>& ledger) {
        auto guard = admission.lock();
        admission.publish_boots_locked({{chip, loaded}}, {{chip, ledger}});
    }
    static void withdraw(NiuAdmission& admission, ChipId chip) { admission.withdraw_device(chip); }
    static std::optional<NiuAdmission::SelectorLease> lease_selector(
        const NiuAdmission::Allocation& allocation, const NiuKey& niu) {
        return allocation.acquire_selector(niu);
    }
};
}  // namespace detail

namespace {

struct MinimalFirmwareElf {
    static constexpr size_t sections_offset = 0x200;
    std::vector<std::byte> bytes = std::vector<std::byte>(sections_offset + 8 * sizeof(Elf32_Shdr));

    template <class T>
    void put(size_t offset, const T& value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    }

    explicit MinimalFirmwareElf(uint8_t role) {
        Elf32_Ehdr header{};
        std::memcpy(header.e_ident, ELFMAG, SELFMAG);
        header.e_ident[EI_CLASS] = ELFCLASS32;
        header.e_ident[EI_DATA] = ELFDATA2LSB;
        header.e_ident[EI_VERSION] = EV_CURRENT;
        header.e_type = ET_EXEC;
        header.e_machine = EM_RISCV;
        header.e_version = EV_CURRENT;
        header.e_entry = 0x1000;
        header.e_phoff = sizeof(header);
        header.e_phnum = 2;
        header.e_phentsize = sizeof(Elf32_Phdr);
        header.e_ehsize = sizeof(header);
        header.e_shoff = sections_offset;
        header.e_shnum = 8;
        header.e_shentsize = sizeof(Elf32_Shdr);
        header.e_shstrndx = 4;
        put(0, header);
        put(sizeof(header), Elf32_Phdr{PT_LOAD, 0x80, 0x1000, 0x1000, 4, 4, PF_R | PF_X, 4});
        put(sizeof(header) + sizeof(Elf32_Phdr),
            Elf32_Phdr{PT_LOAD, 0x84, 0x2000, 0x1004, 4, 4, PF_R | PF_W, 4});
        put(0x80, uint32_t{0x00008067});
        put(0x84, uint32_t{0x12345678});
        put(0x90, tt_native_image_record{
                      TT_NATIVE_IMAGE_MAGIC, TT_NATIVE_IMAGE_ABI_VERSION, TT_NATIVE_IMAGE_FIRMWARE, role,
                      TT_NATIVE_ARCH_BLACKHOLE, TT_NATIVE_LOADING_DISCRETE, TT_NATIVE_PROFILE_ABSENT,
                      TT_NATIVE_PRINT_ABSENT, 1, TT_NATIVE_WORKER_STREAM_SDK, 0});
        constexpr char names[] = "\0.text\0.data\0.tt_native_image\0.shstrtab\0.symtab\0.strtab\0.rela.text\0";
        std::memcpy(bytes.data() + 0x100, names, sizeof(names));
        put(sections_offset + sizeof(Elf32_Shdr),
            Elf32_Shdr{1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x1000, 0x80, 4, 0, 0, 4, 0});
        put(sections_offset + 2 * sizeof(Elf32_Shdr),
            Elf32_Shdr{7, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0x2000, 0x84, 4, 0, 0, 4, 0});
        put(sections_offset + 3 * sizeof(Elf32_Shdr),
            Elf32_Shdr{13, SHT_PROGBITS, 0, 0, 0x90, 16, 0, 0, 4, 0});
        put(sections_offset + 4 * sizeof(Elf32_Shdr),
            Elf32_Shdr{30, SHT_STRTAB, 0, 0, 0x100, sizeof(names), 0, 0, 1, 0});
        put(sections_offset + 5 * sizeof(Elf32_Shdr),
            Elf32_Shdr{40, SHT_SYMTAB, 0, 0, 0x150, sizeof(Elf32_Sym), 6, 1, 4, sizeof(Elf32_Sym)});
        put(sections_offset + 6 * sizeof(Elf32_Shdr), Elf32_Shdr{48, SHT_STRTAB, 0, 0, 0x170, 1, 0, 0, 1, 0});
        put(sections_offset + 7 * sizeof(Elf32_Shdr),
            Elf32_Shdr{56, SHT_RELA, 0, 0, 0x180, 0, 5, 1, 4, sizeof(Elf32_Rela)});
    }
};

experimental::FirmwareBundle make_minimal_blackhole_firmware_bundle() {
    std::array<MinimalFirmwareElf, TT_NATIVE_ROLE_COUNT> images{
        MinimalFirmwareElf{0}, MinimalFirmwareElf{1}, MinimalFirmwareElf{2},
        MinimalFirmwareElf{3}, MinimalFirmwareElf{4}};
    return experimental::FirmwareBundle::from_images(
        {images[0].bytes, images[1].bytes, images[2].bytes, images[3].bytes, images[4].bytes});
}

TEST_F(NiuInfrastructureTest, OrdinaryLoadedFirmwareNeverSuppliesAWorkerResetIdentity) {
    static_assert(!std::is_default_constructible_v<::tt::WorkerResetOrigin>);
    static_assert(!std::is_copy_constructible_v<::tt::WorkerResetOrigin>);
    static_assert(!std::is_constructible_v<detail::NiuHandoffJournal, const ::tt::WorkerResetOrigin&>);
    auto boot_ledger = std::make_shared<detail::NiuLedger>();
    const auto boot = detail::NativeFirmwarePublicationTestAccess::make_loaded(
        make_minimal_blackhole_firmware_bundle(), boot_ledger);
    auto& cluster = MetalEnvAccessor(*environment).impl().get_cluster();
    EXPECT_FALSE(cluster.take_worker_reset_origin(chip));
    const auto worker = cluster.get_soc_desc(chip).get_physical_tensix_core_from_logical({0, 0});
    EXPECT_FALSE(boot->worker_reset_identity(cluster, chip, worker));
    detail::NativeFirmwarePublicationTestAccess::publish(context->niu_admission(), chip, boot, boot_ledger);
    EXPECT_FALSE(boot->worker_reset_identity(cluster, chip, worker));
    detail::NativeFirmwarePublicationTestAccess::withdraw(context->niu_admission(), chip);
    EXPECT_FALSE(boot->worker_reset_identity(cluster, chip, worker));
}

TEST_F(NiuInfrastructureTest, LoadedFirmwareWithdrawInvalidatesOldHandleAndSameBytesCannotClaimNewGeneration) {
    const auto bundle1 = make_minimal_blackhole_firmware_bundle();
    auto ledger1 = std::make_shared<detail::NiuLedger>();
    auto fw1 = detail::NativeFirmwarePublicationTestAccess::make_loaded(bundle1, ledger1);
    EXPECT_THROW((void)experimental::GetLoadedFirmwareBundle(*device), std::exception);

    detail::NativeFirmwarePublicationTestAccess::publish(context->niu_admission(), chip, fw1, ledger1);
    EXPECT_TRUE(fw1->live());
    EXPECT_EQ(context->native_firmware(chip), fw1);
    EXPECT_TRUE(experimental::GetLoadedFirmwareBundle(*device).matches(bundle1));

    detail::NativeFirmwarePublicationTestAccess::withdraw(context->niu_admission(), chip);
    EXPECT_FALSE(fw1->live());
    EXPECT_FALSE(context->native_firmware(chip));
    EXPECT_THROW((void)experimental::GetLoadedFirmwareBundle(*device), std::exception);

    // Republish a second generation from byte-identical ELF images.
    const auto bundle2 = make_minimal_blackhole_firmware_bundle();
    ASSERT_TRUE(bundle2.matches(bundle1));
    auto ledger2 = std::make_shared<detail::NiuLedger>();
    auto fw2 = detail::NativeFirmwarePublicationTestAccess::make_loaded(bundle2, ledger2);
    detail::NativeFirmwarePublicationTestAccess::publish(context->niu_admission(), chip, fw2, ledger2);
    EXPECT_TRUE(fw2->live());
    EXPECT_FALSE(fw1->live());
    EXPECT_NE(
        detail::NativeFirmwarePublicationTestAccess::boot_cookie(*fw1),
        detail::NativeFirmwarePublicationTestAccess::boot_cookie(*fw2));
    EXPECT_EQ(context->native_firmware(chip), fw2);
    EXPECT_TRUE(experimental::GetLoadedFirmwareBundle(*device).matches(bundle1));

    detail::NativeFirmwarePublicationTestAccess::withdraw(context->niu_admission(), chip);
    EXPECT_FALSE(fw2->live());
}

struct ManagedTraceElf {
    static constexpr size_t sections_offset = 0x200;
    std::vector<std::byte> bytes = std::vector<std::byte>(sections_offset + 8 * sizeof(Elf32_Shdr));

    template <class T>
    void put(size_t offset, const T& value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    }

    ManagedTraceElf(uint8_t kind, uint8_t role) {
        Elf32_Ehdr header{};
        std::memcpy(header.e_ident, ELFMAG, SELFMAG);
        header.e_ident[EI_CLASS] = ELFCLASS32;
        header.e_ident[EI_DATA] = ELFDATA2LSB;
        header.e_ident[EI_VERSION] = EV_CURRENT;
        header.e_type = ET_EXEC;
        header.e_machine = EM_RISCV;
        header.e_version = EV_CURRENT;
        header.e_entry = 0x1000;
        header.e_phoff = sizeof(header);
        header.e_phnum = 2;
        header.e_phentsize = sizeof(Elf32_Phdr);
        header.e_ehsize = sizeof(header);
        header.e_shoff = sections_offset;
        header.e_shnum = 8;
        header.e_shentsize = sizeof(Elf32_Shdr);
        header.e_shstrndx = 4;
        put(0, header);
        put(sizeof(header), Elf32_Phdr{PT_LOAD, 0x80, 0x1000, 0x1000, 4, 4, PF_R | PF_X, 4});
        put(sizeof(header) + sizeof(Elf32_Phdr),
            Elf32_Phdr{PT_LOAD, 0x84, 0x2000, 0x1004, 4, 4, PF_R | PF_W, 4});
        put(0x80, uint32_t{0x00008067});
        put(0x84, uint32_t{0x12345678});
        put(0x90, tt_native_image_record{
                      TT_NATIVE_IMAGE_MAGIC,
                      TT_NATIVE_IMAGE_ABI_VERSION,
                      kind,
                      role,
                      TT_NATIVE_ARCH_BLACKHOLE,
                      kind == TT_NATIVE_IMAGE_KERNEL ? TT_NATIVE_LOADING_CONTIGUOUS_XIP : TT_NATIVE_LOADING_DISCRETE,
                      TT_NATIVE_PROFILE_ABSENT,
                      TT_NATIVE_PRINT_ABSENT,
                      1,
                      TT_NATIVE_WORKER_STREAM_SDK,
                      0});
        constexpr char names[] = "\0.text\0.data\0.tt_native_image\0.shstrtab\0.symtab\0.strtab\0.rela.text\0";
        std::memcpy(bytes.data() + 0x100, names, sizeof(names));
        put(sections_offset + sizeof(Elf32_Shdr),
            Elf32_Shdr{1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x1000, 0x80, 4, 0, 0, 4, 0});
        put(sections_offset + 2 * sizeof(Elf32_Shdr),
            Elf32_Shdr{7, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0x2000, 0x84, 4, 0, 0, 4, 0});
        put(sections_offset + 3 * sizeof(Elf32_Shdr), Elf32_Shdr{13, SHT_PROGBITS, 0, 0, 0x90, 16, 0, 0, 4, 0});
        put(sections_offset + 4 * sizeof(Elf32_Shdr),
            Elf32_Shdr{30, SHT_STRTAB, 0, 0, 0x100, sizeof(names), 0, 0, 1, 0});
        put(sections_offset + 5 * sizeof(Elf32_Shdr),
            Elf32_Shdr{40, SHT_SYMTAB, 0, 0, 0x150, sizeof(Elf32_Sym), 6, 1, 4, sizeof(Elf32_Sym)});
        put(sections_offset + 6 * sizeof(Elf32_Shdr), Elf32_Shdr{48, SHT_STRTAB, 0, 0, 0x170, 1, 0, 0, 1, 0});
        put(sections_offset + 7 * sizeof(Elf32_Shdr),
            Elf32_Shdr{56, SHT_RELA, 0, 0, 0x180, 0, 5, 1, 4, sizeof(Elf32_Rela)});
    }

    void add_metadata(std::span<const std::byte> payload, std::string_view section_name) {
        Elf32_Ehdr header{};
        std::memcpy(&header, bytes.data(), sizeof(header));
        std::array<Elf32_Shdr, 8> sections{};
        std::memcpy(sections.data(), bytes.data() + header.e_shoff, sizeof(sections));
        const auto names_section = sections[header.e_shstrndx];
        std::string names(
            reinterpret_cast<const char*>(bytes.data() + names_section.sh_offset), names_section.sh_size);
        const auto name_offset = names.size();
        names.append(section_name);
        names.push_back('\0');
        const size_t names_offset = std::max<size_t>(0x500, (0x400 + payload.size() + 0xff) & ~size_t{0xff});
        const size_t table_offset = std::max<size_t>(0x600, (names_offset + names.size() + 0xff) & ~size_t{0xff});
        bytes.resize(table_offset + 9 * sizeof(Elf32_Shdr));
        std::memcpy(bytes.data() + 0x400, payload.data(), payload.size());
        std::memcpy(bytes.data() + names_offset, names.data(), names.size());
        sections[header.e_shstrndx].sh_offset = names_offset;
        sections[header.e_shstrndx].sh_size = names.size();
        std::memcpy(bytes.data() + table_offset, sections.data(), sizeof(sections));
        put(table_offset + 8 * sizeof(Elf32_Shdr),
            Elf32_Shdr{
                static_cast<uint32_t>(name_offset),
                SHT_PROGBITS,
                0,
                0,
                0x400,
                static_cast<uint32_t>(payload.size()),
                0,
                0,
                4,
                0});
        header.e_shoff = table_offset;
        header.e_shnum = 9;
        put(0, header);
    }
};

std::pair<experimental::FirmwareBundle, experimental::KernelElfImage> make_managed_trace_firmware_and_kernel() {
    std::array<ManagedTraceElf, TT_NATIVE_ROLE_COUNT> firmware{
        ManagedTraceElf{TT_NATIVE_IMAGE_FIRMWARE, 0},
        ManagedTraceElf{TT_NATIVE_IMAGE_FIRMWARE, 1},
        ManagedTraceElf{TT_NATIVE_IMAGE_FIRMWARE, 2},
        ManagedTraceElf{TT_NATIVE_IMAGE_FIRMWARE, 3},
        ManagedTraceElf{TT_NATIVE_IMAGE_FIRMWARE, 4}};
    for (uint8_t role = 0; role != firmware.size(); ++role) {
        const tt_niu_handoff_record record{
            TT_NIU_HANDOFF_MAGIC,
            TT_NIU_HANDOFF_VERSION,
            TT_NIU_HANDOFF_RECORD_BYTES,
            role,
            TT_NATIVE_ARCH_BLACKHOLE,
            2,
            16,
            TT_NIU_HANDOFF_LAYOUT_VERSION,
            TT_NIU_HANDOFF_PROTOCOL,
            0xb040,
            TT_NIU_HANDOFF_L1_BYTES,
            0x9520,
            TT_NIU_HANDOFF_COUNTER_BYTES,
            TT_NIU_HANDOFF_COUNTER_CONTRACT,
            TT_NIU_HANDOFF_PROCESSOR_MASK,
            TT_NIU_HANDOFF_REQUEST_OFFSET,
            TT_NIU_HANDOFF_REQUEST_BYTES,
            TT_NIU_HANDOFF_RECEIPT_OFFSET,
            TT_NIU_HANDOFF_RECEIPT_BYTES,
            TT_NIU_TRAFFIC_TRACKED_ISSUING_NIU_V1};
        firmware[role].add_metadata(std::as_bytes(std::span(&record, 1)), ".tt_niu_handoff");
    }
    auto bundle = experimental::FirmwareBundle::from_images(
        {firmware[0].bytes, firmware[1].bytes, firmware[2].bytes, firmware[3].bytes, firmware[4].bytes});
    const tt_native_noc_record header{
        TT_NATIVE_NOC_MAGIC,
        TT_NATIVE_NOC_ABI_VERSION,
        static_cast<uint16_t>(sizeof(tt_native_noc_record) + sizeof(tt_native_noc_window)),
        TT_NATIVE_ROLE_BRISC,
        TT_NATIVE_ARCH_BLACKHOLE,
        0,
        TT_NIU_TRAFFIC_TRACKED_ISSUING_NIU_V1,
        0,
        0,
        0,
        TT_NATIVE_NOC_PAYLOAD_WORKER_L1_NONPOSTED,
        1,
        TT_NATIVE_NOC_WINDOW_BYTES};
    const tt_native_noc_window window{1, 3, 0, 64, 64, TT_NATIVE_NOC_WINDOW_READ, TT_NATIVE_NOC_WINDOW_RUNTIME_ENDPOINT, 1, 0};
    std::vector<std::byte> metadata(header.record_bytes);
    std::memcpy(metadata.data(), &header, sizeof(header));
    std::memcpy(metadata.data() + sizeof(header), &window, sizeof(window));
    ManagedTraceElf kernel_elf(TT_NATIVE_IMAGE_KERNEL, TT_NATIVE_ROLE_BRISC);
    kernel_elf.add_metadata(metadata, TT_NATIVE_NOC_SECTION);
    auto kernel_img = experimental::KernelElfImage::from_bytes(kernel_elf.bytes, bundle);
    return {std::move(bundle), std::move(kernel_img)};
}

TEST_F(L1AllocationPinTest, StatelessManagedInvocationSupportsTraceCaptureReplayAndPinRevalidation) {
    auto [bundle, kernel_img] = make_managed_trace_firmware_and_kernel();
    std::vector<std::shared_ptr<detail::NiuLedger>> ledgers;
    for (auto* dev : mesh->get_devices()) {
        auto ledger = std::make_shared<detail::NiuLedger>();
        auto loaded = detail::NativeFirmwarePublicationTestAccess::make_loaded(bundle, ledger);
        detail::NativeFirmwarePublicationTestAccess::publish(context->niu_admission(), dev->id(), loaded, ledger);
        ledgers.push_back(std::move(ledger));
    }

    distributed::DeviceLocalBufferConfig local_cfg;
    local_cfg.page_size = 1024;
    local_cfg.buffer_type = BufferType::L1;
    local_cfg.sharding_args = l1_pin_sharding();
    auto l1_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local_cfg, mesh.get());

    const CoreRangeSet cores(CoreRange({0, 0}, {1, 0}));
    Program program(std::make_shared<detail::ProgramImpl>(*context_id));
    program.set_pre_go_zero_spec(PreGoZeroSpec{
        .l1_regions = {PreGoL1ZeroRegion{.cores = cores, .l1_address = 0x100000, .size_bytes = 32}},
        .stream_counters = {PreGoStreamCounterZero{.cores = cores, .reg_address = 0xFFB40000}},
    });
    const auto kernel_handle = experimental::CreateKernelFromElf(
        program, cores, experimental::NativeDataMovementConfig{kernel_img, NOC::NOC_0, NOC_MODE::DM_DYNAMIC_NOC});
    auto kernel_ptr = program.impl().get_kernel(kernel_handle);

    // Populate runtime args matching the L1 payload tuple on chip 0/1 (identical lockstep per-core addresses).
    for (const CoreCoord issuer : {CoreCoord{0, 0}, CoreCoord{1, 0}}) {
        const distributed::MeshCoordinate coord0{0, 0};
        auto* dev0 = mesh->impl().get_device(coord0);
        const auto ep = dev0->virtual_noc0_coordinate(0, dev0->worker_core_from_logical_core(issuer));
        const auto base = experimental::per_core_allocation::get_per_core_address(*l1_buf->get_device_buffer(coord0), issuer);
        SetRuntimeArgs(program, kernel_handle, issuer, {0, 0, 0, ep.x, ep.y, static_cast<uint32_t>(base)});
    }

    distributed::MeshWorkload work;
    work.add_program(
        distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 0}, distributed::MeshCoordinate{0, 1}),
        std::move(program));
    auto& bound_program = work.get_programs().begin()->second;

    std::vector<AllocatorImpl::L1AllocationPin> pins;
    std::vector<detail::ProgramExecution::NativePayloadRequest> requests;
    for (uint32_t c = 0; c != 2; ++c) {
        const distributed::MeshCoordinate coord{0, c};
        auto* dev = mesh->impl().get_device(coord);
        for (const CoreCoord issuer : {CoreCoord{0, 0}, CoreCoord{1, 0}}) {
            auto pin = dev->allocator_impl()->pin_l1(l1_buf, coord, issuer, BufferRegion{0, 64});
            const auto ep = dev->virtual_noc0_coordinate(0, dev->worker_core_from_logical_core(issuer));
            const auto base =
                experimental::per_core_allocation::get_per_core_address(*l1_buf->get_device_buffer(coord), issuer);
            requests.push_back({
                .program = &bound_program,
                .kernel = kernel_ptr,
                .role = experimental::TensixKernelRole::Brisc,
                .window = 0,
                .coordinate = coord,
                .issuer = issuer,
                .arguments = {ep.x, ep.y, static_cast<uint32_t>(base)},
                .allocation = pin.view(),
            });
            pins.push_back(std::move(pin));
        }
    }

    const std::array workloads{&work};
    auto projection =
        detail::ProgramExecution::prepare_native_payload_projection(*mesh, workloads, std::move(requests));
    auto batch = projection.inspect();
    auto invocation =
        detail::ProgramExecution::acquire_managed(*mesh, workloads, std::move(projection), std::move(batch));
    ASSERT_NE(invocation, nullptr);

    auto& cq = mesh->mesh_command_queue();
    EXPECT_NO_THROW(work.ensure_program_binaries_committed(cq));

    // Capture trace while `invocation` remains live in caller scope.
    const auto tid = distributed::BeginTraceCapture(mesh.get(), 0);
    EXPECT_NO_THROW(distributed::EnqueueMeshWorkload(cq, work, false));
    EXPECT_NO_THROW(mesh->end_mesh_trace(0, tid));

    // Captured invocation cannot be re-submitted directly outside trace replay.
    EXPECT_THROW(distributed::EnqueueMeshWorkload(cq, work, false), std::runtime_error);

    // Repeated replays re-admit cleanly without poisoning NIUs, even while `invocation` is still in scope.
    EXPECT_NO_THROW(mesh->replay_mesh_trace(0, tid, false));
    EXPECT_NO_THROW(mesh->replay_mesh_trace(0, tid, false));
    invocation.reset();
    EXPECT_NO_THROW(mesh->replay_mesh_trace(0, tid, false));

    // Releasing one L1 payload pin invalidates replay re-admission.
    pins.pop_back();
    EXPECT_THROW(mesh->replay_mesh_trace(0, tid, false), std::runtime_error);

    EXPECT_NO_THROW(mesh->release_mesh_trace(tid));
    for (auto* dev : mesh->get_devices()) {
        detail::NativeFirmwarePublicationTestAccess::withdraw(context->niu_admission(), dev->id());
    }
}

TEST_F(L1AllocationPinTest, ManagedInvocationWithDynamicSelectorLeaseRejectsTraceCapture) {
    auto [bundle, kernel_img] = make_managed_trace_firmware_and_kernel();
    for (auto* dev : mesh->get_devices()) {
        auto ledger = std::make_shared<detail::NiuLedger>();
        auto loaded = detail::NativeFirmwarePublicationTestAccess::make_loaded(bundle, ledger);
        detail::NativeFirmwarePublicationTestAccess::publish(context->niu_admission(), dev->id(), loaded, ledger);
    }

    distributed::DeviceLocalBufferConfig local_cfg;
    local_cfg.page_size = 1024;
    local_cfg.buffer_type = BufferType::L1;
    local_cfg.sharding_args = l1_pin_sharding();
    auto l1_buf = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{2048}, local_cfg, mesh.get());

    const CoreRangeSet cores(CoreRange({0, 0}, {1, 0}));
    Program program(std::make_shared<detail::ProgramImpl>(*context_id));
    const auto kernel_handle = experimental::CreateKernelFromElf(
        program, cores, experimental::NativeDataMovementConfig{kernel_img, NOC::NOC_0, NOC_MODE::DM_DYNAMIC_NOC});
    auto kernel_ptr = program.impl().get_kernel(kernel_handle);
    for (const CoreCoord issuer : {CoreCoord{0, 0}, CoreCoord{1, 0}}) {
        const distributed::MeshCoordinate coord0{0, 0};
        auto* dev0 = mesh->impl().get_device(coord0);
        const auto ep = dev0->virtual_noc0_coordinate(0, dev0->worker_core_from_logical_core(issuer));
        const auto base = experimental::per_core_allocation::get_per_core_address(*l1_buf->get_device_buffer(coord0), issuer);
        SetRuntimeArgs(program, kernel_handle, issuer, {0, 0, 0, ep.x, ep.y, static_cast<uint32_t>(base)});
    }

    distributed::MeshWorkload work;
    work.add_program(
        distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 0}, distributed::MeshCoordinate{0, 1}),
        std::move(program));
    auto& bound_program = work.get_programs().begin()->second;

    std::vector<AllocatorImpl::L1AllocationPin> pins;
    std::vector<detail::ProgramExecution::NativePayloadRequest> requests;
    for (uint32_t c = 0; c != 2; ++c) {
        const distributed::MeshCoordinate coord{0, c};
        auto* dev = mesh->impl().get_device(coord);
        for (const CoreCoord issuer : {CoreCoord{0, 0}, CoreCoord{1, 0}}) {
            auto pin = dev->allocator_impl()->pin_l1(l1_buf, coord, issuer, BufferRegion{0, 64});
            const auto ep = dev->virtual_noc0_coordinate(0, dev->worker_core_from_logical_core(issuer));
            const auto base =
                experimental::per_core_allocation::get_per_core_address(*l1_buf->get_device_buffer(coord), issuer);
            requests.push_back({
                .program = &bound_program,
                .kernel = kernel_ptr,
                .role = experimental::TensixKernelRole::Brisc,
                .window = 0,
                .coordinate = coord,
                .issuer = issuer,
                .arguments = {ep.x, ep.y, static_cast<uint32_t>(base)},
                .allocation = pin.view(),
            });
            pins.push_back(std::move(pin));
        }
    }

    const std::array workloads{&work};
    auto projection =
        detail::ProgramExecution::prepare_native_payload_projection(*mesh, workloads, std::move(requests));
    auto batch = projection.inspect();
    auto invocation =
        detail::ProgramExecution::acquire_managed(*mesh, workloads, std::move(projection), std::move(batch));
    ASSERT_NE(invocation, nullptr);
    ASSERT_FALSE(invocation->allocation().selections().empty());

    // Claim a dynamic selector lease from the allocation.
    const auto first_niu = invocation->allocation().selections().front().niu;
    auto selector_lease =
        detail::NativeFirmwarePublicationTestAccess::lease_selector(invocation->allocation(), first_niu);
    ASSERT_TRUE(selector_lease.has_value());
    EXPECT_TRUE(invocation->allocation().has_leased_selectors());

    auto& cq = mesh->mesh_command_queue();
    EXPECT_NO_THROW(work.ensure_program_binaries_committed(cq));

    const auto tid = distributed::BeginTraceCapture(mesh.get(), 0);
    try {
        distributed::EnqueueMeshWorkload(cq, work, false);
        FAIL() << "ManagedInvocation with dynamic SelectorLease must reject trace capture";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("SelectorLease or ItemWitnessLease"), std::string::npos)
            << error.what();
    }
    EXPECT_NO_THROW(mesh->end_mesh_trace(0, tid));
    EXPECT_NO_THROW(mesh->release_mesh_trace(tid));

    selector_lease.reset();
    invocation.reset();
    for (auto* dev : mesh->get_devices()) {
        detail::NativeFirmwarePublicationTestAccess::withdraw(context->niu_admission(), dev->id());
    }
}

}  // namespace
}  // namespace tt::tt_metal
