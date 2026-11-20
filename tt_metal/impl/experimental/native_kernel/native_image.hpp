// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include "llrt/worker_reset_origin.hpp"
#include <stdexcept>
#include <umd/device/types/cluster_descriptor_types.hpp>
#include "tt-metalium/experimental/native_kernel.hpp"
#include "llrt/tt_memory.h"

namespace tt::tt_metal::detail { class NiuLedger; class ProgramExecution; struct NativeFirmwarePublicationTestAccess; struct WorkerStreamStateTestAccess; }
namespace tt::tt_metal { class NiuAdmission; class Hal; }

namespace tt::tt_metal::experimental::native_detail {
// Correlation numbers only; they never authorize a boot or an invocation.
inline uint64_t next_handoff_identity(std::atomic<uint64_t>& next) {
    auto current = next.load(std::memory_order_relaxed);
    for (;;) {
        if (current == 0 || current == std::numeric_limits<uint64_t>::max())
            throw std::overflow_error("NIU handoff identity space exhausted");
        if (next.compare_exchange_weak(
                current, current + 1, std::memory_order_relaxed, std::memory_order_relaxed))
            return current;
    }
}

class NativeImageAccess {
public:
    static const ll_api::memory& memory(const KernelElfImage&);
    static const ll_api::memory& memory(const FirmwareBundle&, TensixKernelRole);
    // Receive image architecture and role-specific loading against the actual
    // HAL. This does not establish firmware boot or deployment admission.
    static void validate_target(const KernelElfImage&, const Hal&);
    static void validate_compute(const NativeComputeConfig&);
    static void validate_niu_handoff(const FirmwareBundle&, const Hal&);
};

// Constructor is reachable only at the successful firmware boot seam. A
// retained state becomes invalid on teardown even while Programs retain it.
class LoadedFirmware {
public:
    const FirmwareBundle& bundle() const { return bundle_; }
    bool live() const { return live_.load(); }
    struct WorkerResetIdentity {
        uint64_t reset_epoch;
        uint64_t lease_id;
        uint64_t boot_cookie;
        uint64_t firmware_generation;
    };
    // Observation only. Journal state, issued GO and clean retirement are
    // independent owners. A retained correlation cannot grant worker state.
    std::optional<WorkerResetIdentity> worker_reset_identity(
        const ::tt::Cluster& cluster, ChipId chip, CoreCoord physical_worker) const {
        if (!live() || !tensix_boot_generation_ || !reset_origin_ ||
            reset_origin_->physical_worker() != physical_worker || !reset_origin_->current(cluster, chip))
            return std::nullopt;
        return WorkerResetIdentity{reset_origin_->reset_epoch(), reset_origin_->lease_id(),
                                   boot_cookie_, tensix_boot_generation_};
    }
private:
    uint64_t boot_cookie() const { return boot_cookie_; }
    static uint64_t allocate_boot_cookie() { return next_handoff_identity(next_boot_cookie_); }
    LoadedFirmware(
        FirmwareBundle bundle,
        std::shared_ptr<::tt::tt_metal::detail::NiuLedger> niu_ledger,
        uint64_t boot_cookie = allocate_boot_cookie(),
        uint64_t tensix_boot_generation = 0,
        std::optional<::tt::WorkerResetOrigin> reset_origin = std::nullopt) :
        bundle_(std::move(bundle)), niu_ledger_(std::move(niu_ledger)),
        boot_cookie_(boot_cookie), tensix_boot_generation_(tensix_boot_generation),
        reset_origin_(std::move(reset_origin)) {
        if (boot_cookie_ == 0)
            throw std::invalid_argument("LoadedFirmware requires a nonzero boot cookie");
    }
    void withdraw() const { live_.store(false); }
    FirmwareBundle bundle_;
    // Retains this actual boot's ledger without exposing its allocation or
    // cleanup algorithms to firmware consumers.
    std::shared_ptr<::tt::tt_metal::detail::NiuLedger> niu_ledger_;
    uint64_t boot_cookie_;
    // Host half of the separate reset protocol. Only a same-generation
    // BRISC/peer completion read from the original worker can realize it.
    const uint64_t tensix_boot_generation_;
    const std::optional<::tt::WorkerResetOrigin> reset_origin_;
    inline static std::atomic<uint64_t> next_boot_cookie_{1};
    mutable std::atomic<bool> live_{true};
    friend class ::tt::tt_metal::RiscFirmwareInitializer;
    friend class ::tt::tt_metal::NiuAdmission;
    friend class ::tt::tt_metal::detail::ProgramExecution;
    friend struct ::tt::tt_metal::detail::NativeFirmwarePublicationTestAccess;
    friend struct ::tt::tt_metal::detail::WorkerStreamStateTestAccess;
};
}  // namespace tt::tt_metal::experimental::native_detail

namespace tt::tt_metal {
// Physical chip IDs retain every boot generation for a mesh deployment.
using FirmwareDeployments =
    std::map<ChipId, std::shared_ptr<const experimental::native_detail::LoadedFirmware>>;
}
