// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/device_types.hpp>

#include <cstdint>
#include <utility>

namespace tt {
class Cluster;

class WorkerResetOrigin {
public:
    WorkerResetOrigin(const WorkerResetOrigin&) = delete;
    WorkerResetOrigin& operator=(const WorkerResetOrigin&) = delete;
    WorkerResetOrigin(WorkerResetOrigin&& other) noexcept :
        cluster_(std::exchange(other.cluster_, nullptr)), chip_(other.chip_), uid_(other.uid_), worker_(other.worker_),
        epoch_(other.epoch_), lease_id_(other.lease_id_) {}
    const tt_metal::CoreCoord& physical_worker() const { return worker_; }
    uint64_t reset_epoch() const { return epoch_; }
    uint64_t lease_id() const { return lease_id_; }
    bool current(const Cluster& cluster, ChipId chip) const;

private:
    friend class Cluster;
    WorkerResetOrigin(const Cluster& cluster, ChipId chip, uint64_t uid, tt_metal::CoreCoord worker, uint64_t epoch, uint64_t lease_id) :
        cluster_(&cluster), chip_(chip), uid_(uid), worker_(worker), epoch_(epoch), lease_id_(lease_id) {}
    const Cluster* cluster_;
    ChipId chip_;
    uint64_t uid_;
    tt_metal::CoreCoord worker_;
    uint64_t epoch_;
    uint64_t lease_id_;
};
}  // namespace tt
