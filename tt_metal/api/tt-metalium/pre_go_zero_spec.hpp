// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <vector>
#include <tt-metalium/core_coord.hpp>

namespace tt::tt_metal {

struct PreGoL1ZeroRegion {
    CoreRangeSet cores;       // Logical worker coordinates (CoreType::WORKER)
    uint32_t l1_address = 0;  // Worker L1 byte address
    uint32_t size_bytes = 0;  // Byte length (> 0)
};

struct PreGoStreamCounterZero {
    CoreRangeSet cores;       // Logical worker coordinates (CoreType::WORKER)
    uint32_t reg_address = 0; // 4B-aligned NOC_OVERLAY stream register byte address
};

struct PreGoZeroSpec {
    std::vector<PreGoL1ZeroRegion> l1_regions;
    std::vector<PreGoStreamCounterZero> stream_counters;
    bool empty() const { return l1_regions.empty() && stream_counters.empty(); }
};

}  // namespace tt::tt_metal
