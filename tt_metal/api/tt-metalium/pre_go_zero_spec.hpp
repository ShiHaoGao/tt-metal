// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <vector>
#include <tt-metalium/core_coord.hpp>

namespace tt::tt_metal {

struct PreGoL1ZeroRegion {
    CoreRangeSet cores;
    uint32_t l1_address = 0;
    uint32_t size_bytes = 0;
};

struct PreGoStreamCounterZero {
    CoreRangeSet cores;
    uint32_t reg_address = 0;
};

struct PreGoZeroSpec {
    std::vector<PreGoL1ZeroRegion> l1_regions;
    std::vector<PreGoStreamCounterZero> stream_counters;
    bool empty() const { return l1_regions.empty() && stream_counters.empty(); }
};

}  // namespace tt::tt_metal
