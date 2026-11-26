// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <iosfwd>

namespace tt::tt_metal {

using DeviceAddr = std::uint64_t;

enum class HalProcessorClassType : uint8_t { DM = 0, COMPUTE = 1 };

enum class HalProgrammableCoreType { TENSIX = 0, ACTIVE_ETH = 1, IDLE_ETH = 2, DRAM = 3, DISPATCH = 4, COUNT = 5 };

// Struct of core type, processor class, and processor type to uniquely identify any processor.
struct HalProcessorIdentifier {
    HalProgrammableCoreType core_type = HalProgrammableCoreType::TENSIX;
    HalProcessorClassType processor_class = HalProcessorClassType::DM;
    int processor_type = 0;
};

std::ostream& operator<<(std::ostream&, const HalProcessorIdentifier&);
bool operator<(const HalProcessorIdentifier&, const HalProcessorIdentifier&);
bool operator==(const HalProcessorIdentifier&, const HalProcessorIdentifier&);

enum class HalMemType : uint8_t { L1 = 0, DRAM = 1, HOST = 2, COUNT = 3 };

}  // namespace tt::tt_metal
