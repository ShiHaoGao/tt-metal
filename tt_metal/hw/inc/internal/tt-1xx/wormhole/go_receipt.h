// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hostdev/niu_handoff_contract.h"

namespace wormhole::go_receipt {

// This BRISC owns the receipt until reboot. Make the old generation unreadable
// while clearing the request. Only the receiver may publish a new BootReady.
template <typename Observe>
inline void initialize(volatile tt_niu_handoff_region& region, Observe observe) {
    auto& commit = region.receipt.header.publish_sequence;
    commit = 1;
    observe(commit);
    auto* words = reinterpret_cast<volatile uint32_t*>(&region.request);
#pragma GCC unroll 0
    for (unsigned i = 0; i != sizeof(region.request) / sizeof(uint32_t); ++i) words[i] = 0;
    observe(words[sizeof(region.request) / sizeof(uint32_t) - 1]);
}

template <typename Observe>
inline void publish(volatile tt_niu_handoff_receipt& destination, const tt_niu_handoff_receipt& source, Observe observe) {
    auto* output = reinterpret_cast<volatile uint32_t*>(&destination);
    const auto* input = reinterpret_cast<const uint32_t*>(&source);
    constexpr unsigned words = sizeof(source) / sizeof(uint32_t);
    output[0] = source.header.publish_sequence - 1;
    observe(output[0]);
#pragma GCC unroll 0
    for (unsigned i = 1; i != words; ++i) output[i] = input[i];
    // Wormhole orders stores to a single L1 port. A dependent read of the
    // last body word observes every preceding body write before the commit.
    observe(output[words - 1]);
    output[0] = source.header.publish_sequence;
    observe(output[0]);
}

}  // namespace wormhole::go_receipt
