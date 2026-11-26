// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"

// Independent raw SDK negative control. There is intentionally no sparse-set
// filter or managed qualification here: hardware addresses the full rectangle.
void kernel_main() {
    const uint32_t source = get_arg_val<uint32_t>(0);
    const uint32_t destination = get_arg_val<uint32_t>(1);
    const uint32_t bytes = get_arg_val<uint32_t>(2);
    const uint32_t start_x = get_arg_val<uint32_t>(3);
    const uint32_t start_y = get_arg_val<uint32_t>(4);
    const uint32_t end_x = get_arg_val<uint32_t>(5);
    const uint32_t end_y = get_arg_val<uint32_t>(6);
    const uint32_t destinations = get_arg_val<uint32_t>(7);
    CoreLocalMem<uint32_t> payload(source);
    MulticastEndpoint rectangle;
    Noc noc;
    noc.async_write_multicast(
        payload,
        rectangle,
        bytes,
        destinations,
        {},
        {.noc_x_start = start_x, .noc_y_start = start_y, .noc_x_end = end_x, .noc_y_end = end_y, .addr = destination});
    noc.async_write_barrier();
}
