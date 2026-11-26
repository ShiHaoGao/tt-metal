// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hostdev/native_kernel_contract.h"
#include "hostdev/worker_stream_state_contract.h"
#if (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)) && !defined(PROFILE_KERNEL)
#include "dev_mem_map.h"
#include "hostdev/niu_handoff_contract.h"
#endif

#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
namespace {
__attribute__((used, section(TT_NATIVE_IMAGE_SECTION)))
constexpr tt_native_image_record native_firmware_contract{
    TT_NATIVE_IMAGE_MAGIC,
    TT_NATIVE_IMAGE_ABI_VERSION,
    TT_NATIVE_IMAGE_FIRMWARE,
#if defined(COMPILE_FOR_BRISC)
    TT_NATIVE_ROLE_BRISC,
#elif defined(COMPILE_FOR_NCRISC)
    TT_NATIVE_ROLE_NCRISC,
#else
    TT_NATIVE_ROLE_TRISC0 + COMPILE_FOR_TRISC,
#endif
#if defined(ARCH_BLACKHOLE)
    TT_NATIVE_ARCH_BLACKHOLE,
#else
    TT_NATIVE_ARCH_WORMHOLE,
#endif
    TT_NATIVE_LOADING_DISCRETE,
#if defined(PROFILE_KERNEL) && !defined(PROFILE_STREAMING)
    TT_NATIVE_PROFILE_CLASSIC_DRAM_PROGRAM,
#else
    TT_NATIVE_PROFILE_ABSENT,
#endif
    TT_NATIVE_PRINT_TENSIX_SHARED_BUFFER,
    tt::worker_stream_state::kVersion,
    TT_NATIVE_WORKER_STREAM_SDK,
    0};
#if (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)) && !defined(PROFILE_KERNEL)
// BRISC runs the NIU receiver around every GO and waits for the local
// NCRISC/TRISC completion signals before closing its counters. This record
// describes that firmware protocol; the SDK checks the actual boot and HAL.
static_assert(MEM_NIU_HANDOFF_SIZE == sizeof(tt_niu_handoff_region));
static_assert(MEM_NOC_COUNTER_L1_SIZE == TT_NIU_HANDOFF_COUNTER_BYTES);
__attribute__((used, section(TT_NIU_HANDOFF_SECTION)))
constexpr tt_niu_handoff_record native_niu_handoff_contract{
    TT_NIU_HANDOFF_MAGIC,
    TT_NIU_HANDOFF_VERSION,
    sizeof(tt_niu_handoff_record),
    native_firmware_contract.role,
    native_firmware_contract.architecture,
    TT_NIU_HANDOFF_NOC_COUNT,
    TT_NIU_HANDOFF_SELECTOR_COUNT,
    TT_NIU_HANDOFF_LAYOUT_VERSION,
    TT_NIU_HANDOFF_PROTOCOL,
    MEM_NIU_HANDOFF_BASE,
    MEM_NIU_HANDOFF_SIZE,
    MEM_NOC_COUNTER_BASE,
    MEM_NOC_COUNTER_L1_SIZE,
    TT_NIU_HANDOFF_COUNTER_CONTRACT,
    TT_NIU_HANDOFF_PROCESSOR_MASK,
    TT_NIU_HANDOFF_REQUEST_OFFSET,
    TT_NIU_HANDOFF_REQUEST_BYTES,
    TT_NIU_HANDOFF_RECEIPT_OFFSET,
    TT_NIU_HANDOFF_RECEIPT_BYTES,
#ifdef ARCH_WORMHOLE
    TT_NATIVE_TRAFFIC_ISSUER_LOCAL_V1};
#else
    TT_NIU_TRAFFIC_TRACKED_ISSUING_NIU_V1};
#endif
#endif
}  // namespace
#endif
