// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Pure preprocessor constants: dev_mem_map.h is also included by linker
// scripts preprocessed with -E -P -x c. The typed wire contract independently
// asserts these exact sizes and alignments.
#define TT_TENSIX_BOOT_STATE_ABI_VERSION 1
#define TT_TENSIX_BOOT_STATE_ALIGNMENT 32
#define TT_TENSIX_BOOT_STATE_L1_BYTES 160

#define TT_TENSIX_BOOT_CMD_NONE 0
#define TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT 1
#define TT_TENSIX_BOOT_CMD_DRAIN_AFTER_INIT 2
#define TT_TENSIX_BOOT_CMD_PACK_GENESIS 3
#define TT_TENSIX_BOOT_CMD_RELEASE 4

#define TT_TENSIX_BOOT_DRAIN_PHASE_NONE 0
#define TT_TENSIX_BOOT_DRAIN_PHASE_BEFORE_INIT 1
#define TT_TENSIX_BOOT_DRAIN_PHASE_AFTER_INIT 2

#define TT_TENSIX_BOOT_PCBUF_PEER_INIT 1u
#define TT_TENSIX_BOOT_PCBUF_DRAIN_AFTER_INIT 2u
#define TT_TENSIX_BOOT_PCBUF_PACK_GENESIS 3u
#define TT_TENSIX_BOOT_PCBUF_RELEASE 4u
