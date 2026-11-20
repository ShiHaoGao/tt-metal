// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
#include "ckernel.h"
#include "internal/firmware_common.h"
#include "risc_common.h"
#include <tensix.h>
#include "hostdev/dev_msgs.h"
#include "hostdev/rta_constants.h"
#include "hostdev/worker_stream_state_contract.h"
#include "internal/native_firmware_contract.h"
#ifdef ARCH_WORMHOLE
#include "internal/tt-1xx/wormhole/pack_boot.h"
#endif
#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
#include "dev_mem_map.h"
#include "hostdev/tensix_boot_state_contract.h"
#endif
#if defined(ARCH_BLACKHOLE)
#include "internal/tensix_boot_state.h"
#endif

#include "tools/profiler/kernel_profiler.hpp"

#include "internal/debug/fw_debug.h"
#include "api/debug/waypoint.h"
#include "api/debug/dprint.h"
#include "api/debug/device_print.h"
#include "internal/debug/stack_usage.h"
#if !defined(UCK_CHLKC_MATH)
#include "internal/circular_buffer_interface.h"
#include "internal/circular_buffer_init.h"
#include "internal/hw_thread.h"
#endif
#include "tt-metalium/circular_buffer_constants.h"
// clang-format on

#if (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)) && COMPILE_FOR_TRISC == 0
__attribute__((used, section(".tt_worker_stream_state")))
const tt::worker_stream_state::ImageRecord worker_stream_state_image{
    tt::worker_stream_state::kVersion,
    static_cast<uint8_t>(tt::worker_stream_state::FirmwareRole::Trisc0), 0, 0};
#endif

#if defined(PROFILE_KERNEL)
namespace kernel_profiler {
uint32_t wIndex __attribute__((used));
uint32_t stackSize __attribute__((used));
uint32_t sums[SUM_COUNT] __attribute__((used));
uint32_t sumIDs[SUM_COUNT] __attribute__((used));
}  // namespace kernel_profiler
#endif

uint32_t tt_l1_ptr* rta_l1_base __attribute__((used));
uint32_t tt_l1_ptr* crta_l1_base __attribute__((used));

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
uint32_t rta_count __attribute__((used));
uint32_t crta_count __attribute__((used));
#endif

uint8_t my_logical_x_ __attribute__((used));
uint8_t my_logical_y_ __attribute__((used));
uint8_t my_relative_x_ __attribute__((used));
uint8_t my_relative_y_ __attribute__((used));

namespace ckernel {

enum class ttRiscCores : std::uint32_t { Unpack = 0, Math = 1, Pack = 2, Brisc = 3, Nrisc = 4 };
// Transition shim
#if defined(__PTR_CONST)
#define PTR_CONST const
#else
#define PTR_CONST
#endif
volatile tt_reg_ptr uint* PTR_CONST reg_base = reinterpret_cast<volatile uint*>(0xFFB10000);
volatile tt_reg_ptr uint* PTR_CONST pc_buf_base = reinterpret_cast<volatile uint*>(PC_BUF_BASE);
volatile tt_reg_ptr uint* PTR_CONST regfile = reinterpret_cast<volatile uint*>(REGFILE_BASE);
#undef PTR_CONST
#if defined(__INSTRN_BUFFER_TOS)
volatile tt_reg_ptr uint32_t* const instrn_buffer = reinterpret_cast<volatile uint32_t*>(INSTRN_BUF_BASE);
#endif
uint32_t cfg_state_id __attribute__((used)) = 0;    // Flip between 0 and 1 to keep state between kernel calls
uint32_t dest_offset_id __attribute__((used)) = 0;  // Flip between 0 and 1 to keep dest pointer between kernel calls

uint32_t op_info_offset __attribute__((used)) = 0;

const uint8_t thread_id = COMPILE_FOR_TRISC;

volatile tt_l1_ptr uint8_t* const trisc_run =
    &((tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE))
         ->subordinate_sync.map[COMPILE_FOR_TRISC + 1];  // first entry is for NCRISC
tt_l1_ptr mailboxes_t* const mailboxes = (tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE);
}  // namespace ckernel

#if !defined(UCK_CHLKC_MATH)
uint32_t tt_l1_ptr* cb_l1_base __attribute__((used));
CBInterface cb_interface[NUM_CIRCULAR_BUFFERS] __attribute__((used));
#endif

#if defined(UCK_CHLKC_UNPACK)
constexpr bool cb_init_read = true;
#else
constexpr bool cb_init_read = false;
#endif
#if defined(UCK_CHLKC_PACK)
constexpr bool cb_init_write = true;
#else
constexpr bool cb_init_write = false;
#endif

using namespace ckernel;


#if defined(ARCH_BLACKHOLE)
namespace {
[[noreturn]] void trap_blackhole_boot_peer() {
    WAYPOINT("TBPT");
    while (true) invalidate_l1_cache();
}

__attribute__((noinline, optimize("Os"))) uint32_t wait_pc_buf_token() {
    uint32_t tok = ckernel::pc_buf_base[0];
    asm volatile("addi x0, %0, 0" :: "r"(tok) : "memory");
    return tok;
}

__attribute__((noinline, optimize("Os"))) void wait_boot_command(
    const volatile tt_tensix_boot_state_region& region, uint64_t expected_gen, uint32_t expected_cmd) {
    const auto invalidate = []() { invalidate_l1_cache(); };
    while (true) {
        uint32_t cmd = TT_TENSIX_BOOT_CMD_NONE;
        uint64_t cmd_gen = 0;
        if (tt::tensix_boot_state::wire::try_read_command(region.control, cmd, cmd_gen, invalidate)) {
            if (cmd == expected_cmd) {
                if (cmd_gen != expected_gen) trap_blackhole_boot_peer();
                return;
            }
            if (cmd != TT_TENSIX_BOOT_CMD_NONE && cmd_gen != expected_gen) trap_blackhole_boot_peer();
        }
    }
}

struct BlackholeTensixBootPeerIO final {
    volatile tt_l1_ptr tt_tensix_boot_state_region* region;
    uint32_t last_token = 0;

    void issueStallWait(uint32_t condition, uint32_t block) {
        if (condition == tt::tensix_boot_state::detail::drainConditions &&
            block == tt::tensix_boot_state::detail::blockAll) {
            TTI_STALLWAIT(0x1ff, 0x1e1f);
        } else {
            trap_blackhole_boot_peer();
        }
    }
    void issueNop() { TTI_NOP; }
    void tensixSync() { ckernel::tensix_sync(); }
    void publishDrainAndParkAck(uint64_t generation, tt::tensix_boot_state::DrainPhase phase) {
        tt::tensix_boot_state::wire::publish_peer_ack(
            region->trisc_drain_ack[COMPILE_FOR_TRISC],
            generation,
            static_cast<uint8_t>(phase),
            true,
            true,
            []() { asm volatile("fence iorw, iorw" ::: "memory"); });
    }
    void waitPcBufCommand() { last_token = wait_pc_buf_token(); }
};

__attribute__((noinline, optimize("Os"))) void run_blackhole_tensix_boot_peer() {
    auto* region = reinterpret_cast<volatile tt_l1_ptr tt_tensix_boot_state_region*>(MEM_TENSIX_BOOT_STATE_SCRATCH);
    const auto invalidate = []() { invalidate_l1_cache(); };
    const uint64_t boot_gen = tt::tensix_boot_state::wire::read_boot_generation(*region, invalidate);
    if (boot_gen == 0) trap_blackhole_boot_peer();

    wait_boot_command(*region, boot_gen, TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT);
    BlackholeTensixBootPeerIO peer_io{region, 0};
    tt::tensix_boot_state::drainAndParkPeer(
        peer_io, boot_gen, tt::tensix_boot_state::DrainPhase::BeforeInitialization);
    if (peer_io.last_token != TT_TENSIX_BOOT_PCBUF_PEER_INIT) trap_blackhole_boot_peer();

#pragma GCC unroll 0
    for (int i = 0; i < 64; i++) {
        regfile[i] = 0;
    }
    reset_cfg_state_id();
#if COMPILE_FOR_TRISC == 0
    {
        volatile uint tt_reg_ptr* cfg = get_cfg_pointer();
        cfg[PRNG_SEED_Seed_Val_ADDR32] = 0;
        riscv_wait(600);
    }
#endif
    peer_io.last_token = wait_pc_buf_token();
    if (peer_io.last_token != TT_TENSIX_BOOT_PCBUF_DRAIN_AFTER_INIT) trap_blackhole_boot_peer();
    wait_boot_command(*region, boot_gen, TT_TENSIX_BOOT_CMD_DRAIN_AFTER_INIT);
    tt::tensix_boot_state::drainAndParkPeer(
        peer_io, boot_gen, tt::tensix_boot_state::DrainPhase::AfterInitialization);

#if COMPILE_FOR_TRISC == 2
    if (peer_io.last_token != TT_TENSIX_BOOT_PCBUF_PACK_GENESIS) trap_blackhole_boot_peer();
    wait_boot_command(*region, boot_gen, TT_TENSIX_BOOT_CMD_PACK_GENESIS);
    TTI_SETADCXY(0b100, 0, 0, 0, 0, 0b1011);
    TTI_SETADCZW(0b100, 0, 0, 0, 0, 0b1111);
    TTI_PACR(0, 0, 0, 0, 0, 1, 0b0001, 0, 0, 0, 1, 1);
    TTI_STALLWAIT(0x1ff, 1u << 3);
    TTI_NOP;
    ckernel::tensix_sync();
    tt::tensix_boot_state::wire::publish_pack_ack(
        region->trisc2_pack_ack,
        boot_gen,
        true,
        true,
        []() { asm volatile("fence iorw, iorw" ::: "memory"); });
    peer_io.last_token = wait_pc_buf_token();
#endif

    if (peer_io.last_token != TT_TENSIX_BOOT_PCBUF_RELEASE) trap_blackhole_boot_peer();
    wait_boot_command(*region, boot_gen, TT_TENSIX_BOOT_CMD_RELEASE);
}
}  // namespace
#endif

#if defined(ARCH_WORMHOLE) && COMPILE_FOR_TRISC == 2
// Called only by BRISC's synchronous boot request after all four physical
// packers have been reset and prior output fragments have been discarded.
__attribute__((noinline, optimize("Os"))) static void initialize_wormhole_pack() {
    TTI_SETC16(CFG_STATE_ID_StateID_ADDR32, 0);
    auto* cfg = get_cfg_pointer();  // Firmware reset_cfg_state_id selected state 0.
    cfg[ADDR_MOD_PACK_SEC0_YsrcIncr_ADDR32] = 0;
    cfg[PCK0_ADDR_BASE_REG_1_Base_ADDR32] = 0;
    constexpr unsigned packConfig[] = {THCON_SEC0_REG1_Row_start_section_size_ADDR32,
                                       THCON_SEC0_REG8_Row_start_section_size_ADDR32,
                                       THCON_SEC1_REG1_Row_start_section_size_ADDR32,
                                       THCON_SEC1_REG8_Row_start_section_size_ADDR32};
#pragma GCC unroll 0
    for (unsigned p : packConfig) {
        cfg[p] = 0;
        cfg[p + 1] = (MEM_ZEROS_BASE >> 4) - 1;
        // Known uncompressed FP16 to FP16, no header subtraction, L1 input
        // override, or output FIFO. Flush itself overrides input count to 0.
        cfg[p + 2] = THCON_SEC0_REG1_Disable_zero_compress_MASK | (1u << THCON_SEC0_REG1_In_data_format_SHAMT) |
                     (1u << THCON_SEC0_REG1_Out_data_format_SHAMT);
        cfg[p + 3] = 0;
    }

    // The physical packers are clean and no other issuer can reach the
    // coprocessor. Use a GPR transition emitted by this thread *behind* the
    // pack wait. It is a completion witness even if PCBuf overrides TTSync.
    constexpr unsigned witness = 63;
    regfile[witness] = 0;
    while (regfile[witness] != 0) {}
    TTI_STALLWAIT(0x1ff, 1u << 13);  // Process all preceding config/GPR stores.
    TTI_NOP;
    TTI_SETADCXY(0b100, 0, 0, 0, 0, 0b1011);
    TTI_SETADCZW(0b100, 0, 0, 0, 0, 0b1111);
    TTI_PACR(0, 0, 0xf, 0, 0, 1, 1);
    TTI_STALLWAIT(0x1ff, 0x78);  // C3-C6 are the four Wormhole packers.
    TTI_NOP;
    TTI_SETDMAREG(0, 1, 0, witness * 2);
    while (regfile[witness] != 1) {}
    tensix_sync();
    regfile[witness] = 0;
    while (regfile[witness] != 0) {}
}
#endif

#ifndef ARCH_BLACKHOLE
static void initialize_worker_registers() {
#pragma GCC unroll 0
    for (int i = 0; i < 64; ++i) regfile[i] = 0;
    reset_cfg_state_id();
    get_cfg_pointer()[PRNG_SEED_Seed_Val_ADDR32] = 0;
    riscv_wait(600);
}
#endif

#if defined(ARCH_WORMHOLE)
namespace {
namespace boot_wire = tt::tensix_boot_state::wire;
namespace pack_boot = wormhole::pack_boot;

[[noreturn]] void reject_wormhole_peer() {
    WAYPOINT("WPKR");
    while (true) invalidate_l1_cache();
}

__attribute__((noinline, optimize("Os"))) void wait_wormhole_command(
    const volatile tt_tensix_boot_state_region& region, uint64_t generation, uint32_t expected) {
    while (true) {
        uint32_t command;
        uint64_t observed;
        if (boot_wire::try_read_command(region.control, command, observed, [] { invalidate_l1_cache(); })) {
            if (command != TT_TENSIX_BOOT_CMD_NONE && observed != generation) reject_wormhole_peer();
            if (command == expected) return;
        }
    }
}

__attribute__((noinline, optimize("Os"))) void park_wormhole_peer(uint8_t marker, uint32_t expectedToken) {
    *trisc_run = marker;
    // Complete the L1 marker before the real blocking PCBuf read. The value
    // dependency avoids the Wormhole TTSync / PCBuf overlapping-load erratum.
    uint8_t observed = *trisc_run;
    asm volatile("addi x0, %0, 0" :: "r"(observed) : "memory");
    uint32_t token = ckernel::pc_buf_base[0];
    if (token != expectedToken) reject_wormhole_peer();
}

__attribute__((noinline, optimize("Os"))) void drain_wormhole_peer(uint8_t marker, uint32_t token) {
    // C0..7 cover Scalar, both Unpackers, four Packers and Matrix. C12..14
    // cover the shared mover, this RISC's MMIO stores and the vector pipeline.
    TTI_STALLWAIT(0x1ff, 0x70ff);
    TTI_NOP;
    tensix_sync();
    park_wormhole_peer(marker, token);
}

__attribute__((noinline, optimize("Os"))) void initialize_wormhole_peer() {
    auto& region = *reinterpret_cast<volatile tt_l1_ptr tt_tensix_boot_state_region*>(MEM_TENSIX_BOOT_STATE_BASE);
    const uint64_t generation = boot_wire::read_boot_generation(region, [] { invalidate_l1_cache(); });
    if (!generation) {
        initialize_worker_registers();
        return;
    }
    wait_wormhole_command(region, generation, TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT);
    drain_wormhole_peer(RUN_SYNC_MSG_BOOT_DRAINED_BEFORE, pack_boot::peerInitToken);
    wait_wormhole_command(region, generation, TT_TENSIX_BOOT_CMD_DRAIN_AFTER_INIT);
    initialize_worker_registers();
    constexpr uint32_t nextToken = COMPILE_FOR_TRISC == 2 ? pack_boot::packToken : pack_boot::releaseToken;
    drain_wormhole_peer(RUN_SYNC_MSG_BOOT_DRAINED_AFTER, nextToken);
#if COMPILE_FOR_TRISC == 2
    wait_wormhole_command(region, generation, TT_TENSIX_BOOT_CMD_PACK_GENESIS);
    initialize_wormhole_pack();
    park_wormhole_peer(RUN_SYNC_MSG_BOOT_PACK_COMPLETE, pack_boot::releaseToken);
#endif
    wait_wormhole_command(region, generation, TT_TENSIX_BOOT_CMD_RELEASE);
}
}  // namespace
#endif

void init_sync_registers() {
    // Only BRISC's admitted SDK/boot reset request enters this function. Keep
    // the architecture's original operand-to-stream mapping. Read each MMIO
    // value back before reporting completion through the L1 mailbox.
    auto write = [](uint32_t operand, tt::worker_stream_state::Counter counter, uint32_t value) {
        volatile uint32_t* pointer = counter == tt::worker_stream_state::Counter::Received
                                         ? get_cb_tiles_received_ptr(operand)
                                         : get_cb_tiles_acked_ptr(operand);
        *pointer = value;
        while (*pointer != value) {}
    };
    tt::worker_stream_state::apply(
        tt::worker_stream_state::Decision::ClearSdkCounters, NUM_CIRCULAR_BUFFERS, write);
}

int main(int argc, char* argv[]) {
    configure_csr();
    WAYPOINT("I");

    do_crt1((uint32_t tt_l1_ptr*)PREPROCESSOR_EXPAND(MEM_TRISC, COMPILE_FOR_TRISC, _INIT_LOCAL_L1_BASE_SCRATCH));

#if defined(ARCH_BLACKHOLE)
    run_blackhole_tensix_boot_peer();
#elif defined(ARCH_WORMHOLE)
    initialize_wormhole_peer();
#else
    initialize_worker_registers();
#endif
    my_logical_x_ = mailboxes->core_info.absolute_logical_x;
    my_logical_y_ = mailboxes->core_info.absolute_logical_y;
    *trisc_run = RUN_SYNC_MSG_DONE;

    DeviceProfilerInit();
    while (1) {
        WAYPOINT("W");
        while (*trisc_run != RUN_SYNC_MSG_GO) {
            if constexpr (COMPILE_FOR_TRISC == 0) {
                if (*trisc_run == RUN_SYNC_MSG_INIT_SYNC_REGISTERS) {
                    init_sync_registers();
                    *trisc_run = RUN_SYNC_MSG_DONE;
                }
            }
#if defined(ARCH_WORMHOLE)
            // Avoid hammering L1 while other cores are trying to work. Seems not to
            // be needed on Blackhole, probably because invalidate_l1_cache takes
            // time.
            asm volatile("nop; nop; nop; nop; nop");
#endif
            invalidate_l1_cache();
        }
        {
            DeviceZoneScopedMainN("TRISC-FW");

            uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
            launch_msg_t* launch_msg = &(mailboxes->launch[launch_msg_rd_ptr]);

            uint32_t kernel_config_base = launch_msg->kernel_config.kernel_config_base[ProgrammableCoreType::TENSIX];

#if !defined(UCK_CHLKC_MATH)
            uint32_t tt_l1_ptr* cb_l1_base =
                (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg->kernel_config.local_cb_offset);
            // Split 64-bit CB mask into 32-bit halves for efficient RISC-V processing
            // Wormhole: lower half only (TRISC memory constraint), Blackhole: both halves
            uint64_t local_cb_mask = launch_msg->kernel_config.local_cb_mask;
            uint32_t local_cb_mask_low = static_cast<uint32_t>(local_cb_mask & 0xFFFFFFFFULL);
            if (local_cb_mask != 0) {
                DeviceZoneScopedN("CBP_FW_LOCAL_CB_INIT");
                if (local_cb_mask_low != 0) {
                    setup_local_cb_read_write_interfaces<cb_init_read, cb_init_write, cb_init_write, false>(
                        cb_l1_base, 0, local_cb_mask_low);
                }
#ifdef ARCH_BLACKHOLE
                uint32_t local_cb_mask_upper = static_cast<uint32_t>(local_cb_mask >> 32);
                if (local_cb_mask_upper != 0) {
                    setup_local_cb_read_write_interfaces<cb_init_read, cb_init_write, cb_init_write, false>(
                        cb_l1_base, 32, local_cb_mask_upper);
                }
#endif
            }

            cb_l1_base = (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg->kernel_config.remote_cb_offset);
            uint32_t end_cb_index = launch_msg->kernel_config.min_remote_cb_start_index;
            // NOC argument is unused
            if (end_cb_index < NUM_CIRCULAR_BUFFERS) {
                DeviceZoneScopedN("CBP_FW_REMOTE_CB_INIT");
                experimental::setup_remote_cb_interfaces<false>(cb_l1_base, end_cb_index, 0, 0, 0, 0);
            }
#endif

            rta_l1_base =
                (uint32_t tt_l1_ptr*)(kernel_config_base +
                                      launch_msg->kernel_config.rta_offset[internal_::get_hw_thread_idx()].rta_offset);
            crta_l1_base =
                (uint32_t tt_l1_ptr*)(kernel_config_base +
                                      launch_msg->kernel_config.rta_offset[internal_::get_hw_thread_idx()].crta_offset);
#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
            // Initialize RTA count from L1 memory
            // Set to 0 if: 1. offset is sentinel (no args set)
            //              2. memory contains known garbage pattern 0xBEEF#### (uninitialized slot)
            if (launch_msg->kernel_config.rta_offset[internal_::get_hw_thread_idx()].rta_offset ==
                    RTA_CRTA_NO_ARGS_SENTINEL ||
                ((rta_l1_base[0] & 0xFFFF0000) == WATCHER_RTA_UNSET_PATTERN)) {
                rta_count = 0;
            } else {
                rta_count = rta_l1_base[0];
                rta_l1_base += 1;  // Skip count word
            }

            // Initialize CRTA count from L1 memory
            // Set to 0 if: 1. offset is sentinel (no common args set)
            //              2. memory contains known garbage pattern 0xBEEF#### (unicast mode, kernel has no CRTAs)
            if (launch_msg->kernel_config.rta_offset[internal_::get_hw_thread_idx()].crta_offset ==
                    RTA_CRTA_NO_ARGS_SENTINEL ||
                ((crta_l1_base[0] & 0xFFFF0000) == WATCHER_RTA_UNSET_PATTERN)) {
                crta_count = 0;
            } else {
                crta_count = crta_l1_base[0];
                crta_l1_base += 1;  // Skip count word
            }
#endif
            my_relative_x_ = my_logical_x_ - launch_msg->kernel_config.sub_device_origin_x;
            my_relative_y_ = my_logical_y_ - launch_msg->kernel_config.sub_device_origin_y;

            WAYPOINT("R");
            int index =
                static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::MATH0) + thread_id;
            uint32_t kernel_lma = (kernel_config_base + launch_msg->kernel_config.kernel_text_offset[index]);
            auto stack_free = reinterpret_cast<uint32_t (*)()>(kernel_lma)();
            record_stack_usage(stack_free);
            WAYPOINT("D");
            DEVICE_PRINT_KERNEL_FINISHED();

        }  // Profiler and device-print tails finish before subordinate DONE.

        // Signal completion
        tensix_sync();
#if defined(ARCH_BLACKHOLE)
        // Publish profiler L1 writes before BRISC receives this processor's DONE.
        asm volatile("fence iorw, iorw" ::: "memory");
#endif
        *trisc_run = RUN_SYNC_MSG_DONE;
    }
}
