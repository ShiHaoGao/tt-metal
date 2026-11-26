// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/** @file @brief Main firmware code */

#include <cstdint>

// clang-format off
#undef PROFILE_NOC_EVENTS
#include "risc_common.h"
#include "tensix.h"
#include "tensix_types.h"
#include "noc.h"
#include "noc_overlay_parameters.h"
#include "stream_io_map.h"
#include "c_tensix_core.h"
#ifdef ARCH_BLACKHOLE
#include "dst_initialization.h"
#endif
#include "tdma_xmov.h"
#include "noc_nonblocking_api.h"
#include "internal/firmware_common.h"
#include "api/debug/kernel_profiler.hpp"
#include "internal/profiler/perf_counters.hpp"
#include "hostdev/dev_msgs.h"
#include "hostdev/worker_stream_state_contract.h"
#include "internal/native_firmware_contract.h"
#ifdef ARCH_WORMHOLE
#include "internal/tt-1xx/wormhole/go_receipt.h"
#include "internal/tt-1xx/wormhole/pack_boot.h"
#endif
#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
#include "hostdev/tensix_boot_state_contract.h"
#endif
#if defined(ARCH_BLACKHOLE) || (defined(ARCH_WORMHOLE) && !defined(PROFILE_KERNEL))
#define TT_FIRMWARE_NIU_RECEIVER
#include "internal/niu_handoff.h"
#endif
#ifdef ARCH_BLACKHOLE
#include "internal/tensix_boot_state.h"
#endif
#include "hostdev/remote_dfb_constants.h"
#include "internal/risc_attribs.h"
#include "internal/circular_buffer_interface.h"
#include "internal/circular_buffer_init.h"
#include "internal/hw_thread.h"
#include "dev_mem_map.h"
#include "noc_overlay_parameters.h"

#include "internal/debug/watcher_common.h"
#include "api/debug/waypoint.h"
#include "api/debug/dprint.h"
#include "api/debug/device_print.h"
#include "internal/debug/stack_usage.h"
#include "api/debug/checkpoint.h"
#if defined(BLAZE_RUNTIME_RELOAD)
#include "runtime_reload.h"
#else
#include "internal/runtime_reload.h"
#endif

// clang-format on

#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
__attribute__((used, section(".tt_worker_stream_state")))
const tt::worker_stream_state::ImageRecord worker_stream_state_image{
    tt::worker_stream_state::kVersion,
    static_cast<uint8_t>(tt::worker_stream_state::FirmwareRole::Brisc), 0, 0};
#endif

// Global so triage can see these values.
uint8_t noc_index;
uint8_t noc_mode = DM_DEDICATED_NOC;

constexpr uint32_t RISCV_IC_BRISC_MASK = 0x1;
constexpr uint32_t RISCV_IC_NCRISC_MASK = 0x10;
constexpr uint32_t RISCV_IC_TRISC0_MASK = 0x2;
constexpr uint32_t RISCV_IC_TRISC1_MASK = 0x4;
constexpr uint32_t RISCV_IC_TRISC2_MASK = 0x8;
constexpr uint32_t RISCV_IC_TRISC_ALL_MASK = RISCV_IC_TRISC0_MASK | RISCV_IC_TRISC1_MASK | RISCV_IC_TRISC2_MASK;

tt_l1_ptr mailboxes_t* const mailboxes = (tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE);
tt_l1_ptr subordinate_map_t* const subordinate_sync = (subordinate_map_t*)mailboxes->subordinate_sync.map;

c_tensix_core core;

volatile tt_l1_ptr uint32_t* instrn_buf[MAX_THREADS];
volatile tt_l1_ptr uint32_t* pc_buf[MAX_THREADS];
volatile tt_l1_ptr uint32_t* mailbox[MAX_THREADS];

uint8_t my_x[NUM_NOCS] __attribute__((used));
uint8_t my_y[NUM_NOCS] __attribute__((used));
uint8_t my_logical_x_ __attribute__((used));
uint8_t my_logical_y_ __attribute__((used));
uint8_t my_relative_x_ __attribute__((used));
uint8_t my_relative_y_ __attribute__((used));

uint32_t noc_reads_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_num_issued[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_writes_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_nonposted_atomics_acked[NUM_NOCS] __attribute__((used));
uint32_t noc_posted_writes_num_issued[NUM_NOCS] __attribute__((used));

// Boot, stage transitions and profiler controls use the same five-counter
// snapshot. Retain the register-read order in the original hardware helper.
__attribute__((noinline)) static void initialize_control_counters(uint32_t noc) {
    noc_local_state_init(noc);
}

// GO and unmanaged control completion issue the same dispatcher write. Keep
// that MMIO sequence in one body while each caller retains its own ordering.
__attribute__((noinline)) static void notify_dispatcher(uint64_t dispatch_addr, uint8_t dispatch_noc) {
    notify_dispatch_core_done(dispatch_addr, dispatch_noc);
}

struct LaunchNotification {
    launch_msg_t* launch_msg_address;
    uint32_t launch_msg_rd_ptr;
    decltype(launch_msg_t{}.kernel_config.mode) dispatch_mode;

    void operator()() const {
        // A preloaded launch may enter before GO arrives. Snapshot its
        // notification only after the real GO was consumed, before DONE.
        const uint32_t go_message_index = mailboxes->go_message_index;
        const uint64_t dispatch_addr = calculate_dispatch_addr(&mailboxes->go_messages[go_message_index]);
        mailboxes->go_messages[go_message_index].signal = RUN_MSG_DONE;
        DEVICE_PRINT_KERNEL_FINISHED();

        // Notify dispatcher core that tensix has completed running kernels, if the launch_msg was populated
        if (dispatch_mode == DISPATCH_MODE_DEV) {
            // Set launch message to invalid, so that the next time this slot is encountered, kernels are only run
            // if a valid launch message is sent.
            launch_msg_address->kernel_config.enables = 0;
            launch_msg_address->kernel_config.preload = 0;
            DEBUG_SANITIZE_NOC_ADDR(noc_index, dispatch_addr, 4);
            // Only executed if watcher is enabled. Ensures that we don't report stale data due to invalid launch
            // messages in the ring buffer. Must be executed before the atomic increment, as after that the launch
            // message is no longer owned by us.
            CLEAR_PREVIOUS_LAUNCH_MESSAGE_ENTRY_FOR_WATCHER();
            notify_dispatcher(dispatch_addr, noc_index);
            mailboxes->launch_msg_rd_ptr = (launch_msg_rd_ptr + 1) & (launch_msg_buffer_num_entries - 1);
        }
    }
};

#ifdef TT_FIRMWARE_NIU_RECEIVER
namespace {
#ifdef ARCH_WORMHOLE
tt::niu_handoff::WormholeReceiver niu_handoff_receiver;
#else
tt::niu_handoff::Receiver niu_handoff_receiver;
#endif
volatile tt::niu_handoff::Admission niu_handoff_failure = tt::niu_handoff::Admission::Disabled;

[[noreturn]] void reject_niu_handoff() {
    niu_handoff_failure = tt::niu_handoff::Admission::Rejected;
    WAYPOINT("NIUH");
    while (true) invalidate_l1_cache();
}

struct NiuHandoffIO {
    const LaunchNotification* notify_body = nullptr;

    void invalidate() {
#ifdef ARCH_WORMHOLE
        // L1 is uncached on Wormhole. Individual L1 reads below carry the
        // request dependency and ordered publication uses store/readback.
        asm volatile("" ::: "memory");
#else
        // On Blackhole the same full fence also invalidates the L1 cache.
        // Keep the compiler memory barrier without issuing that fence twice.
        asm volatile("fence iorw, iorw" ::: "memory");
#endif
    }
    static void observeStore(volatile tt_l1_ptr uint32_t& word) {
#ifdef ARCH_WORMHOLE
        asm volatile("addi x0, %0, 0" :: "r"(word) : "memory");
#else
        asm volatile("fence iorw, iorw" ::: "memory");
#endif
    }
    void poll() { invalidate(); }
    uint32_t requestGeneration() {
        auto* region = reinterpret_cast<volatile tt_l1_ptr tt_niu_handoff_region*>(MEM_NIU_HANDOFF_BASE);
        return region->request.request_generation;
    }
    __attribute__((noinline, optimize("no-tree-loop-optimize"))) tt_niu_handoff_request readRequest() {
        tt_niu_handoff_request result;
        auto* source = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NIU_HANDOFF_BASE);
        auto* destination = reinterpret_cast<uint32_t*>(&result);
#pragma GCC unroll 0
        for (unsigned word = 0; word != sizeof(result) / sizeof(uint32_t); ++word)
            destination[word] = source[word];
        return result;
    }
    uint8_t subordinateSignal(unsigned role) {
        auto* signals = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(subordinate_sync);
        return signals[role];
    }
    static constexpr uint8_t doneSignal() { return RUN_SYNC_MSG_DONE; }
    uint32_t sourceExpected(unsigned noc, unsigned risc, unsigned counter) {
        auto* counters = reinterpret_cast<volatile tt_l1_ptr NocBarrierCounter*>(MEM_NOC_COUNTER_BASE);
        return counters->noc[noc].risc[risc].barrier[counter];
    }
    uint32_t observedCounter(unsigned noc, unsigned counter) {
        static constexpr uint32_t status[] = {NIU_MST_RD_RESP_RECEIVED, NIU_MST_NONPOSTED_WR_REQ_SENT,
                                      NIU_MST_WR_ACK_RECEIVED, NIU_MST_ATOMIC_RESP_RECEIVED,
                                      NIU_MST_POSTED_WR_REQ_SENT};
        return NOC_STATUS_READ_REG(noc, status[counter]);
    }
    uint32_t controlExpected(unsigned noc, unsigned counter) {
        static uint32_t* const banks[] = {
            noc_reads_num_issued, noc_nonposted_writes_num_issued, noc_nonposted_writes_acked,
            noc_nonposted_atomics_acked, noc_posted_writes_num_issued};
        if (counter >= TT_NIU_HANDOFF_COUNTER_COUNT) reject_niu_handoff();
        return banks[counter][noc];
    }
    __attribute__((noinline, optimize("no-tree-loop-optimize"))) static void initializeCommands() {
        noc_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    }
    __attribute__((noinline, optimize("no-tree-loop-optimize"))) void rebaseControl() {
#pragma GCC unroll 0
        for (unsigned noc = 0; noc != NUM_NOCS; ++noc) initialize_control_counters(noc);
    }
    void notify() { (*notify_body)(); }
    bool descriptorReady(unsigned noc, unsigned buffer) { return noc_cmd_buf_ready(noc, buffer); }
    void descriptorReadback(unsigned noc, unsigned buffer) {
        const uint32_t status = NOC_CMD_BUF_READ_REG(noc, buffer, NOC_CMD_CTRL);
#ifdef ARCH_WORMHOLE
        // A command store may otherwise be bypassed by the counter read.
        asm volatile("addi x0, %0, 0" :: "r"(status) : "memory");
#else
        (void)status;
#endif
    }
    tt_niu_handoff_selector_observation selectorObserved(unsigned noc, unsigned selector) {
        return {NOC_STATUS_READ_REG(noc, NIU_MST_REQS_OUTSTANDING_ID(selector)),
                NOC_STATUS_READ_REG(noc, NIU_MST_WRITE_REQS_OUTGOING_ID(selector))};
    }
    void invalidateReceipt() {
        auto* sequence = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            MEM_NIU_HANDOFF_BASE + offsetof(tt_niu_handoff_region, receipt));
        *sequence = UINT32_MAX;
        observeStore(*sequence);
    }
    void publish(const tt_niu_handoff_receipt& receipt) {
        auto* destination = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            MEM_NIU_HANDOFF_BASE + offsetof(tt_niu_handoff_region, receipt));
#ifdef ARCH_WORMHOLE
        auto& output = *reinterpret_cast<volatile tt_l1_ptr tt_niu_handoff_receipt*>(destination);
        wormhole::go_receipt::publish(output, receipt, observeStore);
#else
        auto* source = reinterpret_cast<const uint32_t*>(&receipt);
        destination[0] = receipt.header.publish_sequence - 1;
        observeStore(destination[0]);
#pragma GCC unroll 0
        for (unsigned word = 1; word != sizeof(receipt) / sizeof(uint32_t); ++word)
            destination[word] = source[word];
        observeStore(destination[sizeof(receipt) / sizeof(uint32_t) - 1]);
        destination[0] = receipt.header.publish_sequence;
        observeStore(destination[0]);
#endif
    }
};
}  // namespace
#endif

CBInterface cb_interface[NUM_CIRCULAR_BUFFERS] __attribute__((used));

uint32_t tt_l1_ptr* rta_l1_base __attribute__((used));
uint32_t tt_l1_ptr* crta_l1_base __attribute__((used));
uint32_t tt_l1_ptr* sem_l1_base[ProgrammableCoreType::COUNT] __attribute__((used));

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT)
uint32_t rta_count __attribute__((used));
uint32_t crta_count __attribute__((used));
#endif

// These arrays are stored in local memory of FW, but primarily used by the kernel which shares
// FW symbols. Hence mark these as 'used' so that FW compiler doesn't optimize it out.
bank_noc_xy_t dram_bank_to_noc_xy[NUM_NOCS][NUM_DRAM_BANKS] __attribute__((used));
bank_noc_xy_t l1_bank_to_noc_xy[NUM_NOCS][NUM_L1_BANKS] __attribute__((used));
int32_t bank_to_dram_offset[NUM_DRAM_BANKS] __attribute__((used));
int32_t bank_to_l1_offset[NUM_L1_BANKS] __attribute__((used));
uint8_t prev_noc_mode = DM_DEDICATED_NOC;

// These arrays are used to store the worker logical to virtual coordinate mapping
// Round up to nearest multiple of 4 to ensure uint32_t alignment for L1 to local copies
uint8_t worker_logical_col_to_virtual_col[round_up_to_mult_of_4(noc_size_x)] __attribute__((used));
uint8_t worker_logical_row_to_virtual_row[round_up_to_mult_of_4(noc_size_y)] __attribute__((used));

#define MEM_MOVER_VIEW_IRAM_BASE_ADDR (0x4 << 12)

#if defined(PROFILE_KERNEL)
namespace kernel_profiler {
uint32_t wIndex __attribute__((used));
uint32_t stackSize __attribute__((used));
uint32_t sums[SUM_COUNT] __attribute__((used));
uint32_t sumIDs[SUM_COUNT] __attribute__((used));
uint32_t traceCount __attribute__((used));
}  // namespace kernel_profiler
#endif

void enable_power_management() {
    // Mask and Hyst taken from tb_tensix math_tests
    uint32_t pm_mask = 0xFFFF;
    uint32_t pm_hyst = 32;

#ifdef ARCH_BLACKHOLE
    uint32_t hyst_val = pm_hyst;
#else
    // Important: program hyteresis first then enable, otherwise the en_pulse will fail to latch the value
    uint32_t hyst_val = pm_hyst & 0x7f;
#endif

    {
        // Program slightly off values for each CG
        uint32_t hyst0_reg_data = ((hyst_val) << 24) | ((hyst_val) << 16) | ((hyst_val) << 8) | hyst_val;
        uint32_t hyst1_reg_data = ((hyst_val) << 24) | ((hyst_val) << 16) | ((hyst_val) << 8) | hyst_val;
        uint32_t hyst2_reg_data = ((hyst_val) << 24) | ((hyst_val) << 16) | ((hyst_val) << 8) | hyst_val;

        // Force slightly off values for each CG
        // uint32_t hyst0_reg_data = ((hyst_val+3) << 24) | ((hyst_val+2) << 16) | ((hyst_val+1) << 8) | (hyst_val+0);
        // uint32_t hyst1_reg_data = ((hyst_val-4) << 24) | ((hyst_val-3) << 16) | ((hyst_val-2) << 8) | (hyst_val-1);
        // uint32_t hyst2_reg_data = ((hyst_val-6) << 24) | ((hyst_val-5) << 16) | ((hyst_val+5) << 8) | (hyst_val+4);
        WRITE_REG(RISCV_DEBUG_REG_CG_CTRL_HYST0, hyst0_reg_data);
        WRITE_REG(RISCV_DEBUG_REG_CG_CTRL_HYST1, hyst1_reg_data);
        WRITE_REG(RISCV_DEBUG_REG_CG_CTRL_HYST2, hyst2_reg_data);
    }

#ifdef ARCH_BLACKHOLE
    /*FIXME: need to deal with srcb ctrl bit not fitting in 16 bits. For  */
    /*now just always turn it on */
    *((volatile uint32_t*)RISCV_DEBUG_REG_CG_CTRL_EN) = 0x10000 | (pm_mask);
#else
    // core.ex_setc16(CG_CTRL_EN_Hyst_ADDR32, command_data[1] >> 16, instrn_buf[0]);
    core.ex_setc16(CG_CTRL_EN_Regblocks_ADDR32, pm_mask, instrn_buf[0]);
#endif

    if (((pm_mask & 0x0100) >> 8) == 1) {  // enable noc clk gatting

        uint32_t hyst_val = pm_hyst & 0x7f;

        // FFB4_0090 - set bit 0 (overlay clkgt en)
        core.write_stream_register(
            0,
            STREAM_PERF_CONFIG_REG_INDEX,
            pack_field(1, CLOCK_GATING_EN_WIDTH, CLOCK_GATING_EN) |
                pack_field(hyst_val, CLOCK_GATING_HYST_WIDTH, CLOCK_GATING_HYST) |
                // XXX: This is a performance optimization for relay streams, not power management related
                pack_field(32, PARTIAL_SEND_WORDS_THR_WIDTH, PARTIAL_SEND_WORDS_THR));

        // FFB2_0100 - set bit 0 (NOC0 NIU clkgt en)
        uint32_t oldval;
        oldval = NOC_READ_REG(NOC0_REGS_START_ADDR + 0x100);
        oldval = (oldval & 0xFFFFFF00) | 1 | (hyst_val << 1);
        NOC_WRITE_REG(NOC0_REGS_START_ADDR + 0x100, oldval);

        // FFB2_0104 - set bit 0 (NOC0 router clkgt en)
        oldval = NOC_READ_REG(NOC0_REGS_START_ADDR + 0x104);
        oldval = (oldval & 0xFFFFFF00) | 1 | (hyst_val << 1);
        NOC_WRITE_REG(NOC0_REGS_START_ADDR + 0x104, oldval);

        // FFB3_0100 - set bit 0 (NOC1 NIU clkgt en)
        oldval = NOC_READ_REG(NOC1_REGS_START_ADDR + 0x100);
        oldval = (oldval & 0xFFFFFF00) | 1 | (hyst_val << 1);
        NOC_WRITE_REG(NOC1_REGS_START_ADDR + 0x100, oldval);

        // FFB3_0104 - set bit 0 (NOC1 router clkgt en)
        oldval = NOC_READ_REG(NOC1_REGS_START_ADDR + 0x104);
        oldval = (oldval & 0xFFFFFF00) | 1 | (hyst_val << 1);
        NOC_WRITE_REG(NOC1_REGS_START_ADDR + 0x104, oldval);
    }
}

void set_deassert_addresses() {
#ifdef ARCH_BLACKHOLE
    WRITE_REG(RISCV_DEBUG_REG_NCRISC_RESET_PC, MEM_NCRISC_FIRMWARE_BASE);
    WRITE_REG(RISCV_DEBUG_REG_TRISC0_RESET_PC, MEM_TRISC0_FIRMWARE_BASE);
    WRITE_REG(RISCV_DEBUG_REG_TRISC1_RESET_PC, MEM_TRISC1_FIRMWARE_BASE);
    WRITE_REG(RISCV_DEBUG_REG_TRISC2_RESET_PC, MEM_TRISC2_FIRMWARE_BASE);
    WRITE_REG(RISCV_DEBUG_REG_TRISC_RESET_PC_OVERRIDE, 0b111);
    WRITE_REG(RISCV_DEBUG_REG_NCRISC_RESET_PC_OVERRIDE, 0x1);
#else
    volatile tt_reg_ptr uint32_t* cfg_regs = core.cfg_regs_base(0);

    cfg_regs[NCRISC_RESET_PC_PC_ADDR32] = MEM_NCRISC_FIRMWARE_BASE;
    cfg_regs[TRISC_RESET_PC_SEC0_PC_ADDR32] = MEM_TRISC0_FIRMWARE_BASE;
    cfg_regs[TRISC_RESET_PC_SEC1_PC_ADDR32] = MEM_TRISC1_FIRMWARE_BASE;
    cfg_regs[TRISC_RESET_PC_SEC2_PC_ADDR32] = MEM_TRISC2_FIRMWARE_BASE;
    cfg_regs[TRISC_RESET_PC_OVERRIDE_Reset_PC_Override_en_ADDR32] = 0b111;
    cfg_regs[NCRISC_RESET_PC_OVERRIDE_Reset_PC_Override_en_ADDR32] = 0x1;
#endif
}

#ifndef ARCH_BLACKHOLE
static void initialize_worker_coprocessor() {
    core.ex_zeroacc(instrn_buf[0]);

    // Enable CC stack
    core.ex_encc(instrn_buf[0]);

    // Set default sfpu constant register state
    core.ex_load_const(instrn_buf[0]);

    // Enable ECC scrubber
    core.ex_rmw_cfg(0, ECC_SCRUBBER_Enable_RMW, 1);
    core.ex_rmw_cfg(0, ECC_SCRUBBER_Scrub_On_Error_RMW, 1);
    core.ex_rmw_cfg(0, ECC_SCRUBBER_Delay_RMW, 0x100);

    core.initialize_tensix_semaphores(instrn_buf[0]);
}
#endif

void device_setup() {
    instrn_buf[0] = core.instrn_buf_base(0);
    instrn_buf[1] = core.instrn_buf_base(1);
    instrn_buf[2] = core.instrn_buf_base(2);

    pc_buf[0] = core.pc_buf_base(0);
    pc_buf[1] = core.pc_buf_base(1);
    pc_buf[2] = core.pc_buf_base(2);

    volatile tt_reg_ptr uint32_t* cfg_regs = core.cfg_regs_base(0);

    // FIXME MT: enable later
    // enable_power_management();

#ifdef ARCH_BLACKHOLE
    // Disable DEST CG
    *((volatile uint32_t*)RISCV_DEBUG_REG_DEST_CG_CTRL) = 0;
#endif

    WRITE_REG(RISCV_TDMA_REG_CLK_GATE_EN, 0x3f);  // Enable clock gating

    noc_set_active_instance(0);
    uint32_t niu_cfg0 = noc_get_cfg_reg(NIU_CFG_0);
    noc_set_cfg_reg(NIU_CFG_0, niu_cfg0 | 0x1);
    uint32_t router_cfg0 = noc_get_cfg_reg(ROUTER_CFG_0);
    noc_set_cfg_reg(ROUTER_CFG_0, router_cfg0 | 0x1);

    noc_set_active_instance(1);
    uint32_t niu_cfg1 = noc_get_cfg_reg(NIU_CFG_0);
    noc_set_cfg_reg(NIU_CFG_0, niu_cfg1 | 0x1);
    uint32_t router_cfg1 = noc_get_cfg_reg(ROUTER_CFG_0);
    noc_set_cfg_reg(ROUTER_CFG_0, router_cfg1 | 0x1);
    noc_set_active_instance(0);

    set_deassert_addresses();

    wzeromem(MEM_ZEROS_BASE, MEM_ZEROS_SIZE);

    // Invalidate tensix icache for all 4 risc cores
    cfg_regs[RISCV_IC_INVALIDATE_InvalidateAll_ADDR32] =
        RISCV_IC_BRISC_MASK | RISCV_IC_TRISC_ALL_MASK | RISCV_IC_NCRISC_MASK;



    // // unpacker semaphore
    // core.ex_sem_init(semaphore::UNPACK_MISC, 1, 1, instrn_buf[0]);

    // // unpacker sync semaphore
    // core.ex_sem_init(semaphore::UNPACK_SYNC, 2, 0, instrn_buf[0]);

    // // config state semaphore
    // core.ex_sem_init(semaphore::CFG_STATE_BUSY, MAX_CONFIG_STATES, 0, instrn_buf[0]);
}

inline void deassert_ncrisc_trisc() {
    // Below sets ncrisc to go so we can wait until it is cleared on first iteration
    subordinate_sync->all = RUN_SYNC_MSG_ALL_INIT;

    // Bring ncrisc/triscs out of reset
    deassert_all_reset();
}

inline void run_triscs(uint32_t enables) {
    // Wait for init_sync_registers to complete. Should always be done by the time we get here.
    while (subordinate_sync->trisc0 != RUN_SYNC_MSG_DONE) {
        invalidate_l1_cache();
    }

    if (enables & (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::MATH0))) {
        subordinate_sync->trisc0 = RUN_SYNC_MSG_GO;
        subordinate_sync->trisc1 = RUN_SYNC_MSG_GO;
        subordinate_sync->trisc2 = RUN_SYNC_MSG_GO;
    }
}

inline void start_ncrisc_kernel_run_early(uint32_t enables) {
    // On Wormhole, start_ncrisc_kernel_run will reset NCRISC to start the
    // kernel running. We delay it until later to give the NCRISC time to load
    // CBs before we wait on it.
#if !defined(ARCH_WORMHOLE)
    if (enables & (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::DM1))) {
        subordinate_sync->dm1 = RUN_SYNC_MSG_GO;
    }
#endif
}

inline void start_ncrisc_kernel_run(uint32_t enables) {
#if defined(ARCH_WORMHOLE)
    if (enables & (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::DM1))) {
        // The NCRISC behaves badly if it jumps from L1 to IRAM, so instead halt it and then reset it to the IRAM
        // address it provides.
        while (subordinate_sync->dm1 != RUN_SYNC_MSG_WAITING_FOR_RESET);
        subordinate_sync->dm1 = RUN_SYNC_MSG_GO;
        volatile tt_reg_ptr uint32_t* cfg_regs = core.cfg_regs_base(0);
        cfg_regs[NCRISC_RESET_PC_PC_ADDR32] = mailboxes->ncrisc_halt.resume_addr;
        assert_just_ncrisc_reset();
        // Wait a bit to ensure NCRISC has time to actually reset (otherwise it
        // may just continue where it left off). This wait value was chosen
        // empirically.
        riscv_wait(5);
        deassert_all_reset();
    }
#endif
}

inline void wait_ncrisc_trisc() {
    WAYPOINT("NTW");
    while (subordinate_sync->all != RUN_SYNC_MSG_ALL_SUBORDINATES_DONE) {
#if defined(ARCH_WORMHOLE)
        // Avoid hammering L1 while other cores are trying to work. Seems not to
        // be needed on Blackhole, probably because invalidate_l1_cache takes
        // time.
        asm volatile("nop; nop; nop; nop; nop");
#endif
        invalidate_l1_cache();
    }
    WAYPOINT("NTD");
}

#ifdef ARCH_WORMHOLE
namespace {
namespace pack_boot = wormhole::pack_boot;
namespace boot_wire = tt::tensix_boot_state::wire;

[[noreturn]] void reject_wormhole_boot() {
    WAYPOINT("WPKR");
    while (true) invalidate_l1_cache();
}

static bool wormhole_generation_matches(volatile tt_tensix_boot_state_region& region, uint64_t generation) {
    return boot_wire::read_boot_generation(region, [] { invalidate_l1_cache(); }) == generation;
}

// Only BRISC writes the run bytes and PCBuf tokens until RELEASE. After
// observing the current peer's run byte, sample the *physical* FIFO and
// coprocessor together. An overridden PCBuf read alone cannot admit a peer.
static void wait_wormhole_peer_park(unsigned t) {
    WRITE_REG(RISCV_DEBUG_REG_DBG_BUS_CNTL_REG, pack_boot::threadSelector(t));
    WRITE_REG(RISCV_DEBUG_REG_DBG_RD_DATA, 0);
    WRITE_REG(RISCV_DEBUG_REG_DBG_RD_DATA, 0);
    uint32_t discarded = READ_REG(RISCV_DEBUG_REG_DBG_RD_DATA);
    asm volatile("addi x0, %0, 0" :: "r"(discarded) : "memory");
    riscv_wait(5);
    while (!pack_boot::threadParked(READ_REG(RISCV_DEBUG_REG_DBG_RD_DATA))) {}
    WRITE_REG(RISCV_DEBUG_REG_DBG_BUS_CNTL_REG, 0);
}

static void send_wormhole_token(unsigned t, uint32_t token, uint8_t started) {
    mailboxes->subordinate_sync.map[t + 1] = started;
    // L1 run byte must reach the same address before PCBuf is released.
    uint8_t observed = mailboxes->subordinate_sync.map[t + 1];
    asm volatile("addi x0, %0, 0" :: "r"(observed) : "memory");
    pc_buf[t][0] = token;
}

__attribute__((noinline, optimize("Os"))) static void receive_wormhole_drain(
    volatile tt_tensix_boot_state_region& region, uint64_t generation, uint8_t phase) {
    const uint8_t marker = phase == TT_TENSIX_BOOT_DRAIN_PHASE_BEFORE_INIT
                               ? RUN_SYNC_MSG_BOOT_DRAINED_BEFORE : RUN_SYNC_MSG_BOOT_DRAINED_AFTER;
#pragma GCC unroll 0
    for (unsigned t = 0; t != 3; ++t) {
        while (mailboxes->subordinate_sync.map[t + 1] != marker) invalidate_l1_cache();
        wait_wormhole_peer_park(t);
        if (!wormhole_generation_matches(region, generation)) reject_wormhole_boot();
        // BRISC is the single wire writer on Wormhole. Each peer supplies its
        // own run byte; only the separate hardware observation proves park.
        boot_wire::publish_peer_ack(region.trisc_drain_ack[t], generation, phase, true, true,
                                    boot_wire::hardware_barrier);
    }
    while (!pack_boot::tdmaIdle(READ_REG(RISCV_TDMA_REG_STATUS))) {}
}

__attribute__((noinline, optimize("Os"))) static void initialize_wormhole_worker(
    volatile tt_tensix_boot_state_region& region, uint64_t generation) {
    if (region.control.cmd_seq || region.control.cmd_code || region.control.ready_flag || region.trisc2_pack_ack.seq)
        reject_wormhole_boot();
#pragma GCC unroll 0
    for (const volatile auto& ack : region.trisc_drain_ack) {
        if (ack.seq) reject_wormhole_boot();
    }
    const auto command = [&](uint32_t cmd) {
        if (!wormhole_generation_matches(region, generation)) reject_wormhole_boot();
        boot_wire::publish_command(region.control, cmd, generation, boot_wire::hardware_barrier);
        uint32_t committed = region.control.cmd_seq;
        asm volatile("addi x0, %0, 0" :: "r"(committed) : "memory");
    };
    command(TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT);
    while (subordinate_sync->dm1 != RUN_SYNC_MSG_DONE) invalidate_l1_cache();
    receive_wormhole_drain(region, generation, TT_TENSIX_BOOT_DRAIN_PHASE_BEFORE_INIT);
    initialize_worker_coprocessor();
    command(TT_TENSIX_BOOT_CMD_DRAIN_AFTER_INIT);
#pragma GCC unroll 0
    for (unsigned t = 0; t != 3; ++t) {
        send_wormhole_token(t, pack_boot::peerInitToken, RUN_SYNC_MSG_INIT);
    }
    receive_wormhole_drain(region, generation, TT_TENSIX_BOOT_DRAIN_PHASE_AFTER_INIT);

    // This boot owns the physical worker and all four subordinates. Establish
    // both Source ownership/selector alignment and four clean Pack outputs,
    // preserving every unrelated reset bit. No SFPU reset occurs.
    constexpr uint32_t owned = pack_boot::packerResetMask | (1u << 15) | (1u << 16);
    if (READ_REG(RISCV_DEBUG_REG_SOFT_RESET_0) != 0 || !wormhole_generation_matches(region, generation))
        reject_wormhole_boot();
    WRITE_REG(RISCV_DEBUG_REG_SOFT_RESET_0, owned);
    if (READ_REG(RISCV_DEBUG_REG_SOFT_RESET_0) != owned) reject_wormhole_boot();
    riscv_wait(5);
    if (READ_REG(RISCV_DEBUG_REG_SOFT_RESET_0) != owned) reject_wormhole_boot();
    WRITE_REG(RISCV_DEBUG_REG_SOFT_RESET_0, 0);
    if (READ_REG(RISCV_DEBUG_REG_SOFT_RESET_0) != 0) reject_wormhole_boot();

    command(TT_TENSIX_BOOT_CMD_PACK_GENESIS);
    send_wormhole_token(2, pack_boot::packToken, RUN_SYNC_MSG_INIT);
    while (subordinate_sync->trisc2 != RUN_SYNC_MSG_BOOT_PACK_COMPLETE) invalidate_l1_cache();
    wait_wormhole_peer_park(2);
    if (!wormhole_generation_matches(region, generation)) reject_wormhole_boot();
    boot_wire::publish_pack_ack(region.trisc2_pack_ack, generation, true, true, boot_wire::hardware_barrier);

    command(TT_TENSIX_BOOT_CMD_RELEASE);
#pragma GCC unroll 0
    for (unsigned t = 0; t != 3; ++t) {
        send_wormhole_token(t, pack_boot::releaseToken, RUN_SYNC_MSG_INIT);
    }
    wait_ncrisc_trisc();
    if (!pack_boot::released(region, generation, [] { invalidate_l1_cache(); })) reject_wormhole_boot();
    region.control.ready_flag = 1;
}
}  // namespace
#endif

namespace worker_stream_state = tt::worker_stream_state;
// Typed failure survives builds without Watcher assertions. An invalid launch
// never reports completion or starts any subordinate; recovery requires reset.
volatile worker_stream_state::Decision worker_stream_state_failure __attribute__((used)) =
    worker_stream_state::Decision::Preserve;

[[noreturn]] inline void reject_worker_stream_state(worker_stream_state::Decision failure) {
    worker_stream_state_failure = failure;
    WAYPOINT("SABI");
    ASSERT(false);
    while (true) {
        invalidate_l1_cache();
    }
}

struct WorkerStreamResetHandoff {
    void request() { subordinate_sync->trisc0 = RUN_SYNC_MSG_INIT_SYNC_REGISTERS; }
    bool complete() const {
        invalidate_l1_cache();
        return subordinate_sync->trisc0 == RUN_SYNC_MSG_DONE;
    }
    void poll() { invalidate_l1_cache(); }
};

inline void complete_worker_stream_reset(worker_stream_state::Decision decision) {
    WorkerStreamResetHandoff handoff;
    if (!worker_stream_state::completeReset(decision, handoff))
        reject_worker_stream_state(decision);
}

inline worker_stream_state::Decision receive_worker_stream_state(
    const kernel_config_msg_t& config, worker_stream_state::Boundary boundary) {
    const bool sdk_descriptors = config.local_cb_mask != 0 ||
                                config.min_remote_cb_start_index < NUM_CIRCULAR_BUFFERS ||
                                config.cross_node_dfb_offset != REMOTE_DFB_OFFSET_NONE ||
                                config.prefetcher_pipe_offset != REMOTE_DFB_OFFSET_NONE;
#if !defined(ARCH_BLACKHOLE) && !defined(ARCH_WORMHOLE)
    // Only the architectures with admitted firmware image records may
    // preserve Program-owned counters across a launch.
    if (config.worker_stream_state_owner == static_cast<uint8_t>(worker_stream_state::Owner::Program))
        return worker_stream_state::Decision::RejectOwner;
#endif
    return worker_stream_state::receive(
        config.worker_stream_state_abi_version, config.worker_stream_state_owner, boundary, sdk_descriptors);
}


#if defined(ARCH_BLACKHOLE)
namespace {
volatile tt::tensix_boot_state::Result tensix_boot_state_result __attribute__((used)) =
    tt::tensix_boot_state::Result::Rejected;

[[noreturn]] void reject_tensix_boot_state() {
    tensix_boot_state_result = tt::tensix_boot_state::Result::Rejected;
    WAYPOINT("TBST");
    while (true) invalidate_l1_cache();
}

__attribute__((noinline, optimize("Os"))) static void initialize_blackhole_tensix_coprocessor() {
    volatile tt_reg_ptr uint32_t* cfg_regs = core.cfg_regs_base(0);
    blackhole::initialize_dst(
        instrn_buf[0], cfg_regs, reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_DBG_FEATURE_DISABLE));
    core.ex_encc(instrn_buf[0]);
    core.ex_load_const(instrn_buf[0]);
    core.ex_rmw_cfg(0, ECC_SCRUBBER_Enable_RMW, 1);
    core.ex_rmw_cfg(0, ECC_SCRUBBER_Scrub_On_Error_RMW, 1);
    core.ex_rmw_cfg(0, ECC_SCRUBBER_Delay_RMW, 0x100);
    core.initialize_tensix_semaphores(instrn_buf[0]);
    // Configure neutral zero-input Packer state before TRISC2's PackGenesis Flush.
    cfg_regs[ADDR_MOD_PACK_SEC0_YsrcIncr_ADDR32] = 0;
    cfg_regs[PCK_EDGE_OFFSET_SEC0_mask_ADDR32] = 0;
    cfg_regs[PACK_COUNTERS_SEC0_pack_per_xy_plane_ADDR32] = 0;
    cfg_regs[THCON_SEC0_REG1_L1_Dest_addr_ADDR32] = MEM_ZEROS_BASE >> 4;
}

struct TensixBootIO {
    uint64_t cached_generation_ = 0;
    tt::tensix_boot_state::DrainAndParkAck brisc_peer0_ack_{};

    static volatile tt_l1_ptr tt_tensix_boot_state_region* region() {
        return reinterpret_cast<volatile tt_l1_ptr tt_tensix_boot_state_region*>(MEM_TENSIX_BOOT_STATE_SCRATCH);
    }
    static void barrier() { asm volatile("fence iorw, iorw" ::: "memory"); }
    static void invalidate() { invalidate_l1_cache(); }

    __attribute__((noinline)) uint64_t bootGeneration() {
        cached_generation_ = tt::tensix_boot_state::wire::read_boot_generation(*region(), invalidate);
        return cached_generation_;
    }
    uint32_t readPcBufOverride() { return READ_REG(RISCV_DEBUG_REG_TRISC_PC_BUF_OVERRIDE); }
    void writePcBufOverride(uint32_t value) { WRITE_REG(RISCV_DEBUG_REG_TRISC_PC_BUF_OVERRIDE, value); }
    void requestDrainAndPark(uint64_t generation, tt::tensix_boot_state::DrainPhase phase) {
        brisc_peer0_ack_ = {generation, phase, true, true};
        const uint32_t cmd = phase == tt::tensix_boot_state::DrainPhase::BeforeInitialization
                                 ? TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT
                                 : TT_TENSIX_BOOT_CMD_DRAIN_AFTER_INIT;
        tt::tensix_boot_state::wire::publish_command(region()->control, cmd, generation, barrier);
        if (phase == tt::tensix_boot_state::DrainPhase::AfterInitialization) {
#pragma GCC unroll 0
            for (unsigned t = 0; t != 3; ++t) pc_buf[t][0] = TT_TENSIX_BOOT_PCBUF_DRAIN_AFTER_INIT;
        }
    }
    tt::tensix_boot_state::DrainAndParkAck readDrainAndParkAck(unsigned peer) {
        if (peer == 0) {
            invalidate();
            if (subordinate_sync->dm1 != RUN_SYNC_MSG_DONE) return {};
            return brisc_peer0_ack_;
        }
        const auto ack = tt::tensix_boot_state::wire::read_peer_ack(region()->trisc_drain_ack[peer - 1], invalidate);
        return {ack.generation, static_cast<tt::tensix_boot_state::DrainPhase>(ack.phase), ack.drained, ack.parked};
    }
    void waitPcBufIdle(unsigned thread) {
        barrier();
        uint32_t v = pc_buf[thread][0];
        asm volatile("addi x0, %0, 0" :: "r"(v) : "memory");
        barrier();
    }
    uint32_t readTdmaStatus() { return READ_REG(RISCV_TDMA_REG_STATUS); }
    void poll() { invalidate(); }
    void initializeFirmwareState(uint64_t) {
        initialize_blackhole_tensix_coprocessor();
        barrier();
#pragma GCC unroll 0
        for (unsigned t = 0; t != 3; ++t) pc_buf[t][0] = TT_TENSIX_BOOT_PCBUF_PEER_INIT;
#pragma GCC unroll 0
        for (unsigned t = 0; t != 3; ++t) waitPcBufIdle(t);
    }
    uint32_t readSoftReset() { return READ_REG(RISCV_DEBUG_REG_SOFT_RESET_0); }
    void writeSoftReset(uint32_t value) { WRITE_REG(RISCV_DEBUG_REG_SOFT_RESET_0, value); }
    uint32_t readWallclock() { return READ_REG(RISCV_DEBUG_REG_WALL_CLOCK_L); }
    void requestPackGenesis(uint64_t generation) {
        tt::tensix_boot_state::wire::publish_command(
            region()->control, TT_TENSIX_BOOT_CMD_PACK_GENESIS, generation, barrier);
        pc_buf[2][0] = TT_TENSIX_BOOT_PCBUF_PACK_GENESIS;
    }
    tt::tensix_boot_state::PackGenesisAck readPackGenesisAck() {
        const auto ack = tt::tensix_boot_state::wire::read_pack_ack(region()->trisc2_pack_ack, invalidate);
        return {ack.generation, ack.completed, ack.parked};
    }
    void releasePeers() {
        tt::tensix_boot_state::wire::publish_command(
            region()->control, TT_TENSIX_BOOT_CMD_RELEASE, cached_generation_, barrier);
#pragma GCC unroll 0
        for (unsigned t = 0; t != 3; ++t) pc_buf[t][0] = TT_TENSIX_BOOT_PCBUF_RELEASE;
    }
    void publishReady(uint64_t) {
        region()->control.ready_flag = 1;
        barrier();
        tensix_boot_state_result = tt::tensix_boot_state::Result::Ready;
    }
};
}  // namespace
#endif

inline void barrier_remote_cb_interface_setup(uint8_t noc_index, uint32_t noc_mode, uint32_t end_cb_index) {
#if defined(ARCH_BLACKHOLE)
    // cq_dispatch does not update noc transaction counts so skip this barrier on the dispatch core
    if (end_cb_index != NUM_CIRCULAR_BUFFERS) {
        WAYPOINT("NABW");
        if (noc_mode == DM_DYNAMIC_NOC) {
            do {
                invalidate_l1_cache();
            } while (!ncrisc_dynamic_noc_nonposted_atomics_flushed(noc_index));
        } else {
            while (!ncrisc_noc_nonposted_atomics_flushed(noc_index));
        }
        invalidate_l1_cache();
        WAYPOINT("NABD");
    }
#endif
}

int main() {
    configure_csr();
    WAYPOINT("I");

    do_crt1((uint32_t*)MEM_BRISC_INIT_LOCAL_L1_BASE_SCRATCH);

    noc_bank_table_init(MEM_BANK_TO_NOC_SCRATCH);
    noc_worker_logical_to_virtual_map_init(MEM_LOGICAL_TO_VIRTUAL_SCRATCH);

    mailboxes->launch_msg_rd_ptr = 0;  // Initialize the rdptr to 0
    noc_index = 0;
    my_logical_x_ = mailboxes->core_info.absolute_logical_x;
    my_logical_y_ = mailboxes->core_info.absolute_logical_y;

    risc_init();
    device_setup();
    DEVICE_PRINT_INITIALIZE_LOCK();

    // Set ncrisc's resume address to 0 so we know when ncrisc has overwritten it
    mailboxes->ncrisc_halt.resume_addr = 0;
#ifdef ARCH_WORMHOLE
    auto& region = *reinterpret_cast<volatile tt_l1_ptr tt_tensix_boot_state_region*>(MEM_TENSIX_BOOT_STATE_BASE);
    const uint64_t boot_generation = boot_wire::read_boot_generation(region, [] { invalidate_l1_cache(); });
    if (!boot_generation) initialize_worker_coprocessor();
#elif !defined(ARCH_BLACKHOLE)
    initialize_worker_coprocessor();
#endif
    deassert_ncrisc_trisc();

#if defined(ARCH_BLACKHOLE)
    {
        TensixBootIO tensix_boot_io;
        if (tt::tensix_boot_state::initialize(tensix_boot_io) != tt::tensix_boot_state::Result::Ready) {
            reject_tensix_boot_state();
        }
    }
#endif

#if defined(ARCH_WORMHOLE)
    if (boot_generation) initialize_wormhole_worker(region, boot_generation);
#endif

    // Wait for all cores to be finished initializing before reporting initialization done.
    wait_ncrisc_trisc();


    // Initialize the NoCs to a safe state
    // This ensures if we send any noc txns without running a kernel setup are valid
    // ex. Immediately after starting, we send a RUN_MSG_RESET_READ_PTR signal
#ifdef TT_FIRMWARE_NIU_RECEIVER
    NiuHandoffIO::initializeCommands();
    // Boot has not released any source issuer. Initialize both actual NIUs,
    // then let initializeBoot prove descriptor and control closure.
    NiuHandoffIO boot_io;
    boot_io.rebaseControl();
#else
    noc_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
    noc_local_state_init(noc_index);
#endif
    noc_clear_all_packet_tags();
    // Boot owns the quiescent platform state independently of any launch.
    // Host-visible readiness must follow the actual TRISC0 MMIO acknowledgment.
    complete_worker_stream_reset(worker_stream_state::Decision::ClearSdkCounters);
#if defined(ARCH_BLACKHOLE)
    constexpr bool versioned_boot = true;
    auto* handoff_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NIU_HANDOFF_BASE);
#pragma GCC unroll 0
    for (unsigned word = 0; word != MEM_NIU_HANDOFF_SIZE / sizeof(uint32_t); ++word) handoff_words[word] = 0;
    asm volatile("fence iorw, iorw" ::: "memory");
    if (!niu_handoff_receiver.initializeBoot(boot_io)) reject_niu_handoff();
#elif defined(TT_FIRMWARE_NIU_RECEIVER)
    const bool versioned_boot = boot_generation != 0;
    auto& region_niu = *reinterpret_cast<volatile tt_l1_ptr tt_niu_handoff_region*>(MEM_NIU_HANDOFF_BASE);
    if (versioned_boot) {
        wormhole::go_receipt::initialize(region_niu, NiuHandoffIO::observeStore);
        if (!niu_handoff_receiver.initializeBoot(boot_io)) reject_niu_handoff();
    } else {
        auto& commit = region_niu.receipt.header.publish_sequence;
        commit = 0;
        NiuHandoffIO::observeStore(commit);
    }
#endif
    mailboxes->go_messages[0].signal = RUN_MSG_DONE;

    DeviceProfilerInit();
    while (1) {
        WAYPOINT("GW");
        uint8_t go_message_signal = RUN_MSG_DONE;
        // kernel_configs.preload is last in the launch message. so other data is
        // valid by the time it's set. All multicast data from the dispatcher is
        // written in order, so it will arrive in order. We also have a barrier
        // before mcasting the launch message (as a hang workaround), which
        // ensures that the unicast data will also have been received.
        while (
            ((go_message_signal = mailboxes->go_messages[mailboxes->go_message_index].signal) != RUN_MSG_GO) &&
            !(mailboxes->launch[mailboxes->launch_msg_rd_ptr].kernel_config.preload & DISPATCH_ENABLE_FLAG_PRELOAD)) {
            invalidate_l1_cache();
            // While the go signal for kernel execution is not sent, check if the worker was signalled
            // to reset its launch message read pointer.
            if ((go_message_signal == RUN_MSG_RESET_READ_PTR) ||
                (go_message_signal == RUN_MSG_RESET_READ_PTR_FROM_HOST) ||
                (go_message_signal == RUN_MSG_REPLAY_TRACE)) {
                auto unmanaged_control = [&] {
                    // Set the rd_ptr on workers to specified value
                    mailboxes->launch_msg_rd_ptr = 0;
                    if (go_message_signal == RUN_MSG_RESET_READ_PTR || go_message_signal == RUN_MSG_REPLAY_TRACE) {
                        if (go_message_signal == RUN_MSG_REPLAY_TRACE) {
                            DeviceIncrementTraceCount();
                            DeviceTraceOnlyProfilerInit();
                        }
                        uint32_t go_message_index = mailboxes->go_message_index;
                        // Querying the noc_index is safe here, since the RUN_MSG_RESET_READ_PTR go signal is currently
                        // guaranteed to only be seen after a RUN_MSG_GO signal, which will set the noc_index to a valid
                        // value. For future proofing, the noc_index value is initialized to 0, to ensure an invalid NOC txn
                        // is not issued.
                        uint64_t dispatch_addr = calculate_dispatch_addr(&mailboxes->go_messages[go_message_index]);
                        mailboxes->go_messages[go_message_index].signal = RUN_MSG_DONE;
                        // Notify dispatcher that this has been done
                        DEBUG_SANITIZE_NOC_ADDR(noc_index, dispatch_addr, 4);
                        notify_dispatcher(dispatch_addr, noc_index);
                    }
                };
#ifdef TT_FIRMWARE_NIU_RECEIVER
                if (versioned_boot) {
                    // Revoke the old receipt before replay can send. This
                    // control command does not consume an execution GO.
                    if (niu_handoff_receiver.runUnmanagedControl(boot_io, unmanaged_control) ==
                        tt::niu_handoff::Admission::Rejected)
                        reject_niu_handoff();
                    continue;
                }
#endif
                unmanaged_control();
            }
        }

#ifdef TT_FIRMWARE_NIU_RECEIVER
        // A preloaded request cannot release an issuer before its actual GO.
        if (versioned_boot) wait_for_go_message();
#endif
        WAYPOINT("GD");

        // Retain the original launch slot before its release.
        const uint32_t launch_msg_rd_ptr = mailboxes->launch_msg_rd_ptr;
        launch_msg_t* launch_msg_address = &(mailboxes->launch[launch_msg_rd_ptr]);
        const auto dispatch_mode = launch_msg_address->kernel_config.mode;
        const LaunchNotification notify{launch_msg_address, launch_msg_rd_ptr, dispatch_mode};
#ifdef TT_FIRMWARE_NIU_RECEIVER
        NiuHandoffIO handoff_io{&notify};
#endif
        auto run_body = [&] {
            // Only include this iteration in the device profile if the launch message is valid. This is because all
            // workers get a go signal regardless of whether they're running a kernel or not. We don't want to profile
            // "invalid" iterations.
            DeviceZoneScopedMainN("BRISC-FW");
            DeviceValidateProfiler(launch_msg_address->kernel_config.enables);
            DeviceZoneSetCounter(launch_msg_address->kernel_config.host_assigned_id);

            uint32_t reload_stage = 0;
            uint32_t reload_round = 0;
            do {
                uint32_t enables = launch_msg_address->kernel_config.enables;
#ifdef TT_FIRMWARE_NIU_RECEIVER
                if (niu_handoff_receiver.active()) {
                    if (enables & ~TT_NIU_HANDOFF_PROCESSOR_MASK) reject_niu_handoff();
#ifdef ARCH_BLACKHOLE
                    if (enables && launch_msg_address->kernel_config.brisc_noc_mode != DM_DYNAMIC_NOC)
                        reject_niu_handoff();
#else
                    // Remote CB setup can issue traffic independently of the
                    // five verified issuer-local algorithm images.
                    if (enables && launch_msg_address->kernel_config.min_remote_cb_start_index < NUM_CIRCULAR_BUFFERS)
                        reject_niu_handoff();
#endif
                }
                // Prove the previous boot/stage/control tail before any
                // noc_local_state_init or dynamic bank reinitialization.
                niu_handoff_receiver.prepareStage(handoff_io);
#endif
                // Empty dispatch wakeups own no worker stream state. For a
                // populated launch, receive and snapshot the owner before any
                // CB setup, NCRISC LOAD or issuer GO can have side effects.
                const auto stream_state = enables != 0
                                              ? receive_worker_stream_state(
                                                    launch_msg_address->kernel_config,
                                                    worker_stream_state::Boundary::LaunchEntry)
                                              : worker_stream_state::Decision::Preserve;
                complete_worker_stream_reset(stream_state);
                // Trigger the NCRISC to start loading CBs and IRAM as soon as possible.
                if (enables &
                    (1u << static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::DM1))) {
                    subordinate_sync->dm1 = RUN_SYNC_MSG_LOAD;
                }
                // Copies from L1 to IRAM on chips where NCRISC has IRAM
                uint32_t kernel_config_base =
                    firmware_config_init(mailboxes, ProgrammableCoreType::TENSIX, internal_::get_hw_thread_idx());
                // Invalidate the i$ now the kernels have loaded and before running
                volatile tt_reg_ptr uint32_t* cfg_regs = core.cfg_regs_base(0);
                cfg_regs[RISCV_IC_INVALIDATE_InvalidateAll_ADDR32] =
                    RISCV_IC_BRISC_MASK | RISCV_IC_TRISC_ALL_MASK | RISCV_IC_NCRISC_MASK;

#ifdef DEBUG_CHECKPOINT_ENABLED
                debug_checkpoint_init(enables);
#endif

                noc_index = launch_msg_address->kernel_config.brisc_noc_id;
                noc_mode = launch_msg_address->kernel_config.brisc_noc_mode;
                my_relative_x_ = my_logical_x_ - launch_msg_address->kernel_config.sub_device_origin_x;
                my_relative_y_ = my_logical_y_ - launch_msg_address->kernel_config.sub_device_origin_y;

                // re-initialize the NoCs
                uint8_t cmd_buf;
                if (noc_mode == DM_DEDICATED_NOC) {
                    if (prev_noc_mode != noc_mode) {
#ifdef TT_FIRMWARE_NIU_RECEIVER
                        NiuHandoffIO::initializeCommands();
#else
                        noc_init(MEM_NOC_ATOMIC_RET_VAL_ADDR);
#endif
                    }
#ifdef ARCH_BLACKHOLE
                    // Need to add this to allow adding barrier after setup_remote_cb_interfaces
                    initialize_control_counters(noc_index);
#endif
                    cmd_buf = BRISC_AT_CMD_BUF;
                } else {
                    if (prev_noc_mode != noc_mode) {
                        dynamic_noc_init();
                    }
                    dynamic_noc_local_state_init();
                    cmd_buf = DYNAMIC_NOC_BRISC_AT_CMD_BUF;
                }
                prev_noc_mode = noc_mode;

#ifdef TT_FIRMWARE_NIU_RECEIVER
#ifdef ARCH_WORMHOLE
                constexpr auto source = tt::niu_handoff::Source::None;
#else
                const auto source = enables ? tt::niu_handoff::Source::BlackholeDynamic : tt::niu_handoff::Source::None;
#endif
                niu_handoff_receiver.beginStage(handoff_io, source, enables);
#endif

                uint32_t tt_l1_ptr* cb_l1_base =
                    (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg_address->kernel_config.local_cb_offset);
                // Every actual kernel release follows the source baseline.
                run_triscs(enables);
                start_ncrisc_kernel_run_early(enables);

                // Run the BRISC kernel
                WAYPOINT("R");
                int index = static_cast<std::underlying_type<TensixProcessorTypes>::type>(TensixProcessorTypes::DM0);
                if (enables & (1u << index)) {
                    // Split 64-bit CB mask into 32-bit halves for efficient RISC-V processing
                    // Wormhole: lower half only (TRISC memory constraint), Blackhole: both halves

#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_CB_SANITIZE)
                    // Zero all CB interfaces so stale entries from previous programs
                    // don't cause false positives in the CB sanitize check.
                    for (uint32_t i = 0; i < NUM_CIRCULAR_BUFFERS; i++) {
                        get_local_cb_interface(i).fifo_size = 0;
                    }
#endif
                    uint64_t local_cb_mask = launch_msg_address->kernel_config.local_cb_mask;
                    uint32_t local_cb_mask_low = static_cast<uint32_t>(local_cb_mask & 0xFFFFFFFFULL);
                    if (local_cb_mask != 0) {
                        DeviceZoneScopedN("CBP_FW_LOCAL_CB_INIT");
                        if (local_cb_mask_low != 0) {
                            setup_local_cb_read_write_interfaces<true, true, false, false>(cb_l1_base, 0, local_cb_mask_low);
                        }
#ifdef ARCH_BLACKHOLE
                        uint32_t local_cb_mask_upper = static_cast<uint32_t>(local_cb_mask >> 32);
                        if (local_cb_mask_upper != 0) {
                            setup_local_cb_read_write_interfaces<true, true, false, false>(
                                cb_l1_base, 32, local_cb_mask_upper);
                        }
#endif
                    }
                    cb_l1_base =
                        (uint32_t tt_l1_ptr*)(kernel_config_base + launch_msg_address->kernel_config.remote_cb_offset);
                    uint32_t end_cb_index = launch_msg_address->kernel_config.min_remote_cb_start_index;
                    if (end_cb_index < NUM_CIRCULAR_BUFFERS) {
                        DeviceZoneScopedN("CBP_FW_REMOTE_CB_INIT");
                        experimental::setup_remote_cb_interfaces<true>(
                            cb_l1_base, end_cb_index, noc_index, noc_mode, true, cmd_buf);
                        barrier_remote_cb_interface_setup(noc_index, noc_mode, end_cb_index);
                    }
                    start_ncrisc_kernel_run(enables);
                    uint32_t kernel_lma =
                        (kernel_config_base + launch_msg_address->kernel_config.kernel_text_offset[index]);
                    auto stack_free = reinterpret_cast<uint32_t (*)()>(kernel_lma)();
                    record_stack_usage(stack_free);
                } else {
#if defined(PROFILE_KERNEL)
                    // This was not initialized in the kernel
                    // Currently FW does not issue a barrier except when using profiler
                    if (noc_mode == DM_DEDICATED_NOC) {
                        initialize_control_counters(noc_index);
                    }
#endif
                    // Brisc is responsible for issuing any noc cmds needed when initializing remote cbs
                    // So have brisc setup remote cb interfaces even when brisc is not in use
                    if (launch_msg_address->kernel_config.enables) {
                        cb_l1_base = (uint32_t tt_l1_ptr*)(kernel_config_base +
                                                           launch_msg_address->kernel_config.remote_cb_offset);
                        uint32_t end_cb_index = launch_msg_address->kernel_config.min_remote_cb_start_index;
                        if (end_cb_index < NUM_CIRCULAR_BUFFERS) {
                            DeviceZoneScopedN("CBP_FW_REMOTE_CB_INIT");
                            experimental::setup_remote_cb_interfaces<true>(
                                cb_l1_base, end_cb_index, noc_index, noc_mode, true, cmd_buf);
                            barrier_remote_cb_interface_setup(noc_index, noc_mode, end_cb_index);
                        }
                    }
                    start_ncrisc_kernel_run(enables);
                    wait_for_go_message();
                }
                WAYPOINT("D");

                wait_ncrisc_trisc();
                StopPerfCounters();

                auto close_stage_control = [&] {
                    if constexpr (ASSERT_ENABLED) {
                        if (noc_mode == DM_DYNAMIC_NOC) {
                            WAYPOINT("NKFW");
                            // Assert that no noc transactions are outstanding, to ensure that all reads and writes have
                            // landed and the NOC interface is in a known idle state for the next kernel.
                            invalidate_l1_cache();
                            for (int noc = 0; noc < NUM_NOCS; noc++) {
                                ASSERT(ncrisc_dynamic_noc_reads_flushed(noc));
                                ASSERT(ncrisc_dynamic_noc_nonposted_writes_sent(noc));
                                ASSERT(ncrisc_dynamic_noc_nonposted_writes_flushed(noc));
                                ASSERT(ncrisc_dynamic_noc_nonposted_atomics_flushed(noc));
                                ASSERT(ncrisc_dynamic_noc_posted_writes_sent(noc));
                                ASSERT(ncrisc_noc_packet_tags_cleared(noc), DebugAssertNCriscNOCPacketTagClearedTripped);
#ifdef ARCH_BLACKHOLE
                                // Every RISC is done; dynamic command buffers alias, so check all four.
                                for (uint32_t cmd_buf = 0; cmd_buf < NUM_NOC_CMD_BUFS; cmd_buf++) {
                                    ASSERT(noc_cmd_buf_mid_clear(noc, cmd_buf), DebugAssertNocMidNotClearedTripped);
                                }
#endif
                            }
                            WAYPOINT("NKFD");
                        }
                    }

                    // These profiler quick-push sends use BRISC dedicated counts.
                    // Run only after the actual dynamic source has closed.
                    ReadPerfCounters(enables);
                    // Stream cleanup completes before reload or slot release.
                    complete_worker_stream_reset(stream_state);
#if defined(PROFILE_KERNEL)
                    if (noc_mode == DM_DYNAMIC_NOC
#if defined(ARCH_BLACKHOLE)
                        && !niu_handoff_receiver.active()
#endif
                    ) {
                        initialize_control_counters(noc_index);
                    }
#endif
                };
#ifdef TT_FIRMWARE_NIU_RECEIVER
                niu_handoff_receiver.closeStage(handoff_io, close_stage_control);
#else
                close_stage_control();
#endif

            } while (reload_next_stage(launch_msg_address, reload_stage, reload_round));

        };
#ifdef TT_FIRMWARE_NIU_RECEIVER
        if (versioned_boot) {
            if (niu_handoff_receiver.runGo(handoff_io, run_body) == tt::niu_handoff::Admission::Rejected)
                reject_niu_handoff();
            continue;
        }
#endif
        run_body();
        notify();
    }

    return 0;
}
