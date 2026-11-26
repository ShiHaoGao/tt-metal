// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Boot ordering tests exercise the product coordinator, never a test copy of
// its algorithm. Scripted IO substitutes register responses and blocked peers;
// it does not establish that the live BRISC/TRISC adapters emitted a drain.
#include "gtest/gtest.h"
#include "internal/tensix_boot_state.h"
#include "internal/tt-1xx/wormhole/pack_boot.h"
#include "internal/tt-1xx/wormhole/go_receipt.h"
#include "hostdev/tensix_boot_state_contract.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

namespace tt::tensix_boot_state {
namespace {

TEST(WormholeGoReceipt, InvalidatesStaleRequestUntilTheActualReceiverCommitsBoot) {
    tt_niu_handoff_region region;
    std::memset(&region, 0xff, sizeof(region));
    const auto observe = [](const volatile uint32_t& word) -> uint32_t { return word; };
    wormhole::go_receipt::initialize(region, observe);
    tt_niu_handoff_request empty{};
    EXPECT_EQ(std::memcmp(&region.request, &empty, sizeof(empty)), 0);
    EXPECT_EQ(region.receipt.header.publish_sequence, 1u);
}

TEST(WormholeGoReceipt, OrdersOddPublicationAndEntireBodyBeforeEvenCommit) {
    tt_niu_handoff_receipt wire{};
    tt_niu_handoff_receipt receipt{};
    receipt.header.publish_sequence = 10;
    receipt.header.status = TT_NIU_HANDOFF_TRAFFIC_CLOSED;
    receipt.header.invocation_id_hi = 0x12345678;
    receipt.selector_observed[1][15].outgoing = 17;
    std::vector<uint32_t> sequences;
    const auto observe = [&](const volatile uint32_t& word) {
        uint32_t data = word;
        sequences.push_back(wire.header.publish_sequence);
        if (sequences.size() == 2) {
            EXPECT_EQ(data, 17u);
            EXPECT_EQ(&word, &wire.selector_observed[1][15].outgoing);
        } else {
            EXPECT_EQ(&word, &wire.header.publish_sequence);
        }
    };
    wormhole::go_receipt::publish(wire, receipt, observe);
    EXPECT_EQ(sequences, (std::vector<uint32_t>{9, 9, 10}));
    EXPECT_EQ(std::memcmp(&wire, &receipt, sizeof(wire)), 0);
}

TEST(WormholePackBootTest, RequiresIdleFromAllThreeActualTensixThreads) {
    using namespace wormhole::pack_boot;
    EXPECT_EQ(threadSelector(0), 0x20070013u);
    EXPECT_EQ(threadSelector(1), 0x20070015u);
    EXPECT_EQ(threadSelector(2), 0x20070017u);
    EXPECT_TRUE(threadIdle(0));
    EXPECT_TRUE(threadIdle(1u << 27));  // Reserved observation bit.
    EXPECT_FALSE(threadIdle(1u << 25));  // MOP is pending.
    EXPECT_FALSE(threadIdle(1u << 26));  // Coprocessor has in-flight work.
}

TEST(WormholePackBootTest, RequiresEmptyFifoAndActualPcBufParkInTheSameHardwareSample) {
    using namespace wormhole::pack_boot;
    constexpr uint32_t parked = (1u << 23) | (1u << 31);
    EXPECT_TRUE(threadParked(parked));
    for (uint32_t invalid : {1u << 31, 1u << 23, parked | (1u << 26), parked | (1u << 25),
                             parked | (1u << 24)}) {
        EXPECT_FALSE(threadParked(invalid));
    }
    EXPECT_GT(peerInitToken, 255u);
    EXPECT_GT(packToken, 255u);
    EXPECT_GT(releaseToken, 255u);
    EXPECT_NE(peerInitToken, packToken);
    EXPECT_NE(peerInitToken, releaseToken);
    EXPECT_NE(packToken, releaseToken);
}

TEST(WormholePackBootTest, RequiresBothCommandAndParameterQueuesAndIdleMover) {
    using namespace wormhole::pack_boot;
    EXPECT_TRUE(tdmaIdle(0x28));
    EXPECT_TRUE(tdmaIdle(0x2a));  // Bit 1 is reserved on Wormhole.
    EXPECT_FALSE(tdmaIdle(0x29));
    EXPECT_FALSE(tdmaIdle(0x08));
    EXPECT_FALSE(tdmaIdle(0x20));
    EXPECT_EQ(packerResetMask, 0x3cu);  // Four packers, no other units.
}

// Frozen adapter contract:
//   Result initialize(IO&);
//   void drainAndParkPeer(PeerIO&, uint64_t, DrainPhase);
//   DrainAndParkAck { uint64_t generation; DrainPhase phase; bool drained; bool parked; };
//   PackGenesisAck { uint64_t generation; bool completed; bool parked; };
//
// Controller peer 0 is BRISC's own frozen/completed injection boundary (which
// also keeps NCRISC parked). Peers 1, 2, 3 are TRISC0, TRISC1, TRISC2. Only
// those three TRISCs have PCBuf/Tensix-thread indices, numbered 0, 1, 2.
// Their ACK commits to parking; the subsequent actual PCBuf idle read is the
// independent hardware proof of park and full thread idle.
enum class EventKind {
    Generation,
    OverrideRead,
    OverrideWrite,
    DrainRequest,
    DrainAckRead,
    FirmwareInitialization,
    PcBufIdle,
    TdmaRead,
    ResetRead,
    ResetWrite,
    ClockRead,
    PackRequest,
    PackAckRead,
    Release,
    Ready,
    Poll,
    StallWait,
    Nop,
    TensixSync,
    PeerAck,
    PcBufCommand,
};

struct Event final {
    EventKind kind;
    uint64_t first = 0;
    uint64_t second = 0;
};

class Blocked final : public std::runtime_error {
public:
    Blocked() : std::runtime_error("scripted hardware remains blocked") {}
};

struct ScriptedIO final {
    // Literal Blackhole hardware inputs, intentionally independent of any
    // product masks. TDMA bits: mover0=1, mover1=2, FIFO empty=8, error=16.
    uint64_t generation = 19;
    uint32_t overrideWord = 0xc0a5a5a5u | 0x00100401u;
    uint32_t resetWord = 0xa5000000u;
    uint32_t tdmaStatus = 0x08;
    uint32_t clock = 100;
    uint32_t clockStep = 1;
    std::array<DrainAndParkAck, 4> peers{};
    std::array<bool, 3> pcBufIdle{true, true, true};
    PackGenesisAck pack{};
    bool automaticPeers = true;
    bool automaticPack = true;
    bool overrideReadbackFails = false;
    bool resetAssertReadbackFails = false;
    bool resetReleaseReadbackFails = false;
    bool packPcBufIdle = true;
    unsigned reads = 0;
    unsigned polls = 0;
    unsigned releases = 0;
    unsigned drainRequests = 0;
    unsigned publications = 0;
    uint64_t publishedGeneration = 0;
    uint64_t drainGeneration = 0;
    DrainPhase drainPhase = DrainPhase::None;
    uint64_t packGeneration = 0;
    bool packRequested = false;
    std::function<void(ScriptedIO&)> onPoll;
    std::function<void(ScriptedIO&)> onDrainRequest;
    std::function<void(ScriptedIO&)> onInitializeFirmwareState;
    std::vector<Event> events;

    void record(EventKind kind, uint64_t first = 0, uint64_t second = 0) {
        // This bound is a test escape from an intentionally stuck hardware
        // response. It is neither a product timeout nor a quiescence proof.
        if (++reads > 512) {
            throw Blocked();
        }
        events.push_back({kind, first, second});
    }
    uint64_t bootGeneration() {
        record(EventKind::Generation, generation);
        return generation;
    }
    uint32_t readPcBufOverride() {
        record(EventKind::OverrideRead, overrideWord);
        return overrideWord;
    }
    void writePcBufOverride(uint32_t value) {
        record(EventKind::OverrideWrite, value);
        if (!overrideReadbackFails) {
            overrideWord = value;
        }
    }
    void requestDrainAndPark(uint64_t value, DrainPhase phase) {
        drainGeneration = value;
        drainPhase = phase;
        ++drainRequests;
        record(EventKind::DrainRequest, value, static_cast<uint8_t>(phase));
        if (automaticPeers) {
            for (auto& peer : peers) {
                peer = {value, phase, true, true};
            }
        }
        if (onDrainRequest) {
            onDrainRequest(*this);
        }
    }
    void initializeFirmwareState(uint64_t value) {
        record(EventKind::FirmwareInitialization, value);
        if (onInitializeFirmwareState) {
            onInitializeFirmwareState(*this);
        }
    }
    DrainAndParkAck readDrainAndParkAck(unsigned peer) {
        if (peer >= peers.size()) {
            throw std::out_of_range("nonexistent boot peer");
        }
        record(EventKind::DrainAckRead, peer, peers[peer].generation);
        return peers[peer];
    }
    void waitPcBufIdle(unsigned thread) {
        if (thread >= pcBufIdle.size()) {
            throw std::out_of_range("nonexistent Tensix frontend");
        }
        record(EventKind::PcBufIdle, thread);
        if (!pcBufIdle[thread] || (packRequested && thread == 2 && !packPcBufIdle)) {
            throw Blocked();
        }
    }
    uint32_t readTdmaStatus() {
        record(EventKind::TdmaRead, tdmaStatus);
        return tdmaStatus;
    }
    uint32_t readSoftReset() {
        record(EventKind::ResetRead, resetWord);
        return resetWord;
    }
    void writeSoftReset(uint32_t value) {
        record(EventKind::ResetWrite, value);
        const bool asserting = (value & 0x00018004u) != 0;
        if ((asserting && resetAssertReadbackFails) || (!asserting && resetReleaseReadbackFails)) {
            return;
        }
        resetWord = value;
    }
    uint32_t readWallclock() {
        const uint32_t value = clock;
        clock += clockStep;
        record(EventKind::ClockRead, value);
        return value;
    }
    void requestPackGenesis(uint64_t value) {
        packGeneration = value;
        record(EventKind::PackRequest, value);
        packRequested = true;
        if (automaticPack) {
            pack = {value, true, true};
        }
    }
    PackGenesisAck readPackGenesisAck() {
        record(EventKind::PackAckRead, pack.generation);
        return pack;
    }
    void releasePeers() {
        record(EventKind::Release);
        ++releases;
    }
    void publishReady(uint64_t value) {
        record(EventKind::Ready, value);
        ++publications;
        publishedGeneration = value;
    }
    void poll() {
        record(EventKind::Poll);
        ++polls;
        if (onPoll) {
            onPoll(*this);
        }
        if (polls > 32) {
            throw Blocked();
        }
    }

    size_t count(EventKind kind) const {
        return std::count_if(events.begin(), events.end(), [kind](const auto& event) { return event.kind == kind; });
    }
    size_t first(EventKind kind) const {
        const auto found =
            std::find_if(events.begin(), events.end(), [kind](const auto& event) { return event.kind == kind; });
        return static_cast<size_t>(found - events.begin());
    }
    std::vector<uint64_t> values(EventKind kind) const {
        std::vector<uint64_t> result;
        for (const auto& event : events) {
            if (event.kind == kind) {
                result.push_back(event.first);
            }
        }
        return result;
    }
    void expectNotPublished() const {
        EXPECT_EQ(publications, 0u);
        EXPECT_EQ(count(EventKind::Ready), 0u);
    }
    void expectNoResetOrPack() const {
        EXPECT_EQ(count(EventKind::ResetWrite), 0u);
        EXPECT_EQ(count(EventKind::PackRequest), 0u);
        EXPECT_EQ(releases, 0u);
        expectNotPublished();
    }
};

TEST(TensixBootState, ColdBootRequiresActualDrainParkResetAndIndependentPackCompletion) {
    ScriptedIO io;
    const uint32_t originalOverride = io.overrideWord;
    const uint32_t originalReset = io.resetWord;
    ASSERT_EQ(initialize(io), Result::Ready);
    EXPECT_EQ(io.publications, 1u);
    EXPECT_EQ(io.publishedGeneration, 19u);
    EXPECT_EQ(io.releases, 1u);
    EXPECT_EQ(io.values(EventKind::OverrideWrite), (std::vector<uint64_t>{originalOverride & ~0x00100401u}));
    EXPECT_EQ(io.values(EventKind::ResetWrite), (std::vector<uint64_t>{originalReset | 0x00018004u, originalReset}));
    EXPECT_EQ(io.resetWord, originalReset);
    EXPECT_LT(io.first(EventKind::OverrideWrite), io.first(EventKind::DrainRequest));
    EXPECT_LT(io.first(EventKind::DrainRequest), io.first(EventKind::PcBufIdle));
    EXPECT_LT(io.first(EventKind::PcBufIdle), io.first(EventKind::ResetWrite));
    EXPECT_LT(io.first(EventKind::TdmaRead), io.first(EventKind::ResetWrite));
    EXPECT_LT(io.first(EventKind::ResetWrite), io.first(EventKind::ClockRead));
    EXPECT_LT(io.first(EventKind::ClockRead), io.first(EventKind::PackRequest));
    EXPECT_LT(io.first(EventKind::PackRequest), io.first(EventKind::Release));
    EXPECT_LT(io.first(EventKind::Release), io.first(EventKind::Ready));
    const auto pcBufReads = io.values(EventKind::PcBufIdle);
    EXPECT_NE(std::find(pcBufReads.begin(), pcBufReads.end(), 0u), pcBufReads.end());
    EXPECT_NE(std::find(pcBufReads.begin(), pcBufReads.end(), 1u), pcBufReads.end());
    EXPECT_GE(std::count(pcBufReads.begin(), pcBufReads.end(), 2u), 2);
}

// Both drains are real coordinator operations around the actual boot owner;
// a completed first round cannot stand in for the post-initialization round.
TEST(TensixBootState, BootMutationsRequireIndependentDrainRoundsBeforeAndAfterInitialization) {
    ScriptedIO io;
    io.generation = 0x500000013ull;
    ASSERT_EQ(initialize(io), Result::Ready);
    ASSERT_EQ(io.count(EventKind::DrainRequest), 2u);
    ASSERT_EQ(io.count(EventKind::FirmwareInitialization), 1u);
    const auto firstDrain = io.first(EventKind::DrainRequest);
    const auto initialized = io.first(EventKind::FirmwareInitialization);
    auto secondDrain = std::find_if(io.events.begin() + initialized + 1, io.events.end(), [](const Event& event) {
        return event.kind == EventKind::DrainRequest;
    });
    ASSERT_NE(secondDrain, io.events.end());
    EXPECT_LT(firstDrain, initialized);
    EXPECT_EQ(io.events[firstDrain].second, static_cast<uint8_t>(DrainPhase::BeforeInitialization));
    EXPECT_EQ(secondDrain->second, static_cast<uint8_t>(DrainPhase::AfterInitialization));
    EXPECT_LT(initialized, static_cast<size_t>(secondDrain - io.events.begin()));
    EXPECT_LT(static_cast<size_t>(secondDrain - io.events.begin()), io.first(EventKind::ResetWrite));
    EXPECT_EQ(io.values(EventKind::FirmwareInitialization), (std::vector<uint64_t>{0x500000013ull}));
    EXPECT_EQ(io.publishedGeneration, 0x500000013ull);
}

TEST(TensixBootState, EveryPeerMustDrainAgainAfterFirmwareInitializationBeforeReset) {
    for (unsigned pendingPeer = 0; pendingPeer != 4; ++pendingPeer) {
        SCOPED_TRACE(pendingPeer);
        ScriptedIO io;
        io.onDrainRequest = [pendingPeer](ScriptedIO& state) {
            if (state.drainRequests == 2) {
                state.peers[pendingPeer] = {};
            }
        };
        EXPECT_THROW(initialize(io), Blocked);
        EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 1u);
        EXPECT_EQ(io.count(EventKind::DrainRequest), 2u);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, PostInitializationParkIsRequiredAgainForEveryTensixThread) {
    for (unsigned pendingThread = 0; pendingThread != 3; ++pendingThread) {
        SCOPED_TRACE(pendingThread);
        ScriptedIO io;
        io.onInitializeFirmwareState = [pendingThread](ScriptedIO& state) { state.pcBufIdle[pendingThread] = false; };
        EXPECT_THROW(initialize(io), Blocked);
        EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 1u);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, PostInitializationTdmaActivityCannotReuseEarlierIdleObservation) {
    ScriptedIO io;
    io.onInitializeFirmwareState = [](ScriptedIO& state) { state.tdmaStatus = 0x09u; };
    EXPECT_THROW(initialize(io), Blocked);
    EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 1u);
    EXPECT_EQ(io.count(EventKind::DrainRequest), 2u);
    io.expectNoResetOrPack();
}

TEST(TensixBootState, FirmwareGenerationChangeDuringInitializationCannotStartSecondDrainOrReset) {
    ScriptedIO io;
    io.generation = 0x500000013ull;
    io.onInitializeFirmwareState = [](ScriptedIO& state) { state.generation = 0x600000013ull; };
    EXPECT_EQ(initialize(io), Result::Rejected);
    EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 1u);
    EXPECT_EQ(io.count(EventKind::DrainRequest), 1u);
    io.expectNoResetOrPack();
}

TEST(TensixBootState, PreviousPhaseAckCannotCompletePostInitializationDrainForAnyPeer) {
    for (unsigned stalePeer = 0; stalePeer != 4; ++stalePeer) {
        SCOPED_TRACE(stalePeer);
        ScriptedIO io;
        io.generation = 0x700000013ull;
        io.onDrainRequest = [stalePeer](ScriptedIO& state) {
            if (state.drainPhase == DrainPhase::AfterInitialization) {
                state.peers[stalePeer] = {state.generation, DrainPhase::BeforeInitialization, true, true};
            }
        };
        EXPECT_THROW(initialize(io), Blocked);
        EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 1u);
        EXPECT_EQ(io.count(EventKind::DrainRequest), 2u);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, ActualPostInitializationAckCanReplaceAVisiblePreviousPhaseAck) {
    ScriptedIO io;
    io.generation = 0x700000013ull;
    io.onDrainRequest = [](ScriptedIO& state) {
        if (state.drainPhase == DrainPhase::AfterInitialization) {
            for (auto& peer : state.peers) {
                peer = {state.generation, DrainPhase::BeforeInitialization, true, true};
            }
        }
    };
    unsigned waitingPolls = 0;
    bool afterInitializationAcknowledged = false;
    io.onPoll = [&](ScriptedIO& state) {
        // poll also advances the later reset hold. Only polls before the
        // actual second-round ACK must observe no reset, Pack or publication.
        if (afterInitializationAcknowledged) {
            return;
        }
        state.expectNoResetOrPack();
        EXPECT_EQ(state.drainPhase, DrainPhase::AfterInitialization);
        if (++waitingPolls == 3) {
            for (auto& peer : state.peers) {
                peer = {state.generation, DrainPhase::AfterInitialization, true, true};
            }
            afterInitializationAcknowledged = true;
        }
    };
    ASSERT_EQ(initialize(io), Result::Ready);
    EXPECT_EQ(waitingPolls, 3u);
    EXPECT_TRUE(afterInitializationAcknowledged);
    EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 1u);
    EXPECT_EQ(io.count(EventKind::DrainRequest), 2u);
    EXPECT_EQ(io.publishedGeneration, 0x700000013ull);
}

TEST(TensixBootState, FutureOrUnknownPeerPhaseCannotAuthorizeInitialization) {
    for (DrainPhase phase : {DrainPhase::AfterInitialization, DrainPhase::None, static_cast<DrainPhase>(0xff)}) {
        SCOPED_TRACE(static_cast<uint8_t>(phase));
        ScriptedIO io;
        io.onDrainRequest = [phase](ScriptedIO& state) { state.peers[2] = {state.generation, phase, true, true}; };
        EXPECT_EQ(initialize(io), Result::Rejected);
        EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 0u);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, UnknownPostInitializationPhaseCannotCrossReset) {
    ScriptedIO io;
    io.onDrainRequest = [](ScriptedIO& state) {
        if (state.drainPhase == DrainPhase::AfterInitialization) {
            state.peers[1] = {state.generation, static_cast<DrainPhase>(0xff), true, true};
        }
    };
    EXPECT_EQ(initialize(io), Result::Rejected);
    EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 1u);
    io.expectNoResetOrPack();
}

TEST(TensixBootState, PendingAckCannotCarryAnUncommittedPhaseOrProgress) {
    for (DrainAndParkAck ack :
         {DrainAndParkAck{0, DrainPhase::BeforeInitialization, false, false},
          DrainAndParkAck{0, DrainPhase::None, true, false},
          DrainAndParkAck{0, DrainPhase::None, false, true}}) {
        ScriptedIO io;
        io.onDrainRequest = [ack](ScriptedIO& state) { state.peers[0] = ack; };
        EXPECT_EQ(initialize(io), Result::Rejected);
        EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 0u);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, ForeignGenerationAfterInitializationCannotReuseTheCurrentPhase) {
    ScriptedIO io;
    io.generation = 0x700000013ull;
    io.onDrainRequest = [](ScriptedIO& state) {
        if (state.drainPhase == DrainPhase::AfterInitialization) {
            state.peers[3] = {0x600000013ull, DrainPhase::AfterInitialization, true, true};
        }
    };
    EXPECT_EQ(initialize(io), Result::Rejected);
    EXPECT_EQ(io.count(EventKind::FirmwareInitialization), 1u);
    io.expectNoResetOrPack();
}

TEST(TensixBootState, FullFirmwareGenerationSurvivesEveryRequestAckAndReady) {
    for (uint64_t generation : {0x1234567800000013ull, 0x100000000ull, 0xffffffffffffffffull}) {
        ScriptedIO io;
        io.generation = generation;
        ASSERT_EQ(initialize(io), Result::Ready);
        EXPECT_EQ(io.drainGeneration, generation);
        EXPECT_EQ(io.drainPhase, DrainPhase::AfterInitialization);
        EXPECT_EQ(io.values(EventKind::DrainRequest), (std::vector<uint64_t>{generation, generation}));
        EXPECT_EQ(io.packGeneration, generation);
        EXPECT_EQ(io.publishedGeneration, generation);
        for (auto ack : io.peers) {
            EXPECT_EQ(ack.generation, generation);
        }
        EXPECT_EQ(io.pack.generation, generation);
    }
}

TEST(TensixBootState, MatchingLowWordCannotAcceptAStaleFullWidthPeerGeneration) {
    ScriptedIO io;
    io.generation = 0x200000013ull;
    io.automaticPeers = false;
    // Each peer reports an old firmware identity with the same low word.
    for (auto& ack : io.peers) {
        ack = {19, DrainPhase::BeforeInitialization, true, true};
    }
    EXPECT_EQ(initialize(io), Result::Rejected);
    io.expectNoResetOrPack();
}

TEST(TensixBootState, MatchingLowWordCannotAcceptAStaleFullWidthPackGeneration) {
    ScriptedIO io;
    io.generation = 0x300000013ull;
    io.automaticPack = false;
    io.pack = {19, true, true};
    EXPECT_EQ(initialize(io), Result::Rejected);
    EXPECT_EQ(io.count(EventKind::ResetWrite), 2u);
    EXPECT_EQ(io.count(EventKind::PackRequest), 1u);
    EXPECT_EQ(io.releases, 0u);
    io.expectNotPublished();
}

TEST(TensixBootState, EveryControllerOrTriscPeerMustAcknowledgeBeforeAnyReset) {
    for (unsigned pendingPeer = 0; pendingPeer != 4; ++pendingPeer) {
        SCOPED_TRACE(pendingPeer);
        ScriptedIO io;
        io.automaticPeers = false;
        for (auto& peer : io.peers) {
            peer = {19, DrainPhase::BeforeInitialization, true, true};
        }
        io.peers[pendingPeer] = {};
        EXPECT_THROW(initialize(io), Blocked);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, ScalarDrainCannotBeReplacedByADeclaredPark) {
    for (unsigned peer = 1; peer != 4; ++peer) {
        SCOPED_TRACE(peer);
        ScriptedIO io;
        io.automaticPeers = false;
        for (auto& ack : io.peers) {
            ack = {19, DrainPhase::BeforeInitialization, true, true};
        }
        io.peers[peer].drained = false;
        EXPECT_THROW(initialize(io), Blocked);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, DrainAckCannotReplaceActualPcBufIdle) {
    for (unsigned thread = 0; thread != 3; ++thread) {
        SCOPED_TRACE(thread);
        ScriptedIO io;
        io.pcBufIdle[thread] = false;
        EXPECT_THROW(initialize(io), Blocked);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, PendingPeersMayCompleteWithoutResettingOrInventingTheirAck) {
    ScriptedIO io;
    io.automaticPeers = false;
    io.onPoll = [](ScriptedIO& state) {
        if (state.polls <= 3) {
            state.expectNoResetOrPack();
        }
        if (state.polls >= 3) {
            for (auto& peer : state.peers) {
                peer = {19, state.drainPhase, true, true};
            }
        }
    };
    EXPECT_EQ(initialize(io), Result::Ready);
    EXPECT_GE(io.polls, 3u);
    EXPECT_EQ(io.publications, 1u);
}

TEST(TensixBootState, OverrideWriteMustBeReadBackBeforeAnyDrainOrIdleClaim) {
    ScriptedIO io;
    io.overrideReadbackFails = true;
    EXPECT_EQ(initialize(io), Result::Rejected);
    EXPECT_EQ(io.count(EventKind::DrainRequest), 0u);
    EXPECT_EQ(io.count(EventKind::PcBufIdle), 0u);
    io.expectNoResetOrPack();
}

TEST(TensixBootState, BothTdmaMoversAndCommandFifoMustBeEmptyBeforeReset) {
    for (uint32_t status : {0x09u, 0x0au, 0x0bu, 0x00u}) {
        SCOPED_TRACE(status);
        ScriptedIO io;
        io.tdmaStatus = status;
        EXPECT_THROW(initialize(io), Blocked);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, ActualTdmaProgressCanUnblockColdBootWithoutUnitReset) {
    ScriptedIO io;
    io.tdmaStatus = 0x03;
    io.onPoll = [](ScriptedIO& state) {
        if (state.polls <= 3) {
            state.expectNoResetOrPack();
        }
        if (state.polls == 1) {
            state.tdmaStatus = 0x01;
        }
        if (state.polls == 2) {
            state.tdmaStatus = 0x00;
        }
        if (state.polls == 3) {
            state.tdmaStatus = 0x08;
        }
    };
    EXPECT_EQ(initialize(io), Result::Ready);
    EXPECT_GE(io.polls, 3u);
    EXPECT_EQ(io.publications, 1u);
}

TEST(TensixBootState, TdmaErrorRejectsEvenWhenMoversAreIdleAndFifoIsEmpty) {
    for (uint32_t status : {0x10u, 0x18u, 0x1bu}) {
        SCOPED_TRACE(status);
        ScriptedIO io;
        io.tdmaStatus = status;
        EXPECT_EQ(initialize(io), Result::Rejected);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, AlreadyAssertedOwnedResetCannotAuthorizeColdGenesis) {
    for (uint32_t ownedBit : {0x04u, 0x8000u, 0x10000u}) {
        SCOPED_TRACE(ownedBit);
        ScriptedIO io;
        io.resetWord |= ownedBit;
        EXPECT_EQ(initialize(io), Result::Rejected);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, FailedResetAssertionReadbackCannotStartHoldOrFlush) {
    ScriptedIO io;
    io.resetAssertReadbackFails = true;
    EXPECT_EQ(initialize(io), Result::Rejected);
    ASSERT_EQ(io.count(EventKind::ResetWrite), 1u);
    EXPECT_EQ(io.count(EventKind::ClockRead), 0u);
    EXPECT_EQ(io.count(EventKind::PackRequest), 0u);
    EXPECT_EQ(io.releases, 0u);
    io.expectNotPublished();
}

TEST(TensixBootState, FailedResetReleaseReadbackCannotStartFlush) {
    ScriptedIO io;
    io.resetReleaseReadbackFails = true;
    EXPECT_EQ(initialize(io), Result::Rejected);
    ASSERT_EQ(io.count(EventKind::ResetWrite), 2u);
    EXPECT_EQ(io.count(EventKind::PackRequest), 0u);
    EXPECT_EQ(io.releases, 0u);
    io.expectNotPublished();
}

TEST(TensixBootState, RealElapsedWallclockMustAdvanceWhileResetIsHeld) {
    ScriptedIO io;
    io.clockStep = 0;
    EXPECT_THROW(initialize(io), Blocked);
    ASSERT_EQ(io.count(EventKind::ResetWrite), 1u);
    EXPECT_EQ(io.count(EventKind::PackRequest), 0u);
    EXPECT_EQ(io.releases, 0u);
    io.expectNotPublished();
}

TEST(TensixBootState, ResetHoldUsesUnsignedElapsedTimeAcrossWallclockWrap) {
    ScriptedIO io;
    io.clock = 0xfffffffdu;
    ASSERT_EQ(initialize(io), Result::Ready);
    const auto samples = io.values(EventKind::ClockRead);
    ASSERT_GE(samples.size(), 6u);
    EXPECT_EQ(samples.front(), 0xfffffffdu);
    EXPECT_GE(uint32_t(samples.back() - samples.front()), 5u);
    EXPECT_EQ(io.publications, 1u);
}

TEST(TensixBootState, PackFlushIssueDoesNotPublishItsCompletionOrReleasePeers) {
    ScriptedIO io;
    io.automaticPack = false;
    EXPECT_THROW(initialize(io), Blocked);
    EXPECT_EQ(io.count(EventKind::PackRequest), 1u);
    EXPECT_EQ(io.releases, 0u);
    io.expectNotPublished();
}

TEST(TensixBootState, CompletedPackMustReturnToItsActualPcBufPark) {
    ScriptedIO io;
    io.packPcBufIdle = false;
    EXPECT_THROW(initialize(io), Blocked);
    EXPECT_EQ(io.count(EventKind::PackRequest), 1u);
    EXPECT_EQ(io.releases, 0u);
    io.expectNotPublished();
}

TEST(TensixBootState, PackCompletionAndParkAckAreIndependentRequirements) {
    for (bool completed : {false, true}) {
        SCOPED_TRACE(completed);
        ScriptedIO io;
        io.automaticPack = false;
        io.pack = {19, completed, !completed};
        EXPECT_THROW(initialize(io), Blocked);
        EXPECT_EQ(io.count(EventKind::PackRequest), 1u);
        EXPECT_EQ(io.releases, 0u);
        io.expectNotPublished();
    }
}

TEST(TensixBootState, StalePeerGenerationCannotCrossReset) {
    for (unsigned stalePeer = 0; stalePeer != 4; ++stalePeer) {
        SCOPED_TRACE(stalePeer);
        ScriptedIO io;
        io.automaticPeers = false;
        for (auto& peer : io.peers) {
            peer = {19, DrainPhase::BeforeInitialization, true, true};
        }
        io.peers[stalePeer] = {18, DrainPhase::BeforeInitialization, true, true};
        EXPECT_EQ(initialize(io), Result::Rejected);
        io.expectNoResetOrPack();
    }
}

TEST(TensixBootState, MissingBootGenerationCannotStartColdInitialization) {
    ScriptedIO io;
    io.generation = 0;
    EXPECT_EQ(initialize(io), Result::Rejected);
    EXPECT_EQ(io.count(EventKind::OverrideWrite), 0u);
    EXPECT_EQ(io.count(EventKind::DrainRequest), 0u);
    io.expectNoResetOrPack();
}

TEST(TensixBootState, BootGenerationChangeWhileDrainingCannotCrossReset) {
    ScriptedIO io;
    io.automaticPeers = false;
    io.onPoll = [](ScriptedIO& state) {
        state.generation = 20;
        for (auto& peer : state.peers) {
            peer = {20, state.drainPhase, true, true};
        }
    };
    EXPECT_EQ(initialize(io), Result::Rejected);
    io.expectNoResetOrPack();
}

TEST(TensixBootState, StalePackGenerationCannotPublishReady) {
    ScriptedIO io;
    io.automaticPack = false;
    io.pack = {18, true, true};
    EXPECT_EQ(initialize(io), Result::Rejected);
    EXPECT_EQ(io.count(EventKind::PackRequest), 1u);
    EXPECT_EQ(io.releases, 0u);
    io.expectNotPublished();
}

TEST(TensixBootState, BootGenerationChangeWhileWaitingForPackCannotPublishReady) {
    ScriptedIO io;
    io.automaticPack = false;
    io.onPoll = [](ScriptedIO& state) {
        if (!state.packRequested) {
            return;
        }
        state.generation = 20;
        state.pack = {20, true, true};
    };
    EXPECT_EQ(initialize(io), Result::Rejected);
    EXPECT_EQ(io.releases, 0u);
    io.expectNotPublished();
}

struct ScriptedPeerIO final {
    std::vector<Event> events;
    bool scalarRequestPending = false;
    uint32_t condition = 0;
    uint32_t block = 0;
    void issueStallWait(uint32_t condition, uint32_t block) {
        this->condition = condition;
        this->block = block;
        events.push_back({EventKind::StallWait, condition, block});
    }
    void issueNop() {
        events.push_back({EventKind::Nop});
        if (scalarRequestPending && (condition & 1u) && block == 0x1ffu) {
            throw Blocked();
        }
    }
    void tensixSync() { events.push_back({EventKind::TensixSync}); }
    void publishDrainAndParkAck(uint64_t generation, DrainPhase phase) {
        events.push_back({EventKind::PeerAck, generation, static_cast<uint8_t>(phase)});
    }
    void waitPcBufCommand() {
        events.push_back({EventKind::PcBufCommand});
        throw Blocked();
    }
};

TEST(TensixBootPeer, DrainIncludesScalarOutstandingWorkBeforeActualPark) {
    ScriptedPeerIO io;
    EXPECT_THROW(drainAndParkPeer(io, 0x500000013ull, DrainPhase::BeforeInitialization), Blocked);
    ASSERT_EQ(io.events.size(), 5u);
    EXPECT_EQ(io.events[0].kind, EventKind::StallWait);
    EXPECT_EQ(io.events[0].first, 0x1e1fu);
    EXPECT_EQ(io.events[0].second, 0x1ffu);
    EXPECT_EQ(io.events[1].kind, EventKind::Nop);
    EXPECT_EQ(io.events[2].kind, EventKind::TensixSync);
    EXPECT_EQ(io.events[3].kind, EventKind::PeerAck);
    EXPECT_EQ(io.events[3].first, 0x500000013ull);
    EXPECT_EQ(io.events[3].second, static_cast<uint8_t>(DrainPhase::BeforeInitialization));
    EXPECT_EQ(io.events[4].kind, EventKind::PcBufCommand);
}

TEST(TensixBootPeer, InvalidGenerationOrPhaseCannotInjectOrPublishAnAck) {
    ScriptedPeerIO missingGeneration;
    drainAndParkPeer(missingGeneration, 0, DrainPhase::BeforeInitialization);
    EXPECT_TRUE(missingGeneration.events.empty());
    for (DrainPhase phase : {DrainPhase::None, static_cast<DrainPhase>(0xff)}) {
        ScriptedPeerIO invalidPhase;
        drainAndParkPeer(invalidPhase, 0x500000013ull, phase);
        EXPECT_TRUE(invalidPhase.events.empty());
    }
}

TEST(TensixBootPeer, PostInitializationAckRetainsTheSameFullGenerationAndPhase) {
    ScriptedPeerIO io;
    EXPECT_THROW(drainAndParkPeer(io, 0x600000013ull, DrainPhase::AfterInitialization), Blocked);
    ASSERT_EQ(io.events.size(), 5u);
    EXPECT_EQ(io.events[3].kind, EventKind::PeerAck);
    EXPECT_EQ(io.events[3].first, 0x600000013ull);
    EXPECT_EQ(io.events[3].second, static_cast<uint8_t>(DrainPhase::AfterInitialization));
}

TEST(TensixBootPeer, PendingScalarRequestCannotPublishParkAck) {
    ScriptedPeerIO io;
    io.scalarRequestPending = true;
    EXPECT_THROW(drainAndParkPeer(io, 0x500000013ull, DrainPhase::BeforeInitialization), Blocked);
    ASSERT_EQ(io.events.size(), 2u);
    EXPECT_EQ(io.events[0].kind, EventKind::StallWait);
    EXPECT_NE(io.events[0].first & 1u, 0u);
    EXPECT_EQ(io.events[1].kind, EventKind::Nop);
}


struct WireBackedPeerIO final {
    tt_tensix_boot_state_region& region;
    unsigned peerIndex = 0;  // 0..2 for TRISC0..2
    bool blockedInWait = false;
    void issueStallWait(uint32_t, uint32_t) {}
    void issueNop() {}
    void tensixSync() {}
    void publishDrainAndParkAck(uint64_t generation, DrainPhase phase) {
        wire::publish_peer_ack(
            region.trisc_drain_ack[peerIndex],
            generation,
            static_cast<uint8_t>(phase),
            true,
            true,
            [] {});
    }
    void waitPcBufCommand() {
        blockedInWait = true;
        throw Blocked();
    }
};

struct WireBackedCoordinatorIO final {
    tt_tensix_boot_state_region region{};
    uint32_t overrideWord = 0xc0a5a5a5u | 0x00100401u;
    uint32_t resetWord = 0xa5000000u;
    uint32_t tdmaStatus = 0x08u;
    uint32_t clock = 100u;
    unsigned polls = 0;
    bool deferNextCommandResponse = false;
    bool deferAfterInit = false;
    std::array<bool, 3> pcBufIdle{true, true, true};
    bool packPcBufIdle = true;

    void publishHostBootRegion(uint64_t generation, uint32_t abi = TT_TENSIX_BOOT_STATE_ABI_VERSION) {
        region = tt_tensix_boot_state_region{};
        setHostBootGeneration(generation, abi);
    }

    void setHostBootGeneration(uint64_t generation, uint32_t abi = TT_TENSIX_BOOT_STATE_ABI_VERSION) {
        region.control.abi_version = abi;
        region.control.boot_generation_lo = static_cast<uint32_t>(generation);
        region.control.boot_generation_hi = static_cast<uint32_t>(generation >> 32);
        region.control.ready_flag = 0;
    }

    uint64_t bootGeneration() {
        return wire::read_boot_generation(region, [] {});
    }
    uint32_t readPcBufOverride() { return overrideWord; }
    void writePcBufOverride(uint32_t value) { overrideWord = value; }
    void requestDrainAndPark(uint64_t generation, DrainPhase phase) {
        const uint32_t cmd = phase == DrainPhase::BeforeInitialization
                                 ? TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT
                                 : TT_TENSIX_BOOT_CMD_DRAIN_AFTER_INIT;
        wire::publish_command(region.control, cmd, generation, [] {});
        if (deferNextCommandResponse) {
            return;
        }
        respondToCommand();
    }
    void respondToCommand() {
        uint32_t cmd = 0;
        uint64_t seenGeneration = 0;
        ASSERT_TRUE(wire::try_read_command(region.control, cmd, seenGeneration, [] {}));
        if (cmd == TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT || cmd == TT_TENSIX_BOOT_CMD_DRAIN_AFTER_INIT) {
            const DrainPhase phase = cmd == TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT
                                         ? DrainPhase::BeforeInitialization
                                         : DrainPhase::AfterInitialization;
            for (unsigned t = 0; t != 3; ++t) {
                WireBackedPeerIO peer{region, t};
                EXPECT_THROW(drainAndParkPeer(peer, seenGeneration, phase), Blocked);
                EXPECT_TRUE(peer.blockedInWait);
            }
        } else if (cmd == TT_TENSIX_BOOT_CMD_PACK_GENESIS) {
            wire::publish_pack_ack(region.trisc2_pack_ack, seenGeneration, true, true, [] {});
        }
    }
    DrainAndParkAck readDrainAndParkAck(unsigned peer) {
        if (peer == 0) {
            return {wire::read_boot_generation(region, [] {}),
                    region.control.cmd_code == TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT
                        ? DrainPhase::BeforeInitialization
                        : DrainPhase::AfterInitialization,
                    true,
                    true};
        }
        const auto ack = wire::read_peer_ack(region.trisc_drain_ack[peer - 1], [] {});
        return {ack.generation, static_cast<DrainPhase>(ack.phase), ack.drained, ack.parked};
    }
    void waitPcBufIdle(unsigned) {}
    uint32_t readTdmaStatus() { return tdmaStatus; }
    void poll() {
        if (++polls > 32) {
            throw Blocked();
        }
        ++clock;
        if (deferNextCommandResponse) {
            deferNextCommandResponse = false;
            respondToCommand();
        }
    }
    void initializeFirmwareState(uint64_t) {
        if (deferAfterInit) {
            deferNextCommandResponse = true;
        }
    }
    uint32_t readSoftReset() { return resetWord; }
    void writeSoftReset(uint32_t value) { resetWord = value; }
    uint32_t readWallclock() { return ++clock; }
    void requestPackGenesis(uint64_t generation) {
        wire::publish_command(region.control, TT_TENSIX_BOOT_CMD_PACK_GENESIS, generation, [] {});
        respondToCommand();
    }
    PackGenesisAck readPackGenesisAck() {
        const auto ack = wire::read_pack_ack(region.trisc2_pack_ack, [] {});
        return {ack.generation, ack.completed, ack.parked};
    }
    void releasePeers() {
        wire::publish_command(
            region.control,
            TT_TENSIX_BOOT_CMD_RELEASE,
            wire::read_boot_generation(region, [] {}),
            [] {});
    }
    void publishReady(uint64_t) { region.control.ready_flag = 1u; }
};

TEST(TensixBootWire, HostReceivesOnlyAReleasedSameGenerationWorker) {
    constexpr uint64_t generation = 0x0000000300000017ULL;
    WireBackedCoordinatorIO io;
    io.publishHostBootRegion(generation);
    EXPECT_FALSE(wire::completed_reset(io.region, generation));
    io.region.control.ready_flag = 1;
    EXPECT_FALSE(wire::completed_reset(io.region, generation));
    io.publishHostBootRegion(generation);
    ASSERT_EQ(initialize(io), Result::Ready);
    EXPECT_TRUE(wire::completed_reset(io.region, generation));
    EXPECT_FALSE(wire::completed_reset(io.region, uint32_t(generation)));
    EXPECT_FALSE(wire::completed_reset(io.region, 0));
    auto incomplete = io.region;
    incomplete.control.cmd_code = TT_TENSIX_BOOT_CMD_PACK_GENESIS;
    EXPECT_FALSE(wire::completed_reset(incomplete, generation));
    incomplete = io.region;
    incomplete.trisc_drain_ack[0].seq |= 1;
    EXPECT_FALSE(wire::completed_reset(incomplete, generation));
    incomplete = io.region;
    incomplete.trisc_drain_ack[1].phase = TT_TENSIX_BOOT_DRAIN_PHASE_BEFORE_INIT;
    EXPECT_FALSE(wire::completed_reset(incomplete, generation));
    incomplete = io.region;
    incomplete.trisc_drain_ack[2].generation_hi++;
    EXPECT_FALSE(wire::completed_reset(incomplete, generation));
    incomplete = io.region;
    incomplete.trisc2_pack_ack.parked = 0;
    EXPECT_FALSE(wire::completed_reset(incomplete, generation));
}

TEST(WormholePackBootTest, CompletedFlushDoesNotCertifyReleaseOrPeerPark) {
    constexpr uint64_t generation = 0x0000000300000017ULL;
    WireBackedCoordinatorIO io;
    io.publishHostBootRegion(generation);
    wire::publish_command(io.region.control, TT_TENSIX_BOOT_CMD_PACK_GENESIS, generation, [] {});
    wire::publish_pack_ack(io.region.trisc2_pack_ack, generation, true, false, [] {});
    const auto ack = wire::read_pack_ack(io.region.trisc2_pack_ack, [] {});
    EXPECT_EQ(ack.generation, generation);
    EXPECT_TRUE(ack.completed);
    EXPECT_FALSE(ack.parked);
    EXPECT_FALSE(wire::completed_reset(io.region, generation));
    ASSERT_EQ(initialize(io), Result::Ready);
    wire::publish_pack_ack(io.region.trisc2_pack_ack, generation, true, false, [] {});
    EXPECT_FALSE(wire::completed_reset(io.region, generation));
}

TEST(WormholePackBootTest, ReleaseRequiresBothCommittedPeerRoundsAndTheExactGeneration) {
    constexpr uint64_t generation = 0x0000000300000017ULL;
    WireBackedCoordinatorIO io;
    io.publishHostBootRegion(generation);
    auto command = [&](uint32_t value) {
        wire::publish_command(io.region.control, value, generation, [] {});
    };
    command(TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT);
    for (auto& peer : io.region.trisc_drain_ack)
        wire::publish_peer_ack(peer, generation, TT_TENSIX_BOOT_DRAIN_PHASE_BEFORE_INIT, true, true, [] {});
    command(TT_TENSIX_BOOT_CMD_DRAIN_AFTER_INIT);
    for (auto& peer : io.region.trisc_drain_ack)
        wire::publish_peer_ack(peer, generation, TT_TENSIX_BOOT_DRAIN_PHASE_AFTER_INIT, true, true, [] {});
    command(TT_TENSIX_BOOT_CMD_PACK_GENESIS);
    wire::publish_pack_ack(io.region.trisc2_pack_ack, generation, true, true, [] {});
    auto released = [&](const auto& region) { return wormhole::pack_boot::released(region, generation, [] {}); };
    EXPECT_FALSE(released(io.region));
    command(TT_TENSIX_BOOT_CMD_RELEASE);
    EXPECT_TRUE(released(io.region));
    for (unsigned t = 0; t != 3; ++t) {
        auto missing = io.region;
        missing.trisc_drain_ack[t].seq = 2;  // AfterInit written without BeforeInit.
        EXPECT_FALSE(released(missing));
        missing.trisc_drain_ack[t] = {};
        EXPECT_FALSE(released(missing));
        missing = io.region;
        missing.trisc_drain_ack[t].generation_hi = 0;
        EXPECT_FALSE(released(missing));
    }
    auto invalid = io.region;
    invalid.trisc2_pack_ack.parked = 0;
    EXPECT_FALSE(released(invalid));
    invalid = io.region;
    invalid.control.cmd_generation_hi = 0;
    EXPECT_FALSE(released(invalid));
    invalid = io.region;
    invalid.control.ready_flag = 1;
    EXPECT_FALSE(released(invalid));
}

TEST(TensixBootWire, TwoRoundGreaterThan32BitBootGenerationRejectsStaleAcks) {
    WireBackedCoordinatorIO io;
    constexpr uint64_t kGen1 = 0x0000000300000017ULL;
    constexpr uint64_t kGen2 = 0x0000000300000018ULL;
    io.publishHostBootRegion(kGen1);
    ASSERT_EQ(initialize(io), Result::Ready);
    EXPECT_EQ(io.region.control.ready_flag, 1u);
    {
        uint32_t cmd = 0;
        uint64_t gen = 0;
        ASSERT_TRUE(wire::try_read_command(io.region.control, cmd, gen, [] {}));
        EXPECT_EQ(cmd, uint32_t(TT_TENSIX_BOOT_CMD_RELEASE));
        EXPECT_EQ(gen, kGen1);
    }

    // Mutate only boot_generation without clearing prior trisc_drain_ack[0..2];
    // coordinator must reject stale kGen1 peer ACKs immediately.
    io.setHostBootGeneration(kGen2);
    io.deferNextCommandResponse = true;
    EXPECT_EQ(initialize(io), Result::Rejected);
    io.deferNextCommandResponse = false;
    EXPECT_EQ(io.region.control.ready_flag, 0u);

    // Fresh host multicast publication zeroes the 160 B boot region. Defer the
    // AfterInitialization ACK so the coordinator polls while peers still hold
    // (kGen2, BeforeInitialization), then advances once all publish AfterInitialization.
    io.publishHostBootRegion(kGen2);
    io.polls = 0;
    io.deferAfterInit = true;
    ASSERT_EQ(initialize(io), Result::Ready);
    EXPECT_GE(io.polls, 1u);
    EXPECT_EQ(io.region.control.ready_flag, 1u);
    for (unsigned t = 0; t != 3; ++t) {
        const auto ack = wire::read_peer_ack(io.region.trisc_drain_ack[t], [] {});
        EXPECT_EQ(ack.generation, kGen2);
        EXPECT_EQ(ack.phase, uint8_t(TT_TENSIX_BOOT_DRAIN_PHASE_AFTER_INIT));
        EXPECT_TRUE(ack.drained);
        EXPECT_TRUE(ack.parked);
    }
    const auto packAck = wire::read_pack_ack(io.region.trisc2_pack_ack, [] {});
    EXPECT_EQ(packAck.generation, kGen2);
    EXPECT_TRUE(packAck.completed);
    EXPECT_TRUE(packAck.parked);
    uint32_t finalCmd = 0;
    uint64_t finalGen = 0;
    ASSERT_TRUE(wire::try_read_command(io.region.control, finalCmd, finalGen, [] {}));
    EXPECT_EQ(finalCmd, uint32_t(TT_TENSIX_BOOT_CMD_RELEASE));
    EXPECT_EQ(finalGen, kGen2);
}
TEST(TensixBootWire, TornOddSeqAndMismatchedSeqRejectCommandAndAcks) {
    tt_tensix_boot_state_region region{};
    constexpr uint64_t kGen = 0x0000000900000021ULL;
    wire::publish_command(region.control, TT_TENSIX_BOOT_CMD_DRAIN_BEFORE_INIT, kGen, [] {});
    wire::publish_peer_ack(
        region.trisc_drain_ack[1], kGen, TT_TENSIX_BOOT_DRAIN_PHASE_BEFORE_INIT, true, true, [] {});
    wire::publish_pack_ack(region.trisc2_pack_ack, kGen, true, true, [] {});

    // Odd sequence numbers indicate an in-progress write and must be rejected.
    region.control.cmd_seq |= 1u;
    region.trisc_drain_ack[1].seq |= 1u;
    region.trisc2_pack_ack.seq |= 1u;
    uint32_t cmd = 0;
    uint64_t gen = 0;
    EXPECT_FALSE(wire::try_read_command(region.control, cmd, gen, [] {}));
    EXPECT_EQ(wire::read_peer_ack(region.trisc_drain_ack[1], [] {}).generation, 0u);
    EXPECT_EQ(wire::read_pack_ack(region.trisc2_pack_ack, [] {}).generation, 0u);

    // Mismatched even s1 != s2 during a concurrent writer flip must be rejected.
    region.control.cmd_seq &= ~1u;
    region.trisc_drain_ack[1].seq &= ~1u;
    region.trisc2_pack_ack.seq &= ~1u;
    unsigned step = 0;
    EXPECT_FALSE(wire::try_read_command(region.control, cmd, gen, [&] {
        if (++step == 3) {
            region.control.cmd_seq += 2u;
        }
    }));
    step = 0;
    EXPECT_EQ(
        wire::read_peer_ack(region.trisc_drain_ack[1], [&] {
            if (++step == 3) {
                region.trisc_drain_ack[1].seq += 2u;
            }
        }).generation,
        0u);
    step = 0;
    EXPECT_EQ(
        wire::read_pack_ack(region.trisc2_pack_ack, [&] {
            if (++step == 3) {
                region.trisc2_pack_ack.seq += 2u;
            }
        }).generation,
        0u);
}

TEST(TensixBootWire, InvalidAbiVersionOrZeroGenerationRejectsBoot) {
    WireBackedCoordinatorIO io;
    io.publishHostBootRegion(0);
    EXPECT_EQ(initialize(io), Result::Rejected);

    io.publishHostBootRegion(0x0000000100000005ULL, TT_TENSIX_BOOT_STATE_ABI_VERSION + 1u);
    EXPECT_EQ(initialize(io), Result::Rejected);

    io.publishHostBootRegion(0x0000000100000005ULL, TT_TENSIX_BOOT_STATE_ABI_VERSION);
    unsigned inv = 0;
    EXPECT_EQ(
        wire::read_boot_generation(io.region, [&] {
            if (++inv == 2) {
                io.region.control.abi_version = 0;
            }
        }),
        0u);
}

}  // namespace
}  // namespace tt::tensix_boot_state
