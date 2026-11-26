// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>

#include <atomic>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <thread>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/memory_pin.hpp>
#include <tt-umd/chip_helpers/sysmem_retirement.hpp>
#include "common/memory_pin_impl.hpp"

namespace tt::tt_metal {
namespace {

TEST(MemoryPinTest, CPU_Lifecycle) {
    int inc_count = 0;
    int dec_count = 0;
    {
        MemoryPin pin([&]() { inc_count++; }, [&]() { dec_count++; });
        EXPECT_EQ(inc_count, 1);
        EXPECT_EQ(dec_count, 0);
    }
    EXPECT_EQ(inc_count, 1);
    EXPECT_EQ(dec_count, 1);
}

TEST(MemoryPinTest, CPU_EmptyPin) {
    {
        MemoryPin pin;
        EXPECT_EQ(pin, nullptr);
    }

    {
        int inc_count = 0;
        int dec_count = 0;
        auto pin = MemoryPin([&]() { inc_count++; }, [&]() { dec_count++; });
        EXPECT_NE(pin, nullptr);
    }
}

TEST(MemoryPinTest, CPU_FromSharedPtr) {
    auto ptr = std::make_shared<int>(42);
    MemoryPin pin(ptr);

    EXPECT_EQ(ptr.use_count(), 2);

    {
        auto pin2 = pin;
        EXPECT_EQ(ptr.use_count(), 3);
    }

    EXPECT_EQ(ptr.use_count(), 2);
}

TEST(MemoryPinTest, CPU_FinalReleaseCallbackRunsBeforeLastDecrement) {
    std::vector<std::string> events;
    {
        MemoryPin pin([]() {}, [&events]() { events.push_back("decrement"); });
        pin.impl().add_final_release_callback([&events]() { events.push_back("final_release"); });

        {
            MemoryPin pin_copy(pin);
        }
        EXPECT_THAT(events, ::testing::ElementsAre("decrement"));
    }

    EXPECT_THAT(events, ::testing::ElementsAre("decrement", "final_release", "decrement"));
}

TEST(MemoryPinTest, CPU_CopyConstruction) {
    int inc_count = 0;
    int dec_count = 0;
    MemoryPin pin1([&]() { inc_count++; }, [&]() { dec_count++; });
    EXPECT_EQ(inc_count, 1);
    EXPECT_EQ(dec_count, 0);
    {
        MemoryPin pin2(pin1);
        EXPECT_EQ(inc_count, 2);
        EXPECT_EQ(dec_count, 0);
    }
    EXPECT_EQ(inc_count, 2);
    EXPECT_EQ(dec_count, 1);
}

TEST(MemoryPinTest, CPU_CopyAssignment) {
    int inc_count1 = 0;
    int dec_count1 = 0;
    int inc_count2 = 0;
    int dec_count2 = 0;

    MemoryPin pin1([&]() { inc_count1++; }, [&]() { dec_count1++; });
    EXPECT_EQ(inc_count1, 1);
    EXPECT_EQ(dec_count1, 0);

    {
        MemoryPin pin2([&]() { inc_count2++; }, [&]() { dec_count2++; });
        EXPECT_EQ(inc_count2, 1);
        EXPECT_EQ(dec_count2, 0);

        pin2 = pin1;
        EXPECT_EQ(inc_count1, 2);
        EXPECT_EQ(dec_count1, 0);
        EXPECT_EQ(inc_count2, 1);
        EXPECT_EQ(dec_count2, 1);
    }
    EXPECT_EQ(inc_count1, 2);
    EXPECT_EQ(dec_count1, 1);
    EXPECT_EQ(inc_count2, 1);
    EXPECT_EQ(dec_count2, 1);
}

TEST(MemoryPinTest, CPU_CopyAssignmentToEmpty) {
    int inc_count = 0;
    int dec_count = 0;
    MemoryPin pin1([&]() { inc_count++; }, [&]() { dec_count++; });
    EXPECT_EQ(inc_count, 1);
    EXPECT_EQ(dec_count, 0);

    {
        MemoryPin pin2;
        pin2 = pin1;
        EXPECT_EQ(inc_count, 2);
        EXPECT_EQ(dec_count, 0);
    }
    EXPECT_EQ(inc_count, 2);
    EXPECT_EQ(dec_count, 1);
}

TEST(MemoryPinTest, CPU_MoveConstruction) {
    int inc_count = 0;
    int dec_count = 0;
    MemoryPin pin1([&]() { inc_count++; }, [&]() { dec_count++; });
    EXPECT_EQ(inc_count, 1);
    EXPECT_EQ(dec_count, 0);

    {
        MemoryPin pin2(std::move(pin1));
        EXPECT_EQ(inc_count, 1);
        EXPECT_EQ(dec_count, 0);
        // NOLINTNEXTLINE(bugprone-use-after-move)
        EXPECT_EQ(pin1, nullptr);
    }
    EXPECT_EQ(inc_count, 1);
    EXPECT_EQ(dec_count, 1);
}

TEST(MemoryPinTest, CPU_MoveAssignment) {
    int inc_count1 = 0;
    int dec_count1 = 0;
    int inc_count2 = 0;
    int dec_count2 = 0;

    MemoryPin pin1([&]() { inc_count1++; }, [&]() { dec_count1++; });
    EXPECT_EQ(inc_count1, 1);
    EXPECT_EQ(dec_count1, 0);

    {
        MemoryPin pin2([&]() { inc_count2++; }, [&]() { dec_count2++; });
        EXPECT_EQ(inc_count2, 1);
        EXPECT_EQ(dec_count2, 0);

        pin2 = std::move(pin1);
        EXPECT_EQ(inc_count1, 1);
        EXPECT_EQ(dec_count1, 0);
        EXPECT_EQ(inc_count2, 1);
        EXPECT_EQ(dec_count2, 1);
        // NOLINTNEXTLINE(bugprone-use-after-move)
        EXPECT_EQ(pin1, nullptr);
    }
    EXPECT_EQ(inc_count1, 1);
    EXPECT_EQ(dec_count1, 1);
    EXPECT_EQ(inc_count2, 1);
    EXPECT_EQ(dec_count2, 1);
}

TEST(MemoryPinTest, CPU_MoveAssignmentToEmpty) {
    int inc_count = 0;
    int dec_count = 0;
    MemoryPin pin1([&]() { inc_count++; }, [&]() { dec_count++; });
    EXPECT_EQ(inc_count, 1);
    EXPECT_EQ(dec_count, 0);

    {
        MemoryPin pin2;
        EXPECT_NE(pin1, nullptr);
        EXPECT_EQ(pin2, nullptr);

        pin2 = std::move(pin1);

        EXPECT_EQ(inc_count, 1);
        EXPECT_EQ(dec_count, 0);
        // NOLINTNEXTLINE(bugprone-use-after-move)
        EXPECT_EQ(pin1, nullptr);
        EXPECT_NE(pin2, nullptr);
    }
    EXPECT_EQ(inc_count, 1);
    EXPECT_EQ(dec_count, 1);
}


// The concrete test retirement exercises the public UMD receipt contract. It never owns a device.
class BackingReceiptTestRetirement final : public tt::umd::SysmemRetirement {
public:
    explicit BackingReceiptTestRetirement(tt::umd::SysmemRetirementState state) : state_(state) {}
    void release_confirmation() { publish(tt::umd::SysmemRetirementState::Released); }

private:
    void release() override { publish(state_); }
    tt::umd::SysmemRetirementState state_;
};

TEST(MemoryPinTest, CPU_BackingLeaseDoesNotDelayFinalReleaseCallback) {
    std::vector<std::string> events;
    std::shared_ptr<void> backing;
    {
        MemoryPin pin([&]() { events.push_back("increment"); }, [&]() { events.push_back("decrement"); });
        pin.impl().add_final_release_callback([&]() { events.push_back("final_release"); });
        backing = pin.impl().share_backing();
        EXPECT_THAT(events, ::testing::ElementsAre("increment", "increment"));
    }
    EXPECT_THAT(events, ::testing::ElementsAre("increment", "increment", "final_release", "decrement"));
    backing.reset();
    EXPECT_THAT(events, ::testing::ElementsAre("increment", "increment", "final_release", "decrement", "decrement"));
}

TEST(MemoryPinTest, CPU_BackingLeaseKeepsActualSharedResource) {
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    std::shared_ptr<void> backing;
    {
        MemoryPin pin(bytes);
        bytes.reset();
        backing = pin.impl().share_backing();
    }
    EXPECT_FALSE(weak.expired());
    backing.reset();
    EXPECT_TRUE(weak.expired());
}

TEST(MemoryPinTest, CPU_BackingLeaseCopiesReleaseOnePin) {
    int increments = 0;
    int decrements = 0;
    std::shared_ptr<void> second;
    {
        MemoryPin pin([&]() { ++increments; }, [&]() { ++decrements; });
        auto first = pin.impl().share_backing();
        second = first;
        EXPECT_EQ(increments, 2);
        first.reset();
        EXPECT_EQ(decrements, 0);
    }
    EXPECT_EQ(decrements, 1);
    second.reset();
    EXPECT_EQ(decrements, 2);
}

TEST(MemoryPinTest, CPU_BackingLeaseSurvivesPinCopyAssignment) {
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    MemoryPin pin(bytes);
    auto backing = pin.impl().share_backing();
    bytes.reset();
    MemoryPin replacement(std::make_shared<int>(42));
    pin = replacement;
    EXPECT_FALSE(weak.expired());
    backing.reset();
    EXPECT_TRUE(weak.expired());
}

TEST(MemoryPinTest, CPU_BackingLeaseSurvivesPinMoveAssignment) {
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    MemoryPin pin(bytes);
    auto backing = pin.impl().share_backing();
    bytes.reset();
    pin = MemoryPin(std::make_shared<int>(42));
    EXPECT_FALSE(weak.expired());
    backing.reset();
    EXPECT_TRUE(weak.expired());
}

TEST(MemoryPinTest, CPU_PendingReceiptKeepsBackingAfterMappingHandleDrop) {
    auto retirement = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::OriginalClosePending);
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    {
        MemoryPin pin(bytes);
        auto receipt = retirement->receipt();
        receipt.retain_backing(pin.impl().share_backing());
        bytes.reset();
        retirement->retire();
        EXPECT_EQ(receipt.status().state, tt::umd::SysmemRetirementState::OriginalClosePending);
    }
    EXPECT_FALSE(weak.expired());
    retirement->release_confirmation();
    EXPECT_TRUE(weak.expired());
}

TEST(MemoryPinTest, CPU_FailedReceiptCannotReleaseBorrowedBacking) {
    auto retirement = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::Failed);
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    {
        MemoryPin pin(bytes);
        retirement->receipt().retain_backing(pin.impl().share_backing());
        bytes.reset();
        auto receipt = retirement->retire();
        EXPECT_EQ(receipt.status().state, tt::umd::SysmemRetirementState::Failed);
    }
    EXPECT_FALSE(weak.expired());
    // This explicit test transition models external confirmed release, never a destructor fallback.
    retirement->release_confirmation();
    EXPECT_TRUE(weak.expired());
}

TEST(MemoryPinTest, CPU_AlreadyReleasedReceiptDoesNotRetainBacking) {
    auto retirement = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::Released);
    retirement->retire();
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    {
        MemoryPin pin(bytes);
        retirement->receipt().retain_backing(pin.impl().share_backing());
        bytes.reset();
    }
    EXPECT_TRUE(weak.expired());
}

TEST(MemoryPinTest, CPU_RepeatedMappingsRequireEveryReleasedReceipt) {
    auto first = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::Released);
    auto second = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::OriginalClosePending);
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    {
        MemoryPin pin(bytes);
        auto backing = pin.impl().share_backing();
        first->receipt().retain_backing(backing);
        first->receipt().retain_backing(backing);
        second->receipt().retain_backing(backing);
        bytes.reset();
        first->retire();
        second->retire();
    }
    EXPECT_FALSE(weak.expired());
    second->release_confirmation();
    EXPECT_TRUE(weak.expired());
}

TEST(MemoryPinTest, CPU_PartialMapExceptionRetainsAllUnconfirmedBacking) {
    auto first = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::OriginalClosePending);
    auto second = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::OriginalCloseFailed);
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    {
        MemoryPin pin(bytes);
        auto backing = pin.impl().share_backing();
        bytes.reset();
        EXPECT_THROW(
            {
                first->receipt().retain_backing(backing);
                second->receipt().retain_backing(backing);
                first->retire();
                second->retire();
                throw std::runtime_error("second mapping failed after PIN");
            },
            std::runtime_error);
    }
    EXPECT_FALSE(weak.expired());
    first->release_confirmation();
    EXPECT_FALSE(weak.expired());
    second->release_confirmation();
    EXPECT_TRUE(weak.expired());
}

TEST(MemoryPinTest, CPU_ReceiptRetainsEveryDistinctBackingOwner) {
    auto retirement = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::OriginalClosePending);
    auto first = std::make_shared<int>(1);
    auto second = std::make_shared<int>(2);
    std::weak_ptr<int> weak_first = first;
    std::weak_ptr<int> weak_second = second;
    retirement->receipt().retain_backing(first);
    retirement->receipt().retain_backing(second);
    first.reset();
    second.reset();
    retirement->retire();
    EXPECT_FALSE(weak_first.expired());
    EXPECT_FALSE(weak_second.expired());
    retirement->release_confirmation();
    EXPECT_TRUE(weak_first.expired());
    EXPECT_TRUE(weak_second.expired());
}

TEST(MemoryPinTest, CPU_BackingDeleterMayReadReleasedReceipt) {
    auto retirement = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::Released);
    auto receipt = retirement->receipt();
    bool destroyed = false;
    auto backing = std::shared_ptr<void>(new int(1), [receipt, &destroyed](void* value) {
        EXPECT_EQ(receipt.status().state, tt::umd::SysmemRetirementState::Released);
        destroyed = true;
        delete static_cast<int*>(value);
    });
    receipt.retain_backing(backing);
    backing.reset();
    retirement->retire();
    EXPECT_TRUE(destroyed);
}

TEST(MemoryPinTest, CPU_AttachBackingRacesReleasedPublication) {
    for (int iteration = 0; iteration < 64; ++iteration) {
        auto retirement = std::make_shared<BackingReceiptTestRetirement>(tt::umd::SysmemRetirementState::Released);
        std::atomic<int> destroyed = 0;
        std::atomic<bool> start = false;
        auto backing = std::shared_ptr<void>(new int(iteration), [&destroyed](void* value) {
            ++destroyed;
            delete static_cast<int*>(value);
        });
        std::thread attach([&]() {
            while (!start.load(std::memory_order_acquire)) { std::this_thread::yield(); }
            retirement->receipt().retain_backing(backing);
        });
        std::thread release([&]() {
            while (!start.load(std::memory_order_acquire)) { std::this_thread::yield(); }
            retirement->retire();
        });
        start.store(true, std::memory_order_release);
        attach.join();
        release.join();
        backing.reset();
        EXPECT_EQ(destroyed.load(), 1);
    }
}

}  // namespace
}  // namespace tt::tt_metal
