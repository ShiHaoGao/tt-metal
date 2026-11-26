// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>

#include <tt_stl/span.hpp>

#include <atomic>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <thread>
#include <vector>

#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/memory_pin.hpp>
#include "common/memory_pin_impl.hpp"
#include <tt-umd/chip_helpers/sysmem_retirement.hpp>

namespace tt::tt_metal {
namespace {

using ::testing::Eq;
using ::testing::Pointwise;

TEST(HostBufferTest, CPU_Empty) {
    HostBuffer buffer;
    EXPECT_TRUE(buffer.view_bytes().empty());
}

TEST(HostBufferTest, CPU_BasicOwned) {
    HostBuffer buffer(std::vector<int>{1, 2, 3});

    EXPECT_THAT(buffer.view_as<int>(), Pointwise(Eq(), {1, 2, 3}));

    auto writable_view = buffer.view_as<int>();
    writable_view[1] = 5;

    EXPECT_THAT(buffer.view_as<int>(), Pointwise(Eq(), {1, 5, 3}));
}

TEST(HostBufferTest, CPU_BasicBorrowed) {
    int num_increments = 0;
    int num_decrements = 0;
    std::vector<int> vec = {1, 2, 3};
    HostBuffer buffer(
        ttsl::Span<int>(vec.data(), vec.size()),
        MemoryPin([&]() { num_increments++; }, [&]() { num_decrements++; }));

    EXPECT_EQ(num_increments, 1);
    EXPECT_EQ(num_decrements, 0);
    EXPECT_THAT(buffer.view_as<int>(), Pointwise(Eq(), {1, 2, 3}));

    auto writable_view = buffer.view_as<int>();
    writable_view[1] = 5;
    EXPECT_THAT(buffer.view_as<int>(), Pointwise(Eq(), {1, 5, 3}));
}

TEST(HostBufferTest, CPU_IncorrectCast) {
    HostBuffer buffer(std::vector<int>{1, 2, 3});
    EXPECT_ANY_THROW({ buffer.view_as<float>(); });
}

TEST(HostBufferTest, CPU_ShallowCopy) {
    HostBuffer buffer(std::vector<int>{1, 2, 3});
    HostBuffer copy = buffer;

    EXPECT_THAT(buffer.view_as<int>(), Pointwise(Eq(), {1, 2, 3}));
    EXPECT_THAT(copy.view_as<int>(), Pointwise(Eq(), {1, 2, 3}));

    auto writable_view = buffer.view_as<int>();
    writable_view[1] = 5;
    EXPECT_THAT(buffer.view_as<int>(), Pointwise(Eq(), {1, 5, 3}));
    EXPECT_THAT(copy.view_as<int>(), Pointwise(Eq(), {1, 5, 3}));
}


class HostBackingTestRetirement final : public tt::umd::SysmemRetirement {
public:
    void release_confirmation() { publish(tt::umd::SysmemRetirementState::Released); }

private:
    void release() override { publish(tt::umd::SysmemRetirementState::OriginalClosePending); }
};

TEST(HostBufferTest, CPU_FinalReleaseCallbackRunsWhileBackingRemainsMapped) {
    std::vector<std::string> events;
    auto retirement = std::make_shared<HostBackingTestRetirement>();
    {
        std::vector<int> data = {1, 2, 3};
        HostBuffer buffer(
            ttsl::Span<int>(data.data(), data.size()),
            MemoryPin([&]() { events.push_back("increment"); }, [&]() { events.push_back("decrement"); }));
        auto pin = buffer.pin();
        pin.impl().add_final_release_callback([&]() { events.push_back("final_release"); });
        retirement->receipt().retain_backing(pin.impl().share_backing());
        retirement->retire();
    }
    EXPECT_THAT(events, ::testing::ElementsAre("increment", "increment", "increment", "decrement", "final_release", "decrement"));
    retirement->release_confirmation();
    EXPECT_THAT(events, ::testing::ElementsAre("increment", "increment", "increment", "decrement", "final_release", "decrement", "decrement"));
}

TEST(HostBufferTest, CPU_OwnedBackingSurvivesHostBufferDestructionUntilReleased) {
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    auto retirement = std::make_shared<HostBackingTestRetirement>();
    {
        HostBuffer buffer(bytes);
        auto pin = buffer.pin();
        retirement->receipt().retain_backing(pin.impl().share_backing());
        bytes.reset();
        retirement->retire();
    }
    EXPECT_FALSE(weak.expired());
    retirement->release_confirmation();
    EXPECT_TRUE(weak.expired());
}

TEST(HostBufferTest, CPU_MoveAssignmentKeepsPreviousMappedBackingUntilReleased) {
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    auto retirement = std::make_shared<HostBackingTestRetirement>();
    {
        HostBuffer destination(bytes);
        auto pin = destination.pin();
        retirement->receipt().retain_backing(pin.impl().share_backing());
        bytes.reset();
        destination = HostBuffer(std::vector<int>{1, 2, 3});
        retirement->retire();
    }
    EXPECT_FALSE(weak.expired());
    retirement->release_confirmation();
    EXPECT_TRUE(weak.expired());
}

TEST(HostBufferTest, CPU_RepeatedMappingsRetainSameBackingAfterFinalHostPin) {
    auto bytes = std::make_shared<std::vector<std::byte>>(4096);
    std::weak_ptr<std::vector<std::byte>> weak = bytes;
    auto first = std::make_shared<HostBackingTestRetirement>();
    auto second = std::make_shared<HostBackingTestRetirement>();
    {
        HostBuffer original(bytes);
        HostBuffer copy(original);
        auto pin = original.pin();
        auto backing = pin.impl().share_backing();
        first->receipt().retain_backing(backing);
        second->receipt().retain_backing(backing);
        bytes.reset();
        first->retire();
        second->retire();
    }
    EXPECT_FALSE(weak.expired());
    first->release_confirmation();
    EXPECT_FALSE(weak.expired());
    second->release_confirmation();
    EXPECT_TRUE(weak.expired());
}

}  // namespace
}  // namespace tt::tt_metal
