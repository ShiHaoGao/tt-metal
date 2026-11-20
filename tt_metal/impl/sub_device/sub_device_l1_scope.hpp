// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/sub_device_types.hpp>

namespace tt::tt_metal {
class AllocatorImpl;
class IDevice;
class SubDeviceManager;

// Internal capability for exactly one manager/subdevice/physical generation.
// No late lookup through a raw manager or a reopened Device is permitted.
class SubDeviceL1Scope final {
    struct State;

public:
    class Lease final {
        struct State;

    public:
        Lease(Lease&&) noexcept;
        Lease& operator=(Lease&&) noexcept;
        ~Lease() noexcept;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        AllocatorImpl& allocator() const;
        IDevice& device() const;
        SubDeviceManagerId manager_id() const;
        SubDeviceId sub_device_id() const;
        const CoreRangeSet& cores() const;

    private:
        friend class SubDeviceL1Scope;
        friend class AllocatorImpl;
        explicit Lease(std::unique_ptr<State> state) noexcept;
        void reset() noexcept;
        std::unique_ptr<State> state_;
    };

    Lease acquire() const;
    bool same_generation(const SubDeviceL1Scope& other) const noexcept { return state_ == other.state_; }

private:
    friend class SubDeviceManager;
    friend class AllocatorImpl;
    static SubDeviceL1Scope create(
        AllocatorImpl& allocator, IDevice& physical, SubDeviceManagerId manager,
        SubDeviceId subdevice, const CoreRangeSet& cores);
    explicit SubDeviceL1Scope(std::shared_ptr<State> state);
    void set_active(bool active) const noexcept;
    void withdraw() const noexcept;
    std::shared_ptr<State> state_;
};
}  // namespace tt::tt_metal
