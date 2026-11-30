// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <vector>
#include <tt-metalium/pre_go_zero_spec.hpp>
#include "hostdev/worker_stream_state_contract.h"

namespace tt::tt_metal {

// Fwd declares
struct ProgramDescriptor;
class CircularBuffer;
class Program;

namespace detail {
class ProgramImpl;
}  // namespace detail

using ProgramId = std::uint64_t;

class Program {
public:
    Program();

    // Alternative "ProgramDescriptor" API, created for TTNN generic op
    explicit Program(const ProgramDescriptor& descriptor);

    // Internal: construct from an already-built ProgramImpl.
    explicit Program(std::shared_ptr<detail::ProgramImpl> impl);

    ~Program() noexcept;

    Program(const Program& other) = delete;
    Program& operator=(const Program& other) = delete;

    Program(Program&& other) noexcept;
    Program& operator=(Program&& other) noexcept;

    //////////////////////////////
    // ID related functions:
    // These are often used in tracing and testing.
    //////////////////////////////

    void set_runtime_id(ProgramId id);
    ProgramId get_runtime_id() const;
    // One enqueue's explicit invocation identity; zero disables qualified timing.
    void set_dispatch_timing_occurrence(uint64_t occurrence);
    uint64_t get_dispatch_timing_occurrence() const;

    // Set before compilation or kernel-group projection. This is an explicit
    // worker-state contract, independent of kernel source/body mode. Program
    // ownership requires an admitted firmware provider and exclusive lifetime.
    void set_worker_stream_state_owner(tt::worker_stream_state::Owner owner);
    tt::worker_stream_state::Owner get_worker_stream_state_owner() const;

    void set_pre_go_zero_spec(PreGoZeroSpec spec);
    const PreGoZeroSpec& pre_go_zero_spec() const;

    //////////////////////////////
    // Buffer related functions:
    //////////////////////////////

    // Used in ops.
    std::vector<std::shared_ptr<CircularBuffer>> circular_buffers() const;

    // debug/test/internal usage.
    detail::ProgramImpl& impl() { return *internal_; }
    const detail::ProgramImpl& impl() const { return *internal_; }

private:
    // The internal ProgramImpl may outlive the Program object if it's in-use by a command queue.
    std::shared_ptr<detail::ProgramImpl> internal_;
};

// Only Used in op_profiler, we might want to expose this via a tooling interface instead of through here.
class IDevice;
namespace detail {
struct KernelMeta;
// Collects the meta data of kernels in a program, and the metadata of the binaries within the kernel if device is non-null
// Note: device is nullable
[[deprecated(
    "Use experimental::collect_kernel_meta from <tt-metalium/experimental/op_profiler_support.hpp> instead. This "
    "overload will be removed after 2026-11-14.")]]
std::vector<detail::KernelMeta> collect_kernel_meta(const Program& program, IDevice* device);
}; //namespace detail

}  // namespace tt::tt_metal
