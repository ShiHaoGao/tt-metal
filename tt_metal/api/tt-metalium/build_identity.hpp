// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string_view>

namespace tt::tt_metal {

struct BuildIdentity {
    std::string_view git_sha;
    std::string_view version;
    std::string_view build_type;
    bool git_dirty;
};

BuildIdentity GetBuildIdentity() noexcept;

}  // namespace tt::tt_metal
