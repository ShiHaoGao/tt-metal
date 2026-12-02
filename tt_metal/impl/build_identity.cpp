// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "tt-metalium/build_identity.hpp"
#include "tt_metal/impl/version.hpp"

namespace tt::tt_metal {

BuildIdentity GetBuildIdentity() noexcept {
    static constexpr BuildIdentity identity{
        .git_sha = kGitSha,
        .version = kVersionFull,
        .build_type = kBuildType,
        .git_dirty = kGitDirty,
    };
    return identity;
}

}  // namespace tt::tt_metal
