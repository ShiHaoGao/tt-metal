// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <unistd.h>

#include "llrt/rtoptions.hpp"

namespace {
namespace fs = std::filesystem;

class ScopedEnvironment {
public:
    ScopedEnvironment(const char* key, std::optional<std::string> value) : key_(key) {
        if (const char* previous = std::getenv(key)) {
            previous_ = previous;
        }
        if (value) {
            setenv(key, value->c_str(), 1);
        } else {
            unsetenv(key);
        }
    }
    ~ScopedEnvironment() {
        if (previous_) {
            setenv(key_, previous_->c_str(), 1);
        } else {
            unsetenv(key_);
        }
    }

private:
    const char* key_;
    std::optional<std::string> previous_;
};

class RuntimeResourcePathsTest : public ::testing::Test {
protected:
    fs::path root;
    void SetUp() override {
        root =
            fs::temp_directory_path() / ("tt-runtime-paths-" + std::to_string(getpid()) + "-" +
                                         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "asset root/tt_metal");
    }
    void TearDown() override { fs::remove_all(root); }
};

TEST_F(RuntimeResourcePathsTest, CPU_ExplicitGeneratedRootIsIndependentOfAssetRoot) {
    const auto assets = root / "asset root";
    const auto generated = root / "binary resources with spaces";
    ScopedEnvironment asset_env("TT_METAL_RUNTIME_ROOT", assets.string());
    ScopedEnvironment generated_env("TT_METAL_GENERATED_RUNTIME_ROOT", generated.string());
    tt::llrt::RunTimeOptions options;
    const tt::llrt::RuntimeResourcePaths& paths = options.get_runtime_resource_paths();
    EXPECT_EQ(paths.assets, fs::weakly_canonical(assets));
    EXPECT_EQ(paths.generated, fs::weakly_canonical(generated));
    EXPECT_NE(paths.generated, paths.assets / "runtime");
    EXPECT_EQ(fs::weakly_canonical(options.get_root_dir()), paths.assets);
}

TEST_F(RuntimeResourcePathsTest, CPU_AnIndependentAssetRootOwnsItsInstalledRuntimeProjection) {
    const auto assets = root / "asset root";
    ScopedEnvironment asset_env("TT_METAL_RUNTIME_ROOT", assets.string());
    ScopedEnvironment generated_env("TT_METAL_GENERATED_RUNTIME_ROOT", std::nullopt);
    tt::llrt::RunTimeOptions options;
    EXPECT_EQ(options.get_runtime_resource_paths().assets, fs::weakly_canonical(assets));
    EXPECT_EQ(options.get_runtime_resource_paths().generated, fs::weakly_canonical(assets) / "runtime");
}

TEST_F(RuntimeResourcePathsTest, CPU_AnEmptyExplicitGeneratedRootIsRejected) {
    ScopedEnvironment asset_env("TT_METAL_RUNTIME_ROOT", (root / "asset root").string());
    ScopedEnvironment generated_env("TT_METAL_GENERATED_RUNTIME_ROOT", std::string{});
    EXPECT_ANY_THROW(tt::llrt::RunTimeOptions{});
}

TEST_F(RuntimeResourcePathsTest, CPU_RelativeGeneratedOverrideHasAnExplicitAbsoluteProjection) {
    ScopedEnvironment asset_env("TT_METAL_RUNTIME_ROOT", (root / "asset root").string());
    const fs::path relative = "relative binary resources";
    ScopedEnvironment generated_env("TT_METAL_GENERATED_RUNTIME_ROOT", relative.string());
    tt::llrt::RunTimeOptions options;
    EXPECT_EQ(options.get_runtime_resource_paths().generated, fs::weakly_canonical(fs::absolute(relative)));
}

TEST_F(RuntimeResourcePathsTest, CPU_ExplicitBuildIgnoresEnvironmentRootsCacheAndProfiler) {
    const auto assets = root / "asset root";
    const auto generated = root / "explicit binary resources";
    const auto cache = root / "explicit cache";
    ScopedEnvironment asset_env("TT_METAL_RUNTIME_ROOT", "/not/the/explicit/assets");
    ScopedEnvironment generated_env("TT_METAL_GENERATED_RUNTIME_ROOT", std::string{});
    ScopedEnvironment cache_env("TT_METAL_CACHE", "/not/the/explicit/cache");
    ScopedEnvironment profiler_env("TT_METAL_DEVICE_PROFILER", "1");
    ScopedEnvironment logs_env("TT_METAL_LOGS_PATH", "/not/the/explicit/logs");
    tt::llrt::RunTimeOptions options{tt::llrt::RunTimeOptions::ExplicitBuildOptions{
        .root_dir = assets.string(),
        .cache_dir = cache.string(),
        .profiler_mode = tt::tt_metal::DeviceProfilerMode::Disabled,
        .generated_root = generated}};
    EXPECT_EQ(options.get_runtime_resource_paths().assets, fs::weakly_canonical(assets));
    EXPECT_EQ(options.get_runtime_resource_paths().generated, fs::weakly_canonical(generated));
    EXPECT_EQ(fs::weakly_canonical(options.get_cache_dir()), fs::weakly_canonical(cache));
    EXPECT_EQ(fs::weakly_canonical(options.get_logs_dir()), fs::weakly_canonical(cache));
    EXPECT_FALSE(options.get_profiler_enabled());
    EXPECT_NO_THROW(options.validate_device_profiler_mode(tt::tt_metal::DeviceProfilerMode::Disabled));
}

TEST_F(RuntimeResourcePathsTest, CPU_ExplicitBuildDefaultGeneratedRootIgnoresEnvironment) {
    const auto assets = root / "asset root";
    ScopedEnvironment generated_env("TT_METAL_GENERATED_RUNTIME_ROOT", "/not/the/explicit/generated");
    tt::llrt::RunTimeOptions options{tt::llrt::RunTimeOptions::ExplicitBuildOptions{.root_dir = assets.string()}};
    EXPECT_EQ(options.get_runtime_resource_paths().assets, fs::weakly_canonical(assets));
    EXPECT_EQ(options.get_runtime_resource_paths().generated, fs::weakly_canonical(assets) / "runtime");
}

TEST_F(RuntimeResourcePathsTest, CPU_ExplicitBuildRejectsEmptyOrRelativeGeneratedRoot) {
    for (const auto& generated : {fs::path{}, fs::path{"relative generated"}}) {
        SCOPED_TRACE(generated.string());
        EXPECT_ANY_THROW((tt::llrt::RunTimeOptions{tt::llrt::RunTimeOptions::ExplicitBuildOptions{
            .root_dir = (root / "asset root").string(), .generated_root = generated}}));
    }
}

TEST_F(RuntimeResourcePathsTest, CPU_ExplicitBuildRejectsRelativeAssetAndCacheRoots) {
    EXPECT_ANY_THROW((tt::llrt::RunTimeOptions{tt::llrt::RunTimeOptions::ExplicitBuildOptions{.root_dir = "."}}));
    EXPECT_ANY_THROW((tt::llrt::RunTimeOptions{tt::llrt::RunTimeOptions::ExplicitBuildOptions{
        .root_dir = (root / "asset root").string(), .cache_dir = "relative cache"}}));
}
}  // namespace
