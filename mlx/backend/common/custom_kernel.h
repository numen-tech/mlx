// Copyright © 2026 Apple Inc.

#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "mlx/dtype.h"

namespace mlx::core::fast {

using TemplateArg = std::variant<int, bool, Dtype>;
using ScalarArg = std::variant<bool, int, float>;

enum class MathMode {
  Safe = 0,
  Relaxed = 1,
  Fast = 2,
};

struct CompileOptions {
  MathMode math_mode = MathMode::Safe;

  CompileOptions() = default;
  bool operator==(const CompileOptions&) const = default;

  // A simple way to make export work, needs more work when adding new options.
  using Data = int;
  CompileOptions(Data data) : math_mode(static_cast<MathMode>(data)) {}
  Data serialize() const {
    return static_cast<int>(math_mode);
  }
};

std::string template_arguments_hash(
    const std::vector<std::pair<std::string, TemplateArg>>& template_args);

// Fork (numen-tech/gemma4-qat#189, #355): a generated source and its hash,
// shared with every primitive built from it.
struct GeneratedSource {
  std::shared_ptr<const std::string> source;
  size_t hash;
};

// The key of one generated source in a kernel function's memo: the kernel
// name (the template values and the input and output types) and, in order,
// each template parameter's name, because the signature spells the names and
// the kernel name does not.
std::string generated_source_key(
    const std::string& kernel_name,
    const std::vector<std::pair<std::string, TemplateArg>>& template_args);

// One per kernel function. Fork: an entry is returned by value, so its owner
// keeps the source alive, and the memo is cleared when it holds
// max_entries (metal_kernel_max_cached_variants) sources, so a function
// called with ever new template values does not keep every source.
class GeneratedSourceCache {
 public:
  explicit GeneratedSourceCache(size_t max_entries) : max_entries_(max_entries) {}

  template <typename F>
  GeneratedSource get(const std::string& key, F&& make) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      return it->second;
    }
    auto source = make();
    auto hash = std::hash<std::string>{}(source);
    if (cache_.size() >= max_entries_) {
      cache_.clear();
    }
    return cache_
        .emplace(
            key,
            GeneratedSource{
                std::make_shared<const std::string>(std::move(source)), hash})
        .first->second;
  }

 private:
  size_t max_entries_;
  std::mutex mutex_;
  std::unordered_map<std::string, GeneratedSource> cache_;
};

} // namespace mlx::core::fast
