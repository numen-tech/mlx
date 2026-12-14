// Copyright © 2023-2024 Apple Inc.

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <utility>

#include <fmt/format.h>

#include <TargetConditionals.h>
#if TARGET_OS_OSX
#include <IOKit/IOKitLib.h>
#endif

#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include "mlx/backend/common/utils.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/event.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

namespace std {

// Required for putting the pointer in unordered_set.
template <class T>
struct hash<NS::SharedPtr<T>> {
  size_t operator()(const NS::SharedPtr<T>& p) const {
    return std::hash<T*>{}(p.get());
  }
};

} // namespace std

namespace mlx::core::metal {

namespace {

// Statistics for counters() (metal.h), not used for synchronization.
std::atomic<uint64_t> dispatch_count{0};
std::atomic<uint64_t> commit_count{0};
std::atomic<uint64_t> sync_count{0};
std::atomic<uint64_t> wait_count{0};
std::atomic<uint64_t> barrier_count{0};
std::atomic<uint64_t> encoder_count{0};

// kernel_trace_start() / kernel_trace_stop().
// A lookup keeps the session it saw and appends only if it is still current,
// under the lock: one that straddles a stop and the next start belongs to
// neither trace. 0 is off.
std::atomic<uint64_t> kernel_trace_session{0};
uint64_t kernel_trace_last_session = 0;
std::mutex kernel_trace_mtx;
std::vector<std::string> kernel_trace_names;

constexpr const char* default_mtllib_path = METAL_PATH;

const std::string& metal_gpu_arch() {
  static std::string gpu_arch_ = []() {
    if (const char* str = std::getenv("MLX_METAL_GPU_ARCH")) {
      return str;
    } else {
      return "";
    }
  }();
  return gpu_arch_;
}

void set_compile_options(
    MTL::CompileOptions* mtl_options,
    const fast::CompileOptions& compile_options) {
  if (__builtin_available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)) {
    switch (compile_options.math_mode) {
      case fast::MathMode::Safe:
        mtl_options->setMathMode(MTL::MathModeSafe);
        break;
      case fast::MathMode::Relaxed:
        mtl_options->setMathMode(MTL::MathModeRelaxed);
        break;
      case fast::MathMode::Fast:
        mtl_options->setMathMode(MTL::MathModeFast);
        break;
      default:
        throw std::invalid_argument("[metal::Device] Invalid math mode.");
    }
    // mathFloatingPointFunctions defaults to Fast whatever the mathMode, so set
    // Precise unless fast math was requested.
    mtl_options->setMathFloatingPointFunctions(
        compile_options.math_mode == fast::MathMode::Fast
            ? MTL::MathFloatingPointFunctionsFast
            : MTL::MathFloatingPointFunctionsPrecise);
  } else {
    if (compile_options.math_mode == fast::MathMode::Relaxed) {
      throw std::runtime_error(
          "[metal::Device] Metal math mode `relaxed` requires macOS 15, "
          "iOS 18, tvOS 18, or visionOS 2.");
    }
    mtl_options->setFastMathEnabled(
        compile_options.math_mode == fast::MathMode::Fast);
  }
}

auto get_metal_version() {
  auto get_metal_version_ = []() {
    if (__builtin_available(macOS 27, iOS 27, tvOS 27, visionOS 27, *)) {
      // TODO: Use MTL::LanguageVersion4_1 after metal-cpp_27 is released.
      return static_cast<MTL::LanguageVersion>((4 << 16) + 1);
    } else if (__builtin_available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)) {
      return MTL::LanguageVersion4_0;
    } else if (__builtin_available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)) {
      return MTL::LanguageVersion3_2;
    } else {
      return MTL::LanguageVersion3_1;
    }
  };
  static auto metal_version_ = get_metal_version_();
  return metal_version_;
}

NS::SharedPtr<MTL::Device> load_device() {
  auto pool = new_scoped_memory_pool();
  auto devices = NS::TransferPtr(MTL::CopyAllDevices());
  // In headless, sandboxed, or virtualized macOS sessions CopyAllDevices()
  // returns an empty NSArray. Indexing object(0) on an empty array raises
  // an unrecoverable NSRangeException, so guard the access and fall back to
  // CreateSystemDefaultDevice (which can also return null).
  MTL::Device* first = nullptr;
  if (devices && devices->count() > 0) {
    first = static_cast<MTL::Device*>(devices->object(0));
  }
  auto device = first ? NS::RetainPtr(first)
                      : NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  if (!device) {
    throw std::runtime_error(
        "[metal::load_device] No Metal device available. This typically "
        "occurs in headless, sandboxed, or virtualized macOS sessions "
        "where the GPU is not accessible.");
  }
  return device;
}

std::pair<MTL::Library*, NS::Error*> load_library_from_path(
    MTL::Device* device,
    const char* path) {
  auto library = NS::String::string(path, NS::UTF8StringEncoding);
  NS::Error* error;
  auto lib = device->newLibrary(library, &error);

  return std::make_pair(lib, error);
}

#ifdef SWIFTPM_BUNDLE
MTL::Library* try_load_bundle(
    MTL::Device* device,
    NS::URL* url,
    const std::string& lib_name) {
  std::string bundle_path = std::string(url->fileSystemRepresentation()) + "/" +
      SWIFTPM_BUNDLE + ".bundle";
  auto bundle = NS::Bundle::alloc()->init(
      NS::String::string(bundle_path.c_str(), NS::UTF8StringEncoding));
  if (bundle != nullptr) {
    std::string resource_path =
        std::string(bundle->resourceURL()->fileSystemRepresentation()) + "/" +
        lib_name + ".metallib";
    auto [lib, error] = load_library_from_path(device, resource_path.c_str());
    if (lib) {
      return lib;
    }
  }
  return nullptr;
}

MTL::Library* try_load_framework(
    MTL::Device* device,
    NS::URL* url,
    const std::string& lib_name) {
  std::string resource_path = std::string(url->fileSystemRepresentation()) +
      "/" + lib_name + ".metallib";
  auto [lib, error] = load_library_from_path(device, resource_path.c_str());
  if (lib) {
    return lib;
  }
  return nullptr;
}
#endif

// Firstly, search for the metallib in the same path as this binary
std::pair<MTL::Library*, NS::Error*> load_colocated_library(
    MTL::Device* device,
    const std::string& relative_path) {
  auto path = current_binary_dir() / relative_path;
  if (!path.has_extension()) {
    path.replace_extension(".metallib");
  }

  return load_library_from_path(device, path.c_str());
}

std::pair<MTL::Library*, NS::Error*> load_swiftpm_library(
    MTL::Device* device,
    const std::string& lib_name) {
#ifdef SWIFTPM_BUNDLE
  MTL::Library* library =
      try_load_bundle(device, NS::Bundle::mainBundle()->bundleURL(), lib_name);
  if (library != nullptr) {
    return {library, nullptr};
  }
  auto bundles = NS::Bundle::allBundles();
  for (int i = 0, c = (int)bundles->count(); i < c; i++) {
    auto bundle = reinterpret_cast<NS::Bundle*>(bundles->object(i));
    library = try_load_bundle(device, bundle->resourceURL(), lib_name);
    if (library != nullptr) {
      return {library, nullptr};
    }
  }
  // if SWIFTPM_BUNDLE is a framework identifier, try loading from that
  auto frameworks = NS::Bundle::allFrameworks();
  for (int i = 0, c = (int)frameworks->count(); i < c; i++) {
    const auto bundle = reinterpret_cast<NS::Bundle*>(frameworks->object(i));
    const auto identifier = bundle->bundleIdentifier();
    if (identifier != nullptr &&
        !strcmp(identifier->utf8String(), SWIFTPM_BUNDLE)) {
      library = try_load_framework(device, bundle->resourceURL(), lib_name);
      if (library != nullptr) {
        return {library, nullptr};
      }
    }
  }
#endif
  return {nullptr, nullptr};
}

MTL::Library* load_default_library(MTL::Device* device) {
  // Check override path before automatic lookup
  if (!get_metallib_path().empty()) {
    auto [lib, error] =
        load_library_from_path(device, get_metallib_path().c_str());
    if (!lib) {
      throw std::runtime_error(
          fmt::format(
              "Can not load metallib from specified location \"{}\": {}.",
              get_metallib_path(),
              error->localizedDescription()->utf8String()));
    }
    return lib;
  }

  NS::Error* error[6];
  MTL::Library* lib;
  // First try the colocated mlx.metallib
  std::tie(lib, error[0]) = load_colocated_library(device, "mlx");
  if (lib) {
    return lib;
  }

  std::tie(lib, error[1]) = load_colocated_library(device, "Resources/mlx");
  if (lib) {
    return lib;
  }

#ifdef SWIFTPM_BUNDLE
  // `swift test` with the default Swift Build build system nests resource
  // bundles inside the .xctest and runs tests via the toolchain's
  // swiftpm-testing-helper, so the running binary is the toolchain helper:
  // neither Bundle.main nor Bundle.allBundles names the test bundle, and the
  // SwiftPM bundle search below cannot reach it. In that layout the metallib
  // sits at a fixed offset from the binary.
  std::tie(lib, error[5]) = load_colocated_library(
      device,
      std::string("../Resources/") + SWIFTPM_BUNDLE +
          ".bundle/Contents/Resources/default");
  if (lib) {
    return lib;
  }
#endif

  // Then try default.metallib in a SwiftPM bundle if we have one
  std::tie(lib, error[2]) = load_swiftpm_library(device, "default");
  if (lib) {
    return lib;
  }

  // Try lo load resources from Framework resources if SwiftPM wrapped as a
  // dynamic framework.
  std::tie(lib, error[3]) = load_colocated_library(device, "Resources/default");
  if (lib) {
    return lib;
  }

  // Finally try default_mtllib_path
  std::tie(lib, error[4]) = load_library_from_path(device, default_mtllib_path);
  if (!lib) {
    std::ostringstream msg;
    msg << "Failed to load the default metallib. ";
    for (int i = 0; i < 6; i++) {
      if (error[i] != nullptr) {
        msg << error[i]->localizedDescription()->utf8String() << " ";
      }
    }
    throw std::runtime_error(msg.str());
  }
  return lib;
}

MTL::Library* load_library(
    MTL::Device* device,
    const std::string& lib_name,
    const std::string& lib_path) {
  // We have been given a path that ends in metallib so try to load it
  if (lib_path.size() > 9 &&
      std::equal(lib_path.end() - 9, lib_path.end(), ".metallib")) {
    auto [lib, error] = load_library_from_path(device, lib_path.c_str());
    if (!lib) {
      std::ostringstream msg;
      msg << "Failed to load the metallib from <" << lib_path << "> with error "
          << error->localizedDescription()->utf8String();
      throw std::runtime_error(msg.str());
    }
    return lib;
  }

  // We have been given a path so try to load from lib_path / lib_name.metallib
  if (lib_path.size() > 0) {
    std::string full_path = lib_path + "/" + lib_name + ".metallib";
    auto [lib, error] = load_library_from_path(device, full_path.c_str());
    if (!lib) {
      std::ostringstream msg;
      msg << "Failed to load the metallib from <" << full_path
          << "> with error " << error->localizedDescription()->utf8String();
      throw std::runtime_error(msg.str());
    }
    return lib;
  }

  // Try to load the colocated library
  {
    auto [lib, error] = load_colocated_library(device, lib_name);
    if (lib) {
      return lib;
    }
  }

  // Try to load the library from swiftpm
  {
    auto [lib, error] = load_swiftpm_library(device, lib_name);
    if (lib) {
      return lib;
    }
  }

  std::ostringstream msg;
  msg << "Failed to load the metallib " << lib_name << ".metallib. "
      << "We attempted to load it from <" << current_binary_dir() << "/"
      << lib_name << ".metallib>";
#ifdef SWIFTPM_BUNDLE
  msg << " and from the Swift PM bundle.";
#endif
  throw std::runtime_error(msg.str());
}

} // namespace

CommandEncoder::CommandEncoder(
    Device& d,
    int index,
    ResidencySets& residency_sets)
    : device_(d), residency_sets_(residency_sets) {
  auto pool = new_scoped_memory_pool();
  queue_ = NS::TransferPtr(device_.mtl_device()->newCommandQueue());
  if (!queue_) {
    throw std::runtime_error(
        "[metal::CommandEncoder] Failed to make new command queue.");
  }
  // Sets created later are attached in commit().
  residency_sets_.attach_new_sets(queue_.get(), sets_attached_);
  debug_set_stream_queue_label(queue_.get(), index);
  buffer_ = NS::RetainPtr(queue_->commandBufferWithUnretainedReferences());
}

CommandEncoder::~CommandEncoder() {
  exiting_ = true;
  synchronize();
  auto pool = new_scoped_memory_pool();
  buffer_.reset();
  queue_.reset();
}

void CommandEncoder::set_buffer(
    const MTL::Buffer* buf,
    int idx,
    int64_t offset /* = 0 */) {
  // Record as both input and output to ensure synchronization between command
  // buffers
  all_inputs_.insert((void*)buf);
  all_outputs_.insert((void*)buf);
  get_command_encoder()->setBuffer(buf, offset, idx);
}

void CommandEncoder::set_input_array(
    const array& a,
    int idx,
    int64_t offset /* = 0 */) {
  if (all_inputs_.insert(a.buffer().ptr()).second) {
    buffer_sizes_ += a.data_size();
  }
#ifndef NDEBUG
  if (allocator::verify_graph_enabled() && a.data_shared_ptr()->is_owned()) {
    registered_data_ptrs_.push_back(a.buffer().raw_ptr());
  }
#endif

  auto r_buf = static_cast<MTL::Resource*>(const_cast<void*>(a.buffer().ptr()));
  next_inputs_.insert(r_buf);
  needs_barrier_ =
      needs_barrier_ | (prev_outputs_.find(r_buf) != prev_outputs_.end());
  auto a_buf = static_cast<const MTL::Buffer*>(a.buffer().ptr());
  get_command_encoder()->setBuffer(a_buf, a.offset() + offset, idx);
}

void CommandEncoder::set_output_array(
    array& a,
    int idx,
    int64_t offset /* = 0 */) {
  // Add barriers before adding the output to the output set
  set_input_array(a, idx, offset);
  register_output_array(a);
}

void CommandEncoder::register_output_array(const array& a) {
  all_outputs_.insert(a.buffer().ptr());
#ifndef NDEBUG
  if (allocator::verify_graph_enabled() && a.data_shared_ptr()->is_owned()) {
    registered_data_ptrs_.push_back(a.buffer().raw_ptr());
  }
#endif

  auto buf = static_cast<MTL::Resource*>(const_cast<void*>(a.buffer().ptr()));
  if (concurrent_) {
    concurrent_outputs_.insert(buf);
  } else {
    next_outputs_.insert(buf);
    needs_barrier_ =
        needs_barrier_ | (prev_inputs_.find(buf) != prev_inputs_.end());
  }
}

void CommandEncoder::add_temporary(array arr) {
  temporaries_.push_back(std::move(arr));
}

void CommandEncoder::add_temporaries(std::vector<array> arrays) {
  temporaries_.insert(
      temporaries_.end(),
      std::make_move_iterator(arrays.begin()),
      std::make_move_iterator(arrays.end()));
}

void CommandEncoder::maybeInsertBarrier() {
  if (needs_barrier_) {
    get_command_encoder()->memoryBarrier(MTL::BarrierScopeBuffers);
    barrier_count.fetch_add(1, std::memory_order_relaxed);
    needs_barrier_ = false;
    // Preserve the hash tables' buckets for reuse across barrier epochs.
    prev_inputs_.swap(next_inputs_);
    prev_outputs_.swap(next_outputs_);
  } else {
    prev_inputs_.insert(next_inputs_.begin(), next_inputs_.end());
    prev_outputs_.insert(next_outputs_.begin(), next_outputs_.end());
  }
  next_inputs_.clear();
  next_outputs_.clear();
}

void CommandEncoder::dispatch_threadgroups(
    MTL::Size grid_dims,
    MTL::Size group_dims) {
  maybeInsertBarrier();
  buffer_ops_++;
  dispatch_count.fetch_add(1, std::memory_order_relaxed);
  get_command_encoder()->dispatchThreadgroups(grid_dims, group_dims);
}

void CommandEncoder::dispatch_threads(
    MTL::Size grid_dims,
    MTL::Size group_dims) {
  maybeInsertBarrier();
  buffer_ops_++;
  dispatch_count.fetch_add(1, std::memory_order_relaxed);
  get_command_encoder()->dispatchThreads(grid_dims, group_dims);
}

void CommandEncoder::barrier() {
  get_command_encoder()->memoryBarrier(MTL::BarrierScopeBuffers);
}

void CommandEncoder::end_encoding(bool wait_in_flight) {
  // Each command encoder has a unique fence. We also store a map of
  // all previous outputs of command encoders to their corresponding fence.
  // - The command encoder records its inputs and outputs.
  // - Wait on a fence if any inputs in the encoder are outputs of a previous
  //   encoder.
  // - Update the map of outputs to include this command encoder's outputs.
  // - Always signal this command encoders fence.
  // - Add a completion handler for this command encoder that removes outputs
  //   from the map to limit the growth of the map and avoid unnecessary waits
  // - Temporaries are a special case as they do not cross command encoder
  //   boundaries. These can be removed early from the encoders inputs and
  //   outputs since they don't need synchronization.
  if (!encoder_) {
    return;
  }

  // Remove temporaries from inputs and outputs.
  for (auto& t : temporaries_) {
    all_outputs_.erase(t.buffer().ptr());
    all_inputs_.erase(t.buffer().ptr());
  }

  // Keep references to the fences we waited on and put them in the completion
  // handler so they are not prematurely released.
  std::unordered_set<NS::SharedPtr<MTL::Fence>> waiting_on;
  {
    std::lock_guard lk(outputs_mtx_);
    for (auto& in : all_inputs_) {
      if (auto it = prev_ce_outputs_.find(in); it != prev_ce_outputs_.end()) {
        // If we've already waited on a fence, don't wait on it again.
        if (waiting_on.find(it->second) == waiting_on.end()) {
          encoder_->waitForFence(it->second.get());
          waiting_on.insert(it->second);
        }
      }
    }
    // A spin wait must start after all earlier encoders, as it might block
    // earlier operations to be finished.
    // See https://github.com/ml-explore/mlx/pull/4689
    if (wait_in_flight) {
      for (auto& [_, fence] : prev_ce_outputs_) {
        if (waiting_on.insert(fence).second) {
          encoder_->waitForFence(fence.get());
        }
      }
    }
    for (auto& out : all_outputs_) {
      prev_ce_outputs_[out] = fence_;
    }
  }

  encoder_->updateFence(fence_.get());
  buffer_->addCompletedHandler([this,
                                fence = std::move(fence_),
                                temporaries = std::move(temporaries_),
                                all_outputs = std::move(all_outputs_),
                                waiting_on = std::move(waiting_on)](
                                   MTL::CommandBuffer*) mutable {
    std::lock_guard lk(outputs_mtx_);
    for (auto& o : all_outputs) {
      if (auto it = prev_ce_outputs_.find(o); it != prev_ce_outputs_.end()) {
        if (it->second == fence) {
          prev_ce_outputs_.erase(it);
        }
      }
    }
  });

  encoder_->endEncoding();
  encoder_.reset();
  needs_barrier_ = false;
  concurrent_ = false;
  prev_inputs_.clear();
  next_inputs_.clear();
  prev_outputs_.clear();
  next_outputs_.clear();
  concurrent_outputs_.clear();
  all_inputs_.clear();
#ifndef NDEBUG
  registered_data_ptrs_.clear();
#endif
}

void CommandEncoder::signal_event(Event event, uint64_t value) {
  end_encoding();
  buffer_->encodeSignalEvent(event.cast<EventImpl>().mtl_event(), value);
  signal_events_.push_back({std::move(event), value});
}

void CommandEncoder::wait_event(Event event, uint64_t value) {
  end_encoding();
  buffer_->encodeWait(event.cast<EventImpl>().mtl_event(), value);
  wait_events_.push_back(std::move(event));
}

bool CommandEncoder::needs_commit() const {
  auto [max_ops, max_mb] = device_.get_default_max_ops_mb_per_buffer();
  max_ops = env::max_ops_per_buffer(max_ops);
  max_mb = env::max_mb_per_buffer(max_mb);
  return (buffer_ops_ > max_ops) || ((buffer_sizes_ >> 20) > max_mb);
}

void CommandEncoder::commit(std::function<void()> completion) {
  // Metal locks a command buffer's residency at commit time, so attach any
  // sets created since the last commit first.
  residency_sets_.attach_new_sets(queue_.get(), sets_attached_);
  buffer_->addCompletedHandler(
      [&error_ = error_,
       wait_events = std::move(wait_events_),
       signal_events = std::move(signal_events_),
       completion = std::move(completion)](MTL::CommandBuffer* cbuf) mutable {
        if (completion) {
          completion();
        }
        // If any of the waited event has error in it, poison the encoder.
        for (auto& event : wait_events) {
          if (error_.store_if_valid(event.load_error())) {
            break;
          }
        }
        // Set error only when no error happended before, to preserve the
        // earliest error.
        bool has_error = error_.valid();
        if (!has_error && cbuf->status() == MTL::CommandBufferStatusError) {
          error_.set_message(
              std::make_shared<std::string>(fmt::format(
                  "[METAL] Command buffer execution failed: {}.",
                  cbuf->error()->localizedDescription()->utf8String())));
          has_error = true;
        }
        // Poison all the signaled events when error happened.
        if (has_error) {
          for (auto& [event, value] : signal_events) {
            event.set_error(error_);
          }
        }
        // Metal won't signal the events for us on error, manually signal them
        // to avoid infinite waiting.
        if (cbuf->status() == MTL::CommandBufferStatusError) {
          for (auto& [event, value] : signal_events) {
            event.cast<EventImpl>().signal(value);
          }
        }
      });
  buffer_->commit();
  commit_count.fetch_add(1, std::memory_order_relaxed);
  buffer_ = NS::RetainPtr(queue_->commandBufferWithUnretainedReferences());
  buffer_ops_ = 0;
  buffer_sizes_ = 0;
}

void CommandEncoder::synchronize(bool explicit_sync) {
  auto pool = new_scoped_memory_pool();
  auto cbuf = buffer_; // retained
  end_encoding();
  commit();
  if (explicit_sync) {
    sync_count.fetch_add(1, std::memory_order_relaxed);
  }
  // Encoder teardown (clear_streams(), thread exit) is not a host wait.
  if (!exiting_) {
    count_host_wait();
  }
  cbuf->waitUntilCompleted();

  if (!exiting_) {
    error_.check();
  }
}

#ifndef NDEBUG
void CommandEncoder::verify_graph(
    const char* primitive_name,
    const std::vector<array>& inputs,
    const std::vector<array>& outputs) {
  // Fork (numen-tech/gemma4-qat#1696): off unless MLX_VERIFY_GRAPH=1
  // (allocator::verify_graph_enabled). After every primitive the check
  // (ml-explore/mlx#4711) looks up each pointer the open command buffer has
  // registered and compares each of its temporaries, so a buffer of n
  // primitives costs n^2. A host that lifts the per-buffer op limit (a
  // 3,300-dispatch step in one buffer) ran 40 times slower in a build without
  // NDEBUG.
  if (exiting_ || !allocator::verify_graph_enabled()) {
    return;
  }
  if (allocator::allocator().has_invalid_memory(registered_data_ptrs_)) {
    throw std::runtime_error(
        fmt::format(
            "There are invalid memory registered when calling {}::eval_gpu, "
            "which is a bug that corrupts the graph, and usually caused by "
            "temporary arrays not registered with \"add_temporary\" method.",
            primitive_name));
  }
  for (const auto& temp : temporaries_) {
    auto pred = [&temp](auto& arr) {
      return arr.data_shared_ptr() == temp.data_shared_ptr();
    };
    if (std::find_if(inputs.begin(), inputs.end(), pred) != inputs.end()) {
      throw std::runtime_error(
          fmt::format(
              "An input of array is registered as temporary when calling "
              "{}::eval_gpu, which is a bug that corrupts the graph.",
              primitive_name));
    }
    if (std::find_if(outputs.begin(), outputs.end(), pred) != outputs.end()) {
      throw std::runtime_error(
          fmt::format(
              "A output of array is registered as temporary when calling "
              "{}::eval_gpu, which is a bug that corrupts the graph.",
              primitive_name));
    }
  }
}
#endif

MTL::ComputeCommandEncoder* CommandEncoder::get_command_encoder() {
  if (!encoder_) {
    error_.check();
    encoder_ = NS::RetainPtr(
        buffer_->computeCommandEncoder(MTL::DispatchTypeConcurrent));
    fence_ = NS::TransferPtr(device_.mtl_device()->newFence());
    encoder_count.fetch_add(1, std::memory_order_relaxed);
  }
  return encoder_.get();
}

Device::Device() : device_(load_device()), residency_sets_(device_.get()) {
  auto pool = new_scoped_memory_pool();
  default_library_ = NS::TransferPtr(load_default_library(device_.get()));
  // Apple6 (A13 / G12): SIMD-group matrix MMA is an Apple7+ feature the G12
  // backend compiler cannot lower. MLX_FORCE_GPU_FAMILY=apple6 selects the
  // route on any GPU, for tests, and also adopts the A13's architecture string
  // (applegpu_g12p, unless MLX_METAL_GPU_ARCH names another) so every
  // generation-keyed tuning choice is the one an A13 makes.
  const std::string& forced = env::force_gpu_family();
  if (!forced.empty() && forced != "apple6") {
    std::cerr << "[metal::Device] ignoring MLX_FORCE_GPU_FAMILY='" << forced
              << "' (only 'apple6' is recognized)" << std::endl;
  }
  arch_ = metal_gpu_arch();
  if (arch_.empty()) {
    arch_ = forced == "apple6"
        ? std::string("applegpu_g12p")
        : std::string(device_->architecture()->name()->utf8String());
  }
  int ag_tens = 0;
  int ag_ones = 0;
  if (arch_.size() >= 3) {
    ag_tens = arch_[arch_.size() - 3] - '0';
    ag_ones = arch_[arch_.size() - 2] - '0';
    ag_tens = (ag_tens < 10 && ag_tens >= 0) ? ag_tens : 0;
    ag_ones = (ag_ones < 10 && ag_ones >= 0) ? ag_ones : 0;
  }
  arch_gen_ = ag_tens * 10 + ag_ones;
  apple6_ = forced == "apple6" ||
      (device_->supportsFamily(MTL::GPUFamilyApple6) &&
       !device_->supportsFamily(MTL::GPUFamilyApple7));
  log_kernel_load_ = env::get_var("MLX_LOG_KERNEL_LOAD", 0) != 0;
  auto arch = arch_.back();
  switch (arch) {
    case 'p': // phone
      max_ops_per_buffer_ = 20;
      max_mb_per_buffer_ = 40;
      break;
    case 'g': // base, pro
      max_ops_per_buffer_ = 40;
      max_mb_per_buffer_ = 40;
      break;
    case 's': // max
      max_ops_per_buffer_ = 50;
      max_mb_per_buffer_ = 50;
      break;
    case 'd': // ultra
      max_ops_per_buffer_ = 50;
      max_mb_per_buffer_ = 50;
      break;
    default: // default to medium
      max_ops_per_buffer_ = 40;
      max_mb_per_buffer_ = 40;
      break;
  }
}

Device::~Device() = default;

void Device::require_mma(const std::string& what) const {
  if (apple6_) {
    throw UnsupportedGPUFamilyError(
        what +
        " needs SIMD-group matrix multiply-accumulate, which this GPU (" +
        arch_ +
        ", Apple6 / A13) cannot build; Apple7 (A14) or later is required.");
  }
}

MTL::Library* Device::get_library(
    const std::string& name,
    const std::string& path /* = "" */) {
  {
    std::shared_lock rlock(library_mtx_);
    if (auto it = library_map_.find(name); it != library_map_.end()) {
      return it->second.get();
    }
  }

  std::unique_lock wlock(library_mtx_);
  if (auto it = library_map_.find(name); it != library_map_.end()) {
    return it->second.get();
  }

  auto new_lib = load_library(device_.get(), name, path.c_str());
  library_map_.insert({name, NS::TransferPtr(new_lib)});
  return new_lib;
}

NS::SharedPtr<MTL::Library> Device::build_library_(
    const std::string& source_string,
    const fast::CompileOptions& compile_options) {
  auto pool = new_scoped_memory_pool();

  auto ns_code =
      NS::String::string(source_string.c_str(), NS::ASCIIStringEncoding);

  NS::Error* error = nullptr;
  auto options = MTL::CompileOptions::alloc()->init()->autorelease();
  set_compile_options(options, compile_options);
  options->setLanguageVersion(get_metal_version());
#ifndef NDEBUG
  if (options->languageVersion() >= MTL::LanguageVersion3_2) {
    options->setEnableLogging(true);
  }
#endif
  auto mtl_lib = NS::TransferPtr(device_->newLibrary(ns_code, options, &error));

  // Throw error if unable to compile library
  if (!mtl_lib) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to build metal library from source\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return mtl_lib;
}

NS::SharedPtr<MTL::Function> Device::get_function_(
    const std::string& name,
    MTL::Library* mtl_lib) {
  auto pool = new_scoped_memory_pool();
  // Pull kernel from library
  auto ns_name = NS::String::string(name.c_str(), NS::ASCIIStringEncoding);
  return NS::TransferPtr(mtl_lib->newFunction(ns_name));
}

NS::SharedPtr<MTL::Function> Device::get_function_(
    const std::string& name,
    const std::string& specialized_name,
    const MTLFCList& func_consts,
    MTL::Library* mtl_lib) {
  if (func_consts.empty() && (specialized_name == name)) {
    return get_function_(name, mtl_lib);
  }

  auto pool = new_scoped_memory_pool();

  // Prepare function constants
  auto mtl_func_consts =
      MTL::FunctionConstantValues::alloc()->init()->autorelease();

  for (auto [value, type, index] : func_consts) {
    mtl_func_consts->setConstantValue(value, type, index);
  }

  // Prepare function desc
  auto desc = MTL::FunctionDescriptor::functionDescriptor();
  desc->setName(NS::String::string(name.c_str(), NS::ASCIIStringEncoding));
  desc->setSpecializedName(
      NS::String::string(specialized_name.c_str(), NS::ASCIIStringEncoding));
  desc->setConstantValues(mtl_func_consts);

  // Pull kernel from library
  NS::Error* error = nullptr;
  auto mtl_function = NS::TransferPtr(mtl_lib->newFunction(desc, &error));

  // Throw error if unable to build metal function
  if (!mtl_function) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load function " << name << "\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return mtl_function;
}

NS::SharedPtr<MTL::ComputePipelineState> Device::get_kernel_(
    const std::string& name,
    const MTL::Function* mtl_function) {
  // Compile kernel to compute pipeline
  NS::Error* error = nullptr;
  NS::SharedPtr<MTL::ComputePipelineState> kernel;

  if (mtl_function) {
    kernel =
        NS::TransferPtr(device_->newComputePipelineState(mtl_function, &error));
  }

  // Throw error if unable to compile metal function
  if (!mtl_function || !kernel) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load kernel " << name << "\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    // On an Apple6 GPU a failed pipeline is almost always the backend compiler
    // refusing an MMA instruction; report it as the typed error.
    if (apple6_) {
      throw UnsupportedGPUFamilyError(msg.str());
    }
    throw std::runtime_error(msg.str());
  }

  return kernel;
}

NS::SharedPtr<MTL::ComputePipelineState> Device::get_kernel_(
    const std::string& name,
    const MTL::Function* mtl_function,
    const MTL::LinkedFunctions* linked_functions) {
  // Check inputs
  if (!linked_functions) {
    return get_kernel_(name, mtl_function);
  }

  if (!mtl_function) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load kernel " << name << "\n";
    throw std::runtime_error(msg.str());
  }

  auto pool = new_scoped_memory_pool();

  // Prepare compute pipeline state descriptor
  auto desc = MTL::ComputePipelineDescriptor::alloc()->init()->autorelease();
  desc->setComputeFunction(mtl_function);
  desc->setLinkedFunctions(linked_functions);

  // Compile kernel to compute pipeline
  NS::Error* error = nullptr;
  auto kernel = NS::TransferPtr(device_->newComputePipelineState(
      desc, MTL::PipelineOptionNone, nullptr, &error));

  // Throw error if unable to compile metal function
  if (!kernel) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load kernel " << name << "\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    if (apple6_) {
      throw UnsupportedGPUFamilyError(msg.str());
    }
    throw std::runtime_error(msg.str());
  }

  return kernel;
}

MTL::Library* Device::get_library(
    const std::string& name,
    const fast::CompileOptions& compile_options,
    const std::function<std::string(void)>& builder) {
  {
    std::shared_lock rlock(library_mtx_);
    if (auto it = library_map_.find(name); it != library_map_.end()) {
      return it->second.get();
    }
  }

  std::unique_lock wlock(library_mtx_);
  if (auto it = library_map_.find(name); it != library_map_.end()) {
    return it->second.get();
  }

  if (!config::get("MLX_METAL_RUNTIME_COMPILE", 1)) {
    throw std::runtime_error(
        "[metal::Device] Library " + name +
        " is not loaded and runtime compilation is disabled.");
  }

  auto mtl_lib = build_library_(builder(), compile_options);
  library_map_.insert({name, mtl_lib});
  return mtl_lib.get();
}

void Device::clear_library(const std::string& name) {
  std::unique_lock wlock(library_mtx_);
  if (auto it = library_map_.find(name); it != library_map_.end()) {
    library_kernels_.erase(it->second.get());
    library_map_.erase(it);
  }
}

NS::SharedPtr<MTL::LinkedFunctions> Device::get_linked_functions_(
    const std::vector<MTL::Function*>& funcs) {
  if (funcs.empty()) {
    return nullptr;
  }

  auto pool = new_scoped_memory_pool();
  auto lfuncs = NS::TransferPtr(MTL::LinkedFunctions::linkedFunctions());
  NS::Array* funcs_arr = NS::Array::array(
      reinterpret_cast<const NS::Object* const*>(funcs.data()), funcs.size());
  lfuncs->setPrivateFunctions(funcs_arr);
  return lfuncs;
}

MTL::ComputePipelineState* Device::get_kernel_(
    const std::string& base_name,
    MTL::Library* mtl_lib,
    const std::string& hash_name,
    const MTLFCList& func_consts /* = {} */,
    const std::vector<MTL::Function*>& linked_functions /* = {} */) {
  // Single writer allowed
  std::unique_lock wlock(kernel_mtx_);

  // Try loading again to avoid loading twice
  auto& kernel_map_ = library_kernels_[mtl_lib];
  if (auto it = kernel_map_.find(hash_name); it != kernel_map_.end()) {
    return it->second.get();
  }

  if (log_kernel_load_) {
    std::cerr << "[mlx:kernel-load] " << hash_name
              << (is_mma_kernel_name(base_name) ? " mma=1" : " mma=0")
              << std::endl;
  }
  // The dispatch code routes around MMA kernels on Apple6; this is the
  // backstop that keeps one it missed away from the backend compiler.
  if (apple6_ && is_mma_kernel_name(base_name)) {
    require_mma("Metal kernel " + hash_name);
  }

  auto pool = new_scoped_memory_pool();

  // Pull kernel from library
  auto mtl_function = get_function_(base_name, hash_name, func_consts, mtl_lib);

  // Compile kernel to compute pipeline
  auto mtl_linked_funcs = get_linked_functions_(linked_functions);
  auto kernel =
      get_kernel_(hash_name, mtl_function.get(), mtl_linked_funcs.get());

  // Add kernel to cache
  kernel_map_.insert({hash_name, kernel});

  return kernel.get();
}

MTL::ComputePipelineState* Device::get_kernel(
    const std::string& base_name,
    MTL::Library* mtl_lib,
    const std::string& hash_name /* = "" */,
    const MTLFCList& func_consts /* = {} */,
    const std::vector<MTL::Function*>& linked_functions /* = {} */) {
  const auto& kname = hash_name.empty() ? base_name : hash_name;
  if (auto session = kernel_trace_session.load(std::memory_order_relaxed)) {
    std::lock_guard<std::mutex> lock(kernel_trace_mtx);
    if (session == kernel_trace_session.load(std::memory_order_relaxed)) {
      kernel_trace_names.push_back(kname);
    }
  }
  {
    // Multiple readers allowed
    std::shared_lock lock(kernel_mtx_);

    // Look for cached kernel
    auto library_it = library_kernels_.find(mtl_lib);
    if (library_it != library_kernels_.end()) {
      auto kernel_it = library_it->second.find(kname);
      if (kernel_it != library_it->second.end()) {
        return kernel_it->second.get();
      }
    }
  }
  return get_kernel_(base_name, mtl_lib, kname, func_consts, linked_functions);
}

MTL::ComputePipelineState* Device::get_kernel(
    const std::string& base_name,
    const std::string& hash_name /*  = "" */,
    const MTLFCList& func_consts /*  = {} */,
    const std::vector<MTL::Function*>& linked_functions /*  = {} */) {
  return get_kernel(
      base_name,
      default_library_.get(),
      hash_name,
      func_consts,
      linked_functions);
}

Device& device(mlx::core::Device) {
  // Leak singleton device intentionally, to avoid cases where a compute kernel
  // returns and tries to access the object after it has been freed by the main
  // thread teardown.
  static Device* metal_device = new Device;
  return *metal_device;
}

CommandEncoder& get_command_encoder(Stream s) {
  auto& encoders = get_command_encoders();
  auto it = encoders.find(s.index);
  if (it == encoders.end()) {
    auto& global_encoders = get_global_command_encoders();
    it = global_encoders.find(s.index);
    if (it == global_encoders.end()) {
      throw std::runtime_error(
          fmt::format(
              "There is no Stream(gpu, {}) in current thread.", s.index));
    }
  }
  return it->second;
}

std::unordered_map<int, CommandEncoder>& get_command_encoders() {
  if (is_main_thread()) {
    static auto* encoders = new std::unordered_map<int, CommandEncoder>();
    return *encoders;
  } else {
    static thread_local std::unordered_map<int, CommandEncoder> encoders;
    return encoders;
  }
}

std::unordered_map<int, CommandEncoder>& get_global_command_encoders() {
  static std::unordered_map<int, CommandEncoder> encoders;
  return encoders;
}

NS::SharedPtr<NS::AutoreleasePool> new_scoped_memory_pool() {
  return NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
}

bool nax_gate(
    bool os_supports_nax,
    int architecture_gen,
    bool disabled,
    int forced /* = -1 */) {
  if (!os_supports_nax || disabled || forced == 0) {
    return false;
  }
  // NAX GEMM and qmm_t kernels gave wrong results on gen 17 (M5-class) in July,
  // so a gen 17 part needs an explicit MLX_METAL_NAX=1, which the caller gives
  // only to a part it has verified. Nothing below gen 17 has the hardware.
  return architecture_gen >= (forced == 1 ? 17 : 18);
}

void kernel_trace_start() {
  std::lock_guard<std::mutex> lock(kernel_trace_mtx);
  kernel_trace_names.clear();
  kernel_trace_session.store(
      ++kernel_trace_last_session, std::memory_order_relaxed);
}

std::vector<std::string> kernel_trace_stop() {
  std::lock_guard<std::mutex> lock(kernel_trace_mtx);
  kernel_trace_session.store(0, std::memory_order_relaxed);
  return std::exchange(kernel_trace_names, {});
}

bool is_nax_available() {
#ifdef MLX_METAL_NO_NAX
  return false;
#else
  auto _check_nax = []() {
    bool os_supports_nax = false;
    if (__builtin_available(
            macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *)) {
      os_supports_nax = true;
    }
    auto& d = metal::device(mlx::core::Device::gpu);
    // All NAX dispatch sites use this function, so MLX_DISABLE_NAX=1 and
    // MLX_METAL_NAX move every NAX route at once (numen-tech/gemma4-qat#1085,
    // #312).
    return nax_gate(
        os_supports_nax,
        d.get_architecture_gen(),
        env::disable_nax(),
        env::metal_nax());
  };
  static bool is_nax_available_ = _check_nax();
  return is_nax_available_;
#endif
}

void count_host_wait() {
  wait_count.fetch_add(1, std::memory_order_relaxed);
}

Counters counters() {
  return {
      dispatch_count.load(std::memory_order_relaxed),
      commit_count.load(std::memory_order_relaxed),
      sync_count.load(std::memory_order_relaxed),
      wait_count.load(std::memory_order_relaxed) +
          scheduler::scheduler().gpu_waits(),
      barrier_count.load(std::memory_order_relaxed),
      encoder_count.load(std::memory_order_relaxed)};
}

void reset() {
  dispatch_count.store(0, std::memory_order_relaxed);
  commit_count.store(0, std::memory_order_relaxed);
  sync_count.store(0, std::memory_order_relaxed);
  wait_count.store(0, std::memory_order_relaxed);
  barrier_count.store(0, std::memory_order_relaxed);
  encoder_count.store(0, std::memory_order_relaxed);
  scheduler::scheduler().reset_gpu_waits();
}

int gpu_core_count() {
  static int count = []() {
    int count = 0;
#if TARGET_OS_OSX
    io_iterator_t it;
    if (IOServiceGetMatchingServices(
            kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) !=
        KERN_SUCCESS) {
      return count;
    }
    while (io_object_t entry = IOIteratorNext(it)) {
      CFTypeRef prop = IORegistryEntryCreateCFProperty(
          entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (prop) {
        if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
          CFNumberGetValue(
              static_cast<CFNumberRef>(prop), kCFNumberIntType, &count);
        }
        CFRelease(prop);
      }
      IOObjectRelease(entry);
      if (count > 0) {
        break;
      }
    }
    IOObjectRelease(it);
#endif // TARGET_OS_OSX
    return count;
  }();
  return count;
}

} // namespace mlx::core::metal
