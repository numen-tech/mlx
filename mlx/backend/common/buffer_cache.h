// Copyright © 2025 Apple Inc.

#pragma once

#include <algorithm>
#include <cassert>
#include <functional>
#include <map>
#include <vector>

namespace mlx::core {

template <typename T>
class BufferCache {
 public:
  BufferCache(
      size_t page_size,
      std::function<size_t(T*)> get_size,
      std::function<void(T*)> free)
      : page_size_(page_size),
        get_size_(std::move(get_size)),
        free_(std::move(free)) {}

  ~BufferCache() {
    clear();
  }

  BufferCache(const BufferCache&) = delete;
  BufferCache& operator=(const BufferCache&) = delete;

  T* reuse_from_cache(size_t size) {
    // Find the closest buffer in pool.
    auto it = buffer_pool_.lower_bound(size);
    if (it == buffer_pool_.end() ||
        it->first >= std::min(2 * size, size + 2 * page_size_)) {
      return nullptr;
    }

    // Collect from the cache.
    BufferHolder* bh = it->second;
    T* buf = bh->buf;
    pool_size_ -= it->first;

    // Remove from record. The holder and the map node are kept for the next
    // recycle_to_cache(), so that a buffer going out of and back into the
    // cache allocates and frees nothing.
    unlink(bh);
    if (spare_.size() < max_spare_) {
      spare_.push_back({buffer_pool_.extract(it), bh});
    } else {
      buffer_pool_.erase(it);
      delete bh;
    }
    return buf;
  }

  void recycle_to_cache(T* buf) {
    assert(buf);
    recycle_to_cache(buf, get_size_(buf));
  }

  // The same, for a caller that already has the buffer's size.
  void recycle_to_cache(T* buf, size_t size) {
    assert(buf);
    // Add to cache.
    pool_size_ += size;
    if (!spare_.empty()) {
      auto [node, bh] = std::move(spare_.back());
      spare_.pop_back();
      bh->prev = nullptr;
      bh->next = nullptr;
      bh->buf = buf;
      add_at_head(bh);
      node.key() = size;
      node.mapped() = bh;
      buffer_pool_.insert(std::move(node));
    } else {
      BufferHolder* bh = new BufferHolder(buf);
      add_at_head(bh);
      buffer_pool_.emplace(size, bh);
    }
  }

  int release_cached_buffers(size_t min_bytes_to_free) {
    if (min_bytes_to_free >= 0.9 * pool_size_) {
      return clear();
    } else {
      int n_release = 0;
      size_t total_bytes_freed = 0;

      while (tail_ && (total_bytes_freed < min_bytes_to_free)) {
        // Release buffer.
        size_t size = get_size_(tail_->buf);
        total_bytes_freed += size;
        free_(tail_->buf);
        n_release++;

        // Remove from record.
        auto its = buffer_pool_.equal_range(size);
        auto it = std::find_if(its.first, its.second, [this](const auto& el) {
          return el.second == tail_;
        });
        assert(it != buffer_pool_.end());
        buffer_pool_.erase(it);
        BufferHolder* released = tail_;
        unlink(released);
        delete released;
      }

      pool_size_ -= total_bytes_freed;
      return n_release;
    }
  }

  int clear() {
    int n_release = 0;
    for (auto& [size, holder] : buffer_pool_) {
      free_(holder->buf);
      n_release++;
      delete holder;
    }
    buffer_pool_.clear();
    pool_size_ = 0;
    head_ = nullptr;
    tail_ = nullptr;
    for (auto& [node, holder] : spare_) {
      delete holder;
    }
    spare_.clear();
    return n_release;
  }

  size_t cache_size() const {
    return pool_size_;
  }

  size_t page_size() const {
    return page_size_;
  }

 private:
  struct BufferHolder {
   public:
    explicit BufferHolder(T* buf_) : buf(buf_) {}

    BufferHolder* prev{nullptr};
    BufferHolder* next{nullptr};
    T* buf;
  };

  void add_at_head(BufferHolder* to_add) {
    if (!head_) {
      head_ = to_add;
      tail_ = to_add;
    } else {
      head_->prev = to_add;
      to_add->next = head_;
      head_ = to_add;
    }
  }

  // Takes the holder out of the list; the caller keeps or deletes it.
  void unlink(BufferHolder* to_remove) {
    if (to_remove->prev && to_remove->next) { // if middle
      to_remove->prev->next = to_remove->next;
      to_remove->next->prev = to_remove->prev;
    } else if (to_remove->prev && to_remove == tail_) { // if tail
      tail_ = to_remove->prev;
      tail_->next = nullptr;
    } else if (to_remove == head_ && to_remove->next) { // if head
      head_ = to_remove->next;
      head_->prev = nullptr;
    } else if (to_remove == head_ && to_remove == tail_) { // if only element
      head_ = nullptr;
      tail_ = nullptr;
    }
  }

  using BufferPool = std::multimap<size_t, BufferHolder*>;
  struct Spare {
    typename BufferPool::node_type node;
    BufferHolder* holder;
  };

  BufferPool buffer_pool_;
  BufferHolder* head_{nullptr};
  BufferHolder* tail_{nullptr};
  size_t pool_size_{0};
  // Map nodes and holders of buffers that left the cache, for the next ones
  // that enter it.
  std::vector<Spare> spare_;
  static constexpr size_t max_spare_ = 1024;

  const size_t page_size_;
  std::function<size_t(T*)> get_size_;
  std::function<void(T*)> free_;
};

} // namespace mlx::core
