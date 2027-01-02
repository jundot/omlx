// SPDX-License-Identifier: Apache-2.0
// Bounded expert read buffers; only owner threads allocate or hand off to MLX.
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <mlx/array.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/primitives.h>
#include <dispatch/dispatch.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

namespace nb = nanobind;
namespace mx = mlx::core;

namespace omlx::moe_staging {
namespace {

using mx::array;
using mx::Shape;

struct Slab {
  int fd;
  off_t offset;
  size_t size;
  char* address;
  int error = 0;

  static void load(void* context, size_t i) {
    auto& s = static_cast<Slab*>(context)[i];
    for (size_t done = 0; done < s.size;) {
      auto n = ::pread(s.fd, s.address + done, s.size - done, s.offset + done);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        s.error = n < 0 ? errno : EIO;
        return;
      }
      done += n;
    }
  }
};

struct RouteReads {
  std::vector<array> inputs;
  std::vector<Slab> layout;
  std::vector<int> experts, positions, free;
  std::vector<float> scores;
  std::vector<uint8_t> hot;
  std::vector<float> slow_bias;
  float decay;
  int hits = 0, misses = 0, error = 0;
  bool invalid_routes = false;

  void read(const int* ids, int* slots, size_t n) {
    // Invariant: a failed read leaves every slot in bounds for the queued GPU gathers.
    std::fill_n(slots, n, 0);
    std::vector<bool> protected_ids(scores.size());
    std::vector<int> missing;
    for (size_t i = 0; i < n; ++i) {
      int e = ids[i];
      if (e < 0 || size_t(e) >= scores.size()) {
        invalid_routes = true;
        return;
      }
      scores[e] += 1;
      if (protected_ids[e]) continue;
      protected_ids[e] = true;
      if (positions[e] < 0) missing.push_back(e);
      else ++hits;
    }
    if (hits + missing.size() > experts.size()) {
      invalid_routes = true;
      return;
    }
    if (decay != 1) {
      for (auto& score : scores) score *= decay;
    }

    std::vector<uint8_t> is_hot = hot;
    std::vector<Slab> reads;
    reads.reserve(missing.size() * layout.size());
    for (int e : missing) {
      int slot;
      if (!free.empty()) {
        slot = free.back();
        free.pop_back();
      } else {
        slot = -1;
        if (!is_hot.empty()) {
          for (size_t s = 0; s < experts.size(); ++s) {
            int old = experts[s];
            if (!protected_ids[old] && !is_hot[s] &&
                (slot < 0 || scores[old] < scores[experts[slot]]))
              slot = s;
          }
        }
        if (slot < 0) {
          auto eviction_score = [&](int id) {
            return slow_bias.empty() ? scores[id] : scores[id] + slow_bias[id];
          };
          for (size_t s = 0; s < experts.size(); ++s) {
            int old = experts[s];
            if (!protected_ids[old] &&
                (slot < 0 || eviction_score(old) < eviction_score(experts[slot])))
              slot = s;
          }
        }
        positions[experts[slot]] = -1;
      }
      if (!is_hot.empty()) is_hot[slot] = 0;
      experts[slot] = e;
      positions[e] = slot;
      for (const auto& p : layout)
        reads.push_back({p.fd, p.offset + off_t(e * p.size), p.size,
                         p.address + slot * p.size});
    }
    if (!reads.empty()) {
      dispatch_apply_f(reads.size(),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       reads.data(), Slab::load);
      for (const auto& s : reads) {
        if (!s.error) continue;
        error = s.error;
        for (int e : missing) {
          experts[positions[e]] = -1;
          free.push_back(positions[e]);
          positions[e] = -1;
        }
        return;
      }
    }
    misses = missing.size();
    for (size_t i = 0; i < n; ++i) slots[i] = positions[ids[i]];
  }
};

struct LoadRoutes : mx::Primitive {
  std::shared_ptr<RouteReads> reads;

  explicit LoadRoutes(std::shared_ptr<RouteReads> r)
      : Primitive(mx::default_stream(mx::Device::cpu)), reads(std::move(r)) {}

  void eval_gpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Expert reads require the CPU stream");
  }

  void eval_cpu(const std::vector<array>& in, std::vector<array>& out) override {
    if (!in[0].flags().row_contiguous)
      throw std::invalid_argument("Non-contiguous expert indices");
    auto& slots = out[0];
    slots.set_data(mx::allocator::malloc(slots.nbytes()));
    mx::cpu::get_command_encoder(stream()).dispatch(
        [r = reads, ids = in[0].data<int>(), dst = slots.data<int>(),
         n = slots.size()] { r->read(ids, dst, n); });
  }

  DEFINE_NAME(LoadRoutes)
  DEFINE_INPUT_OUTPUT_SHAPE()
};

nb::object load_routes(const array& indices, const nb::list& tables,
                       const std::vector<std::tuple<int, off_t, size_t>>& plans,
                       std::vector<int> experts, std::vector<int> free,
                       const nb::bytes& scores, float decay,
                       const nb::bytes& hot, const nb::bytes& slow_bias) {
  const size_t count = scores.size() / sizeof(float);
  const size_t hot_size = hot.is_valid() ? hot.size() : 0;
  const size_t slow_size = slow_bias.is_valid() ? slow_bias.size() : 0;
  if ((indices.dtype() != mx::uint32 && indices.dtype() != mx::int32) ||
      experts.empty() || !count ||
      scores.size() % sizeof(float) || count > std::numeric_limits<int>::max() ||
      plans.empty() || plans.size() != nb::len(tables) ||
      (hot_size && hot_size != experts.size()) ||
      (slow_size && slow_size != scores.size()))
    throw std::invalid_argument("Invalid expert read layout");
  auto r = std::make_shared<RouteReads>();
  r->positions.resize(count, -1);
  for (size_t i = 0; i < experts.size(); ++i) {
    int e = experts[i];
    if (e == -1) continue;
    if (r->positions.at(e) != -1)
      throw std::invalid_argument("Duplicate resident expert");
    r->positions[e] = i;
  }
  for (int s : free) {
    if (experts.at(s) != -1) throw std::invalid_argument("Invalid free slot");
    experts[s] = -2;
  }
  for (auto& e : experts) {
    if (e == -1) throw std::invalid_argument("Untracked free slot");
    if (e == -2) e = -1;
  }
  r->inputs.push_back(indices);
  for (size_t i = 0; i < plans.size(); ++i) {
    const auto& t = nb::cast<const array&>(tables[i]);
    // mlx: is_donatable() turns false once r->inputs holds the table.
    if (!t.is_available() || !t.is_donatable() || !t.flags().row_contiguous)
      return nb::none();
    auto [fd, offset, bytes] = plans[i];
    if (!t.ndim() || t.shape(0) != experts.size() || !bytes ||
        t.nbytes() / experts.size() != bytes || offset < 0 ||
        bytes > (std::numeric_limits<off_t>::max() - offset) / count)
      throw std::invalid_argument("Invalid expert slab");
    r->inputs.push_back(t);
    r->layout.push_back({fd, offset, bytes, r->inputs.back().data<char>()});
  }
  r->decay = decay;
  r->scores.resize(count);
  std::memcpy(r->scores.data(), scores.c_str(), scores.size());
  if (hot_size) {
    r->hot.resize(hot_size);
    std::memcpy(r->hot.data(), hot.c_str(), hot_size);
  }
  if (slow_size) {
    r->slow_bias.resize(count);
    std::memcpy(r->slow_bias.data(), slow_bias.c_str(), slow_size);
  }
  r->experts = std::move(experts);
  r->free = std::move(free);
  array slots(indices.shape(), mx::int32, std::make_shared<LoadRoutes>(r), r->inputs);
  auto result = nb::cpp_function([slots, r]() -> nb::object {
    if (!slots.is_available())
      throw std::logic_error("Expert reads are still pending");
    r->inputs.clear();
    if (r->invalid_routes) return nb::none();
    nb::object update = nb::none();
    if (r->misses || r->error) {
      nb::dict assigned;
      for (size_t s = 0; s < r->experts.size(); ++s) {
        int e = r->experts[s];
        if (e >= 0) assigned[nb::int_(e)] = nb::int_(s);
      }
      array map(r->positions.begin(), Shape{int(r->positions.size())}, mx::int32);
      update = nb::make_tuple(r->free, r->experts, assigned, map);
    }
    return nb::make_tuple(
        nb::bytes(r->scores.data(), r->scores.size() * sizeof(float)),
        r->hits, r->misses, update, r->error);
  });
  return nb::make_tuple(slots, result);
}

struct Slot {
  mx::allocator::Buffer buffer;
  void* address;
  size_t size;
  bool busy = false;
};
struct State {
  std::mutex mutex;
  std::vector<Slot> slots;
  size_t reads = 0, fallbacks = 0, high_water = 0, busy = 0;
  std::thread::id owner = std::this_thread::get_id();
  ~State() {
    for (auto& slot : slots) mx::allocator::allocator().free(slot.buffer);
  }
  void release(size_t index) {
    std::lock_guard<std::mutex> lock(mutex);
    slots[index].busy = false;
    --busy;
  }
  void check_owner() const {
    if (std::this_thread::get_id() != owner)
      throw std::runtime_error("MLX handoff must run on the pool owner");
  }
};
struct Lease : std::enable_shared_from_this<Lease> {
  std::shared_ptr<State> state;
  size_t index;
  Lease(std::shared_ptr<State> state, size_t index)
      : state(std::move(state)), index(index) {}
  ~Lease() { state->release(index); }
};
struct Pool {
  std::shared_ptr<State> state = std::make_shared<State>();
  explicit Pool(const std::vector<size_t>& sizes) {
    state->slots.reserve(sizes.size());
    for (auto size : sizes) {
      if (!size) throw std::invalid_argument("Zero-size staging buffer");
      auto buffer = mx::allocator::allocator().malloc(size);
      // Resolve Metal contents only on owner; workers use this raw address.
      state->slots.push_back({buffer, buffer.raw_ptr(), size});
    }
  }
  std::shared_ptr<Lease> read(int fd, int64_t offset, size_t size) {
    std::shared_ptr<Lease> lease;
    {
      std::lock_guard<std::mutex> lock(state->mutex);
      for (size_t i = 0; i < state->slots.size(); ++i) {
        auto& slot = state->slots[i];
        if (slot.size != size || slot.busy) continue;
        // Construct before marking busy so allocation failure changes no state.
        lease = std::make_shared<Lease>(state, i);
        slot.busy = true;
        state->high_water = std::max(state->high_water, ++state->busy);
        ++state->reads;
        break;
      }
      if (!lease) { ++state->fallbacks; return nullptr; }
    }
    // Match CPython os.pread: retry positive partial reads and EINTR unless
    // the Python signal handler raises; fail at EOF and propagate other errno.
    size_t got = 0;
    while (got < size) {
      auto address = static_cast<char*>(state->slots[lease->index].address);
      auto n = ::pread(fd, address + got, size - got, offset + got);
      if (n < 0) {
        auto error = errno;
        nb::gil_scoped_acquire gil;
        if (error == EINTR) {
          if (PyErr_CheckSignals() < 0) throw nb::python_error();
          continue;
        }
        errno = error;
        PyErr_SetFromErrno(PyExc_OSError);
        throw nb::python_error();
      }
      if (!n) {
        std::ostringstream message;
        message << "short read of " << size << " bytes at " << offset;
        nb::gil_scoped_acquire gil;
        PyErr_SetString(PyExc_OSError, message.str().c_str());
        throw nb::python_error();
      }
      got += n;
    }
    return lease;
  }
};

} // namespace

void register_bindings(nb::module_& parent) {
  auto m = parent.def_submodule("moe_staging", "Bounded expert read buffers");
  m.def("load_routes", &load_routes,
        nb::arg("indices"), nb::arg("tables"), nb::arg("plans"),
        nb::arg("experts"), nb::arg("free"), nb::arg("scores"),
        nb::arg("decay"), nb::arg("hot") = nb::bytes("", 0),
        nb::arg("slow_bias") = nb::bytes("", 0));
  nb::class_<Lease>(m, "Lease");
  nb::class_<Pool>(m, "Pool")
      .def(nb::init<const std::vector<size_t>&>())
      .def("read", &Pool::read, nb::call_guard<nb::gil_scoped_release>())
      .def("stats", [](const Pool& p) {
        nb::dict out;
        std::lock_guard<std::mutex> lock(p.state->mutex);
        out["reads"] = p.state->reads; out["fallbacks"] = p.state->fallbacks;
        out["busy"] = p.state->busy; out["high_water"] = p.state->high_water;
        size_t logical = 0, allocated = 0;
        for (auto& slot : p.state->slots) {
          logical += slot.size;
          allocated += mx::allocator::allocator().size(slot.buffer);
        }
        out["logical_bytes"] = logical; out["allocated_bytes"] = allocated;
        return out;
      });
  m.def("to_array", [](Lease& borrowed,
                       const std::vector<int>& shape, mx::Dtype dtype) {
    // A Python->shared_ptr caster can install a GIL-taking py_deleter.
    // Recover the ORIGINAL C++ control block; completion must never need GIL.
    auto lease = borrowed.shared_from_this();
    lease->state->check_owner();
    size_t count = 1;
    for (auto dim : shape) {
      if (dim <= 0 || count > SIZE_MAX / static_cast<size_t>(dim))
        throw std::invalid_argument("Invalid staging shape");
      count *= dim;
    }
    if (count > SIZE_MAX / mx::size_of(dtype) ||
        count * mx::size_of(dtype) != lease->state->slots[lease->index].size)
      throw std::invalid_argument("Staging shape/dtype byte length mismatch");
    auto buffer = lease->state->slots[lease->index].buffer;
    // MLX's lazy graph and Metal completion handlers retain shared Data.
    // No reuse on Python-wrapper death, install return, or async_eval return.
    return mx::array(
        mx::allocator::Data(buffer, [lease = std::move(lease)](mx::allocator::Buffer) {}),
        mx::Shape(shape.begin(), shape.end()), dtype);
  });
}

} // namespace omlx::moe_staging

