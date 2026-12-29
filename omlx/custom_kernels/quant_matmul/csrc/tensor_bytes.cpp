// SPDX-License-Identifier: Apache-2.0
#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <mlx/array.h>
#include <mlx/ops.h>
#include <mlx/transforms.h>

namespace nb = nanobind;
namespace mx = mlx::core;

namespace omlx::tensor_bytes {
namespace {

constexpr size_t kMinCpuChunkBytes = 32;
constexpr size_t kParallelThresholdBytes = 2 << 20;
constexpr size_t kMaxCopyWorkers = 4;
constexpr size_t kMaxOuterDims = 16;

struct CopyPlan {
  const char* src = nullptr;
  char* dst = nullptr;
  size_t chunk_bytes = 0;
  std::vector<size_t> outer_shape;
  std::vector<size_t> outer_byte_strides;
};

size_t checked_nbytes(const mx::array& arr) {
  size_t elems = 1;
  for (size_t d = 0; d < arr.ndim(); ++d) {
    const int dim = arr.shape(static_cast<int>(d));
    if (dim < 0) {
      throw std::invalid_argument("Negative tensor dimension");
    }
    if (__builtin_mul_overflow(elems, static_cast<size_t>(dim), &elems)) {
      throw std::overflow_error("Tensor element count overflows size_t");
    }
  }
  size_t nbytes = 0;
  if (__builtin_mul_overflow(elems, arr.itemsize(), &nbytes) ||
      nbytes > static_cast<size_t>(PY_SSIZE_T_MAX) ||
      nbytes != arr.nbytes()) {
    throw std::overflow_error("Tensor byte length overflows Py_ssize_t");
  }
  return nbytes;
}

void verify_contiguous_bounds(const mx::array& arr, size_t nbytes) {
  if (nbytes == 0) {
    return;
  }
  if (arr.offset() < 0) {
    throw std::out_of_range("Negative buffer offset on contiguous tensor");
  }
  size_t end_byte = 0;
  if (__builtin_add_overflow(
          static_cast<size_t>(arr.offset()), nbytes, &end_byte) ||
      end_byte > arr.buffer_size()) {
    throw std::out_of_range("Tensor view exceeds backing buffer");
  }
}

bool build_strided_plan(const mx::array& arr, size_t nbytes, CopyPlan& plan) {
  if (arr.flags().row_contiguous) {
    verify_contiguous_bounds(arr, nbytes);
    plan.chunk_bytes = nbytes;
    return true;
  }
  if (arr.offset() < 0) {
    return false;
  }

  std::vector<size_t> dims;
  std::vector<size_t> elem_strides;
  dims.reserve(arr.ndim());
  elem_strides.reserve(arr.ndim());
  for (size_t d = 0; d < arr.ndim(); ++d) {
    const int len = arr.shape(static_cast<int>(d));
    if (len <= 1) {
      continue;
    }
    const int64_t st = arr.strides(static_cast<int>(d));
    if (st < 0) {
      return false;
    }
    dims.push_back(static_cast<size_t>(len));
    elem_strides.push_back(static_cast<size_t>(st));
  }

  const size_t itemsize = arr.itemsize();
  const size_t base_offset = static_cast<size_t>(arr.offset());
  const size_t buf_size = arr.buffer_size();
  size_t max_elem_span = 0;
  for (size_t i = 0; i < dims.size(); ++i) {
    size_t axis_max = 0;
    if (__builtin_mul_overflow(dims[i] - 1, elem_strides[i], &axis_max) ||
        __builtin_add_overflow(max_elem_span, axis_max, &max_elem_span)) {
      throw std::out_of_range("Tensor stride span overflows size_t");
    }
  }
  size_t max_byte_span = 0;
  size_t end_byte = 0;
  if (__builtin_mul_overflow(max_elem_span, itemsize, &max_byte_span) ||
      __builtin_add_overflow(base_offset, max_byte_span, &end_byte) ||
      __builtin_add_overflow(end_byte, itemsize, &end_byte) ||
      end_byte > buf_size) {
    throw std::out_of_range("Tensor view exceeds backing buffer");
  }

  if (dims.empty()) {
    plan.chunk_bytes = nbytes;
    return true;
  }
  if (elem_strides.back() != 1) {
    return false;
  }

  size_t chunk_elems = dims.back();
  size_t m = dims.size() - 1;
  while (m > 0 && elem_strides[m - 1] == chunk_elems) {
    if (__builtin_mul_overflow(chunk_elems, dims[m - 1], &chunk_elems)) {
      return false;
    }
    --m;
  }

  size_t chunk_bytes = 0;
  if (__builtin_mul_overflow(chunk_elems, itemsize, &chunk_bytes) ||
      chunk_bytes < kMinCpuChunkBytes) {
    return false;
  }

  if (m == 0) {
    plan.chunk_bytes = chunk_bytes;
    return chunk_bytes == nbytes;
  }

  std::vector<size_t> outer_shape;
  std::vector<size_t> outer_byte_strides;
  outer_shape.reserve(m);
  outer_byte_strides.reserve(m);
  for (size_t i = 0; i < m; ++i) {
    size_t byte_stride = 0;
    if (__builtin_mul_overflow(elem_strides[i], itemsize, &byte_stride)) {
      return false;
    }
    outer_shape.push_back(dims[i]);
    outer_byte_strides.push_back(byte_stride);
  }
  while (outer_shape.size() >= 2) {
    const size_t k = outer_shape.size();
    size_t expected = 0;
    if (__builtin_mul_overflow(
            outer_shape[k - 1], outer_byte_strides[k - 1], &expected) ||
        outer_byte_strides[k - 2] != expected) {
      break;
    }
    size_t merged_len = 0;
    if (__builtin_mul_overflow(
            outer_shape[k - 2], outer_shape[k - 1], &merged_len)) {
      break;
    }
    outer_shape[k - 2] = merged_len;
    outer_byte_strides[k - 2] = outer_byte_strides[k - 1];
    outer_shape.pop_back();
    outer_byte_strides.pop_back();
  }

  if (outer_shape.size() > kMaxOuterDims) {
    return false;
  }

  size_t total_written = chunk_bytes;
  for (size_t len : outer_shape) {
    if (__builtin_mul_overflow(total_written, len, &total_written)) {
      return false;
    }
  }
  if (total_written != nbytes) {
    return false;
  }

  plan.chunk_bytes = chunk_bytes;
  plan.outer_shape = std::move(outer_shape);
  plan.outer_byte_strides = std::move(outer_byte_strides);
  return true;
}

void execute_copy_plan(const CopyPlan& plan) noexcept {
  const size_t m = plan.outer_shape.size();
  if (m == 0) {
    std::memcpy(plan.dst, plan.src, plan.chunk_bytes);
    return;
  }
  if (m == 1) {
    const size_t n0 = plan.outer_shape[0];
    const size_t s0 = plan.outer_byte_strides[0];
    const char* src = plan.src;
    char* dst = plan.dst;
    for (size_t i = 0; i < n0; ++i) {
      std::memcpy(dst, src, plan.chunk_bytes);
      src += s0;
      dst += plan.chunk_bytes;
    }
    return;
  }

  size_t idx[kMaxOuterDims] = {};
  const char* src = plan.src;
  char* dst = plan.dst;
  for (;;) {
    std::memcpy(dst, src, plan.chunk_bytes);
    dst += plan.chunk_bytes;
    ptrdiff_t d = static_cast<ptrdiff_t>(m) - 1;
    while (d >= 0) {
      const size_t dim = static_cast<size_t>(d);
      ++idx[dim];
      src += plan.outer_byte_strides[dim];
      if (idx[dim] < plan.outer_shape[dim]) {
        break;
      }
      src -= plan.outer_shape[dim] * plan.outer_byte_strides[dim];
      idx[dim] = 0;
      --d;
    }
    if (d < 0) {
      break;
    }
  }
}

nb::list extract_tensors_bytes(std::vector<mx::array> arrays) {
  if (arrays.empty()) {
    return nb::list();
  }

  std::vector<size_t> nbytes_list(arrays.size());
  for (size_t i = 0; i < arrays.size(); ++i) {
    nbytes_list[i] = checked_nbytes(arrays[i]);
  }

  std::vector<mx::array> ready;
  std::vector<CopyPlan> plans(arrays.size());
  ready.reserve(arrays.size());
  {
    nb::gil_scoped_release nogil;
    mx::eval(arrays);
    std::vector<mx::array> contig_eval;
    std::vector<size_t> contig_indices;
    for (size_t i = 0; i < arrays.size(); ++i) {
      const auto& arr = arrays[i];
      if (nbytes_list[i] == 0) {
        ready.push_back(arr);
        continue;
      }
      if (build_strided_plan(arr, nbytes_list[i], plans[i])) {
        ready.push_back(arr);
      } else {
        auto c = mx::contiguous(arr);
        contig_eval.push_back(c);
        contig_indices.push_back(i);
        ready.push_back(std::move(c));
      }
    }
    if (!contig_eval.empty()) {
      mx::eval(std::move(contig_eval));
      for (size_t idx : contig_indices) {
        verify_contiguous_bounds(ready[idx], nbytes_list[idx]);
        plans[idx] = CopyPlan{};
        plans[idx].chunk_bytes = nbytes_list[idx];
      }
    }
  }

  nb::list out;
  size_t total_bytes = 0;
  for (size_t i = 0; i < ready.size(); ++i) {
    const size_t nbytes = nbytes_list[i];
    PyObject* py_bytes =
        PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(nbytes));
    if (!py_bytes) {
      throw nb::python_error();
    }
    out.append(nb::steal<nb::object>(py_bytes));
    if (nbytes > 0) {
      plans[i].src = ready[i].data<char>();
      plans[i].dst = PyBytes_AS_STRING(py_bytes);
      if (__builtin_add_overflow(total_bytes, nbytes, &total_bytes)) {
        total_bytes = kParallelThresholdBytes;
      }
    }
  }

  {
    nb::gil_scoped_release nogil;
    if (total_bytes >= kParallelThresholdBytes && plans.size() >= 2) {
      const size_t workers = std::min(kMaxCopyWorkers, plans.size());
      const CopyPlan* plan_ptr = plans.data();
      const size_t plan_count = plans.size();
      std::atomic<size_t> next_idx{0};
      auto* cursor = &next_idx;
      dispatch_apply(
          workers,
          dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
          ^(size_t) {
            for (;;) {
              const size_t i = cursor->fetch_add(1, std::memory_order_relaxed);
              if (i >= plan_count) {
                break;
              }
              if (plan_ptr[i].chunk_bytes > 0) {
                execute_copy_plan(plan_ptr[i]);
              }
            }
          });
    } else {
      for (const auto& plan : plans) {
        if (plan.chunk_bytes > 0) {
          execute_copy_plan(plan);
        }
      }
    }
    ready.clear();
    arrays.clear();
  }
  return out;
}

}  // namespace

void register_bindings(nb::module_& m) {
  m.def("extract_tensors_bytes", &extract_tensors_bytes, nb::arg("arrays"));
}

}  // namespace omlx::tensor_bytes
