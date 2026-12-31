// SPDX-License-Identifier: Apache-2.0
#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cstring>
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

constexpr size_t kMinChunkBytes = 32;
constexpr size_t kParallelThresholdBytes = 2 << 20;
constexpr size_t kMaxCopyWorkers = 4;

struct CopyPlan {
  const char* src = nullptr;
  char* dst = nullptr;
  size_t chunk_bytes = 0;
  std::vector<int64_t> shape;
  std::vector<int64_t> byte_strides;
};

bool plan_copy(const mx::array& arr, CopyPlan& plan) {
  if (arr.size() == 0 || arr.flags().row_contiguous) {
    plan.chunk_bytes = arr.nbytes();
    return true;
  }
  const int64_t itemsize = arr.itemsize();
  int outer = arr.ndim();
  int64_t chunk = 1;
  while (outer > 0 && (arr.shape(outer - 1) == 1 || arr.strides(outer - 1) == chunk)) {
    chunk *= arr.shape(--outer);
  }
  plan.chunk_bytes = chunk * itemsize;
  if (plan.chunk_bytes < kMinChunkBytes) {
    return false;
  }
  for (int axis = 0; axis < outer; ++axis) {
    plan.shape.push_back(arr.shape(axis));
    plan.byte_strides.push_back(arr.strides(axis) * itemsize);
  }
  return true;
}

char* copy_axis(const CopyPlan& plan, size_t axis, const char* src, char* dst) {
  if (axis == plan.shape.size()) {
    std::memcpy(dst, src, plan.chunk_bytes);
    return dst + plan.chunk_bytes;
  }
  for (int64_t i = 0; i < plan.shape[axis]; ++i) {
    dst = copy_axis(plan, axis + 1, src + i * plan.byte_strides[axis], dst);
  }
  return dst;
}

nb::list extract_tensors_bytes(std::vector<mx::array> arrays) {
  std::vector<CopyPlan> plans(arrays.size());
  {
    nb::gil_scoped_release nogil;
    mx::eval(arrays);
    std::vector<mx::array> packed;
    for (size_t i = 0; i < arrays.size(); ++i) {
      if (!plan_copy(arrays[i], plans[i])) {
        arrays[i] = mx::contiguous(arrays[i]);
        plans[i].chunk_bytes = arrays[i].nbytes();
        packed.push_back(arrays[i]);
      }
    }
    mx::eval(packed);
  }

  nb::list out;
  size_t total_bytes = 0;
  for (size_t i = 0; i < arrays.size(); ++i) {
    const size_t nbytes = arrays[i].nbytes();
    nb::object raw = nb::steal(PyBytes_FromStringAndSize(nullptr, nbytes));
    if (!raw.is_valid()) {
      throw nb::python_error();
    }
    plans[i].src = arrays[i].data<char>();
    plans[i].dst = PyBytes_AS_STRING(raw.ptr());
    total_bytes += nbytes;
    out.append(raw);
  }

  {
    nb::gil_scoped_release nogil;
    const size_t workers =
        total_bytes < kParallelThresholdBytes ? 1 : std::min(kMaxCopyWorkers, plans.size());
    const auto* todo = &plans;
    std::atomic<size_t> next{0};
    auto* cursor = &next;
    dispatch_apply(
        workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t) {
          for (size_t i = (*cursor)++; i < todo->size(); i = (*cursor)++) {
            const auto& plan = (*todo)[i];
            copy_axis(plan, 0, plan.src, plan.dst);
          }
        });
  }
  return out;
}

}

void register_bindings(nb::module_& m) {
  m.def("extract_tensors_bytes", &extract_tensors_bytes, nb::arg("arrays"));
}

}
