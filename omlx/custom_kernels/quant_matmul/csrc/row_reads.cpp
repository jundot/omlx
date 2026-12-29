// SPDX-License-Identifier: Apache-2.0
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/primitives.h"

namespace nb = nanobind;
namespace mx = mlx::core;

namespace omlx::row_reads {
namespace {

constexpr size_t kWorkers = 4;

struct Table {
  int fd;
  std::vector<int64_t> offsets;
  size_t bytes;

  Table(int file, std::vector<int64_t> offsets, size_t bytes)
      : fd(::dup(file)), offsets(std::move(offsets)), bytes(bytes) {
    if (fd < 0) {
      throw std::runtime_error("[read_rows] The file is closed.");
    }
  }
  ~Table() {
    ::close(fd);
  }
  Table(const Table&) = delete;

  void advise(size_t row) const {
    radvisory range{offsets[row], static_cast<int>(bytes)};
    ::fcntl(fd, F_RDADVISE, &range);
  }
  bool read(size_t row, char* rows) const {
    for (size_t got = 0; got < bytes;) {
      const auto n = ::pread(fd, rows + row * bytes + got, bytes - got, offsets[row] + got);
      if (n > 0) {
        got += n;
      } else if (n == 0 || errno != EINTR) {
        return false;
      }
    }
    return true;
  }
};

class ReadRows : public mx::Primitive {
 public:
  ReadRows(mx::Stream stream, std::vector<std::shared_ptr<Table>> tables)
      : Primitive(stream), tables_(std::move(tables)) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>& outputs) override {
    std::vector<std::shared_ptr<mx::array::Data>> kept;
    std::vector<char*> to;
    for (auto& out : outputs) {
      out.set_data(mx::allocator::malloc(out.nbytes()));
      kept.push_back(out.data_shared_ptr());
      to.push_back(out.data<char>());
    }
    // mlx: a CPU task does not keep its outputs alive once the caller drops them.
    mx::cpu::get_command_encoder(stream()).dispatch([tables = tables_, kept, to]() {
      const auto* t = &tables;
      const auto* rows = &to;
      std::atomic<bool> failed{false};
      auto* bad = &failed;
      dispatch_apply(
          kWorkers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t worker) {
            for (const auto& table : *t) {
              for (size_t row = worker; row < table->offsets.size(); row += kWorkers) {
                table->advise(row);
              }
            }
            for (size_t i = 0; i < t->size(); ++i) {
              for (size_t row = worker; row < (*t)[i]->offsets.size(); row += kWorkers) {
                if (!(*t)[i]->read(row, (*rows)[i])) {
                  bad->store(true);
                }
              }
            }
          });
      if (failed) {
        throw std::runtime_error("[read_rows] Cannot read the n-gram table's file.");
      }
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("[read_rows] Only runs on a CPU stream.");
  }
  const char* name() const override {
    return "ReadRows";
  }

 private:
  std::vector<std::shared_ptr<Table>> tables_;
};

}

void register_bindings(nb::module_& m) {
  m.def(
      "read_rows",
      [](std::vector<std::tuple<int, std::vector<int64_t>, int>> parts) {
        std::vector<mx::Shape> shapes;
        std::vector<std::shared_ptr<Table>> tables;
        for (auto& [fd, offsets, row_bytes] : parts) {
          shapes.push_back({static_cast<int>(offsets.size()), row_bytes});
          tables.push_back(std::make_shared<Table>(fd, std::move(offsets), row_bytes));
        }
        const std::vector<mx::Dtype> dtypes(shapes.size(), mx::uint8);
        const auto stream = mx::default_stream(mx::Device::cpu);
        return mx::array::make_arrays(
            shapes, dtypes, std::make_shared<ReadRows>(stream, std::move(tables)), {});
      },
      nb::arg("parts"),
      "Lazy uint8 rows [len(offsets), row_bytes] for each part (fd, offsets, row_bytes), all "
      "read in parallel when they are evaluated.");
}

}
