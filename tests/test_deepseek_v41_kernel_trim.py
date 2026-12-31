"""Per-kernel header trimming keeps only chunks the kernel source references."""

from omlx.patches.deepseek_v41.kernel_trim import trim_header

HEADER = """\
#include <metal_stdlib>

constant float LOOKUP[2] = {1.0f, 2.0f};

#define SCALE 2.0f

inline float scaled(float x) {
    return x * SCALE;
}

inline float dead_helper(float x) {
    return x * LOOKUP[0];
}

template <typename T>
inline T twice(T x) {
    return scaled(x) + scaled(x);
}

namespace lib {
inline float shared(float x) { return twice(x); }
inline float unused(float x) { return dead_helper(x); }
}
"""


def test_trim_header_keeps_only_reachable_chunks():
    source = "kernel void k(device float *out) {\n    out[0] = lib::shared(1.0f);\n}\n"
    trimmed = trim_header(HEADER, source)

    assert trimmed.startswith("#include <metal_stdlib>")
    assert "namespace lib" in trimmed
    assert "lib" in trimmed and "shared" in trimmed
    assert "twice" in trimmed
    assert "scaled" in trimmed
    assert "SCALE" in trimmed
    assert "dead_helper" not in trimmed
    assert "LOOKUP" not in trimmed
    assert "unused" not in trimmed
