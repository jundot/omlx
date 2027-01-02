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


def test_trim_header_names_templated_struct_after_its_class_parameter():
    header = """\
struct BaseFrag {
    float f;
};

template <typename T, short kCols, class Frag_ = BaseFrag>
struct Tile {
    using frag_type = Frag_;
    frag_type frags[kCols];
};

inline void unused() {}
"""
    source = "kernel void k(device float *out) {\n    Tile<float, 2> tile;\n}\n"
    trimmed = trim_header(header, source)

    assert "struct BaseFrag" in trimmed
    assert "struct Tile" in trimmed
    assert "class Frag_ = BaseFrag" in trimmed
    assert "frag_type" in trimmed


def test_trim_header_names_function_templates_after_their_class_parameter():
    header = """\
struct BaseFrag {};

template <class Frag = BaseFrag>
inline float templated(float x) {
    return x;
}

inline float unused(float x) {
    return x * 2.0f;
}
"""
    source = "kernel void k(device float *out) {\n    out[0] = templated(1.0f);\n}\n"
    trimmed = trim_header(header, source)

    assert "struct BaseFrag" in trimmed
    assert "inline float templated(float x)" in trimmed
    assert "unused" not in trimmed
