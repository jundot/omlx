"""Boundary snapshot merges must never stand later state in for a non-sliceable layer.

A boundary snapshot leaves sliceable (KV) layers, and the sliceable members of
member-filtered CacheList layers, as empty placeholders; the store fills them
from the full extracted cache and slices them back to the boundary. Recurrent
state (ArraysCache: SSM / GDN conv + recurrent) and rotating windows cannot be
sliced, so filling their placeholder from the full cache would store the
END-of-sequence state under the boundary's token key.
"""
from unittest.mock import MagicMock

from omlx.scheduler import Scheduler

KV, ARRAYS = "KVCache", "ArraysCache"


class _T:
    """Stand-in tensor: the per-member plan only reads ``.shape``."""

    def __init__(self, tag, ndim=4):
        self.tag, self.shape = tag, (1,) * ndim

    def __repr__(self):
        return self.tag


def _layer(class_name, state, **extra):
    return {"class_name": class_name, "state": state, "meta_state": (), **extra}


def _cachelist(state, names=(KV, ARRAYS)):
    return {"class_name": "CacheList", "state": state, "meta_state": (list(names),)}


merge = Scheduler._merge_boundary_with_full_cache


# --- whole-layer placeholders ----------------------------------------------

def test_kv_placeholder_is_filled_from_full_cache():
    boundary = [_layer(KV, ()), _layer(ARRAYS, ("conv@b", "ssm@b"))]
    full = [_layer(KV, ("k", "v")), _layer(ARRAYS, ("conv@end", "ssm@end"))]
    merged = merge(boundary, full)
    assert merged[0] is full[0]
    assert merged[1]["state"] == ("conv@b", "ssm@b")


def test_nonsliceable_placeholder_refuses_end_state():
    boundary = [_layer(KV, ()), _layer(ARRAYS, ())]
    full = [_layer(KV, ("k", "v")), _layer(ARRAYS, ("conv@end", "ssm@end"))]
    assert merge(boundary, full) is None


def test_placeholder_with_blank_source_is_refused():
    assert merge([_layer(KV, ())], [_layer(KV, ())]) is None


def test_mismatched_lengths_store_only_a_complete_snapshot():
    complete = [_layer(ARRAYS, ("conv@b", "ssm@b"))]
    assert merge(complete, []) is complete
    assert merge([_layer(KV, ())], []) is None


def test_rotating_family_is_never_sliceable():
    for name in ("RotatingKVCache", "BatchRotatingKVCache"):
        assert not Scheduler._is_sliceable_extracted_layer(_layer(name, ("k", "v")))
        assert merge([_layer(name, ())], [_layer(name, ("k@end", "v@end"))]) is None


def test_sliceable_types_still_accepted():
    for name in ("QuantizedKVCache", "TurboQuantKVCache", "BatchKVCache"):
        full = [_layer(name, ("k", "v"))]
        assert merge([_layer(name, ())], full)[0] is full[0], name
    by_cache_type = {"cache_type": KV, "state": ("k", "v"), "meta_state": ()}
    assert merge([{"cache_type": KV, "state": (), "meta_state": ()}], [by_cache_type])[0] is by_cache_type


# --- member-filtered CacheList layers ----------------------------------------

def test_cachelist_kv_member_refilled_recurrent_member_kept():
    boundary = [_cachelist([(), ("conv@b", "ssm@b")])]
    full = [_cachelist([(_T("k@end"), _T("v@end")), ("conv@end", "ssm@end")])]
    merged = merge(boundary, full)
    assert merged[0]["state"][0] == full[0]["state"][0]
    assert merged[0]["state"][1] == ("conv@b", "ssm@b")


def test_cachelist_empty_recurrent_member_is_refused():
    # Uninitialized ArraysCache member round-tripped through the SSD store as ().
    boundary = [_cachelist([(), ()])]
    full = [_cachelist([(_T("k@end"), _T("v@end")), ("conv@end", "ssm@end")])]
    assert merge(boundary, full) is None


def test_live_refill_uses_the_same_member_rule():
    boundary = [_cachelist([(), ()])]
    live = [_cachelist([(_T("k@end"), _T("v@end")), ("conv@end", "ssm@end")])]
    assert Scheduler._refill_blanked_cachelist_members(boundary, live) is None
    boundary_ok = [_cachelist([(), ("conv@b", "ssm@b")])]
    out = Scheduler._refill_blanked_cachelist_members(boundary_ok, live)
    assert out[0]["state"][1] == ("conv@b", "ssm@b")


# --- callers -----------------------------------------------------------------

def _store_path_scheduler(boundary_cache, full_cache, boundary_tokens):
    sched = Scheduler.__new__(Scheduler)
    sched._extract_cache_states = MagicMock(return_value=(full_cache, None))
    sched._detect_boundary_snapshot_need = MagicMock(return_value=True)
    sched._get_boundary_store_override = MagicMock(
        return_value=(boundary_tokens, boundary_cache, None, None)
    )
    sched._collect_arrays_from_extracted_cache = MagicMock(return_value=[])
    return sched


def test_store_path_never_writes_end_state_under_boundary_key():
    """Reproduces the defect through _prepare_live_cache_store.

    12 tokens have run (prompt + output); the boundary is at 8 and its
    recurrent layer arrived as a placeholder. Before the fix the store
    returned tokens[:8] paired with the recurrent state from token 12.
    """
    tokens = list(range(12))
    boundary = [_layer(KV, ()), _layer(ARRAYS, ())]
    full = [_layer(KV, ("k@12", "v@12")), _layer(ARRAYS, ("conv@12", "ssm@12"))]
    sched = _store_path_scheduler(boundary, full, tokens[:8])
    result = sched._prepare_live_cache_store("req", raw_cache=[object()], tokens=tokens)
    if result is not None:
        stored_tokens, stored_cache, _, _ = result
        assert not (
            stored_tokens == tokens[:8]
            and stored_cache[1]["state"] == ("conv@12", "ssm@12")
        ), "END-of-sequence recurrent state stored under the boundary key"
    assert result is None


def test_transformers_engine_boundary_data_skips_rejected_merge():
    from omlx.engine.transformers_llm import _PrefixCache

    pc = _PrefixCache.__new__(_PrefixCache)
    pc.snapshots = MagicMock()
    pc.snapshots.load.return_value = None
    pc.ssd = None
    full = [_layer(KV, ("k@12", "v@12")), _layer(ARRAYS, ("conv@12", "ssm@12"))]

    rejected = {8: [_layer(KV, ()), _layer(ARRAYS, ())]}
    assert pc._boundary_data("req", rejected, 8, True, [], full) is None

    ok = {8: [_layer(KV, ()), _layer(ARRAYS, ("conv@8", "ssm@8"))]}
    data, provider = pc._boundary_data("req", ok, 8, True, [], full)
    assert data[1]["state"] == ("conv@8", "ssm@8") and provider is not None


# --- second review: sources must actually hold data -----------------------

def test_kv_only_cachelist_placeholder_filled_from_populated_source():
    full = [_cachelist([(_T("k"), _T("v"))], names=(KV,))]
    assert merge([_layer("CacheList", (), meta_state=((KV,),))], full)[0] is full[0]


def test_kv_only_cachelist_source_with_blank_member_is_refused():
    blank_source = [_cachelist([()], names=(KV,))]
    assert merge([_layer("CacheList", (), meta_state=((KV,),))], blank_source) is None


def test_member_refill_refuses_uninitialized_kv_source():
    boundary = [_cachelist([(), ("conv@b", "ssm@b")])]
    uninit = [_cachelist([(None, None), ("conv@end", "ssm@end")])]
    assert merge(boundary, uninit) is None
    assert Scheduler._refill_blanked_cachelist_members(boundary, uninit) is None


def test_whole_layer_refill_refuses_uninitialized_kv_source():
    assert merge([_layer(KV, ())], [_layer(KV, (None, None))]) is None


# --- third review --------------------------------------------------------------

def test_optional_trailing_none_is_still_populated():
    # MiniMaxM3KVCache without its index serializes as (keys, values, None).
    full = [_layer("MiniMaxM3KVCache", ("k", "v", None))]
    assert merge([_layer("MiniMaxM3KVCache", ())], full)[0] is full[0]


def test_live_fill_refuses_incomplete_sources():
    sched = Scheduler.__new__(Scheduler)
    for source in ([_layer(KV, (None, None))], [_cachelist([()], names=(KV,))]):
        assert sched._fill_boundary_placeholders_from_live_cache([_layer(KV, ())], source) is None
    ok = [_layer(KV, ("k", "v"))]
    assert sched._fill_boundary_placeholders_from_live_cache([_layer(KV, ())], ok)[0] is ok[0]
