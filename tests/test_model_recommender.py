# SPDX-License-Identifier: Apache-2.0
"""Tests for the hardware-aware model recommendations."""

import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from huggingface_hub.utils import HfHubHTTPError

import omlx.settings
from omlx.admin import model_recommender as rec
from omlx.admin.model_recommender import Build, Family, MemoryInputs

GiB = 1024**3


def make_family(
    name,
    total_b,
    builds,
    *,
    active_b=None,
    kv=64 * 1024,
    fixed=0,
    table=0,
    model_type="qwen3_5",
    downloads=100,
):
    return Family(
        name=name,
        model_type=model_type,
        total_params=int(total_b * 1e9),
        active_params=int((active_b or total_b) * 1e9),
        kv_bytes_per_token=kv,
        kv_fixed_bytes=fixed,
        max_context=262144,
        vision=True,
        audio=False,
        downloads=downloads,
        builds=tuple(
            Build(
                f"Jundot/{name}-oQ{level:g}e-mtp",
                float(level),
                False,
                True,
                int(gb * 1e9),
                table,
            )
            for level, gb in builds.items()
        ),
    )


# Sizes, parameter counts and downloads of the published builds.
QWEN_27B = make_family(
    "Qwen3.8-27B",
    27.8,
    {2.5: 12.65, 3: 13.79, 4: 16.97, 6: 23.72, 8: 30.0},
    downloads=15637,
)
GEMMA_31B = make_family(
    "gemma-4-31B-it",
    31.7,
    {3: 16.09, 3.5: 17.26, 4: 19.94, 6: 27.65, 8: 34.70},
    kv=80 * 1024,
    fixed=int(0.78 * GiB),
    model_type="gemma4",
    downloads=990,
)
QWEN_35B_A3B = make_family(
    "Qwen3.6-35B-A3B",
    36.0,
    {4: 21.61, 6: 30.12, 8: 38.6},
    active_b=4.7,
    kv=20 * 1024,
    model_type="qwen3_5_moe",
    downloads=3117,
)
FLASH_NEXT = make_family(
    "Qwen3.8-Flash-Next",
    125.8,
    {2.5: 82.9, 3.5: 96.23, 4: 106.29, 6: 150.55},
    active_b=7.4,
    kv=24 * 1024,
    table=int(32.0e9),
    model_type="qwen4_exp",
    downloads=20830,
)
GLM = make_family(
    "GLM-5.3-Flash",
    313.9,
    {2: 110.3, 2.5: 127.82, 4: 185.93},
    active_b=17.9,
    kv=11 * 1024,
    model_type="glm5_next",
    downloads=2467,
)
CATALOG = [QWEN_27B, GEMMA_31B, QWEN_35B_A3B, FLASH_NEXT, GLM]


def mac(monkeypatch, ram_gib, *, metal_gib=None, tier="balanced", guard=True):
    """MemoryInputs for a Mac whose Metal cap is macOS's default unless given."""
    ram = ram_gib * GiB
    monkeypatch.setattr(omlx.settings, "get_system_memory", lambda: ram)
    if metal_gib is None:
        metal_gib = ram_gib * (2 / 3 if ram_gib <= 32 else 0.75)
    return MemoryInputs(ram, tier, guard, 0, int(metal_gib * GiB))


def sections_for(monkeypatch, ram_gib, families=CATALOG, bandwidth=546, **kwargs):
    scenarios = rec.memory_scenarios(mac(monkeypatch, ram_gib, **kwargs))
    return rec.build_sections(families, scenarios, bandwidth, prefer_fp16=False)


def names(rows):
    return [row["repo_id"].split("/")[1] for row in rows]


class TestMemoryBudgets:
    def test_metal_cap_binds_until_the_wired_limit_is_raised(self, monkeypatch):
        scenarios = rec.memory_scenarios(mac(monkeypatch, 48, metal_gib=36))

        assert scenarios["now"].ceiling == 36 * GiB
        # The aggressive tier only shrinks the macOS reserve, which is not
        # the binding limit here.
        assert scenarios["memory_guard"].ceiling == 36 * GiB
        # The suggested sysctl value is whole MiB.
        balanced_static = 48 * GiB - int(0.08 * 48 * GiB)
        assert scenarios["wired_limit"].ceiling == balanced_static // 2**20 * 2**20
        # Raised wired limit keeps 5% of RAM for the OS.
        assert scenarios["both"].ceiling == (48 * GiB - 48 * GiB // 20) // 2**20 * 2**20
        now = scenarios["now"]
        assert now.usable == int(now.ceiling * 0.92) - 512 * 1024**2

    def test_custom_ceiling_caps_models_until_aggressive(self, monkeypatch):
        memory = mac(monkeypatch, 512, metal_gib=486)
        memory = MemoryInputs(
            memory.total_ram, "custom", True, 28 * GiB, memory.metal_cap
        )

        scenarios = rec.memory_scenarios(memory)

        assert scenarios["now"].ceiling == 28 * GiB
        assert scenarios["memory_guard"].ceiling == 486 * GiB

    def test_disabled_guard_ignores_the_metal_cap(self, monkeypatch):
        scenarios = rec.memory_scenarios(
            mac(monkeypatch, 48, metal_gib=36, guard=False)
        )
        assert scenarios["now"].ceiling == 48 * GiB - int(0.08 * 48 * GiB)


class TestEstimates:
    def test_ngram_table_moves_to_ssd_only_when_it_has_to(self, monkeypatch):
        build = next(b for b in FLASH_NEXT.builds if b.level == 4.0)

        small = rec.memory_scenarios(mac(monkeypatch, 128))["now"]
        on_ssd = rec.evaluate(FLASH_NEXT, build, small, 546)
        assert on_ssd is not None and on_ssd.table_on_ssd
        assert on_ssd.resident_bytes == int(
            (build.file_bytes - build.table_bytes) * 1.05
        )

        large = rec.memory_scenarios(mac(monkeypatch, 256, metal_gib=240))["now"]
        resident = rec.evaluate(FLASH_NEXT, build, large, 546)
        assert resident is not None and not resident.table_on_ssd
        assert resident.tokens_per_second > on_ssd.tokens_per_second * 2

    def test_build_that_cannot_hold_8k_tokens_is_dropped(self):
        build = next(b for b in QWEN_27B.builds if b.level == 4.0)
        resident = int(build.file_bytes * 1.05)

        def budget(tokens):
            usable = resident + tokens * QWEN_27B.kv_bytes_per_token
            return rec.Budget("balanced", 0, 64 * GiB, 0.92, usable)

        assert rec.evaluate(QWEN_27B, build, budget(4096), 273) is None
        fit = rec.evaluate(QWEN_27B, build, budget(16384), 273)
        assert fit is not None and fit.max_context == 16384 and not fit.comfortable

    def test_kv_cost_counts_global_layers_and_caps_sliding_ones(self):
        config = {
            "num_hidden_layers": 6,
            "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
            "num_key_value_heads": 8,
            "head_dim": 256,
            "num_global_key_value_heads": 2,
            "global_head_dim": 512,
            "sliding_window": 1024,
        }
        per_token, fixed = rec.kv_cache_cost(config)
        assert per_token == 2 * 512 * 4
        assert fixed == 5 * 1024 * 8 * 256 * 4

        shared = {**config, "num_kv_shared_layers": 2}
        assert rec.kv_cache_cost(shared) == (0, 4 * 1024 * 8 * 256 * 4)

        hybrid = {
            "text_config": {
                "num_hidden_layers": 8,
                "full_attention_interval": 4,
                "num_key_value_heads": 4,
                "head_dim": 256,
            }
        }
        assert rec.kv_cache_cost(hybrid) == (2 * 4 * 256 * 4, 0)

        local_ids = {
            "num_hidden_layers": 6,
            "local_layer_ids": [0, 1, 2, 4, 5],
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
        }
        assert rec.kv_cache_cost(local_ids) == (
            8 * 128 * 4,
            5 * 1024 * 8 * 128 * 4,
        )

    def test_active_params_drop_unrouted_experts(self):
        config = {
            "num_hidden_layers": 4,
            "first_k_dense_replace": 1,
            "hidden_size": 100,
            "moe_intermediate_size": 10,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
        }
        routed = 3 * 8 * 3 * 100 * 10
        assert rec.active_params(config, 100_000) == 100_000 - routed * 3 // 4
        assert rec.active_params({"num_hidden_layers": 4}, 100_000) == 100_000
        # Some MoE configs carry the routed width as intermediate_size.
        config["intermediate_size"] = config.pop("moe_intermediate_size")
        assert rec.active_params(config, 100_000) == 100_000 - routed * 3 // 4

    def test_table_params_and_loop_factor_adjust_capacity_and_decode_speed(self):
        base = make_family("moe-36B", 36.0, {4: 22.0}, active_b=5.0)
        budget = rec.Budget("balanced", 0, 96 * GiB, 0.92, 80 * GiB)
        base_fit = rec.evaluate(base, base.builds[0], budget, 400)
        assert base_fit is not None

        with_table = Family(**{**base.__dict__, "table_params": int(20e9)})
        table_fit = rec.evaluate(with_table, with_table.builds[0], budget, 400)
        assert table_fit is not None
        assert table_fit.smarts > base_fit.smarts
        assert table_fit.tokens_per_second == pytest.approx(base_fit.tokens_per_second)

        looped = Family(**{**base.__dict__, "loop_factor": 2.0})
        loop_fit = rec.evaluate(looped, looped.builds[0], budget, 400)
        assert loop_fit is not None
        assert loop_fit.smarts > base_fit.smarts
        assert loop_fit.tokens_per_second == pytest.approx(
            base_fit.tokens_per_second / 2.0
        )


class TestSections:
    def test_similar_models_are_ordered_by_downloads(self):
        def fit(name, smarts, downloads):
            family = make_family(name, 10, {4: 5}, downloads=downloads)
            return rec.Fit(family, family.builds[0], 0, False, 65536, smarts, 10.0)

        ranked = rec.rank(
            [fit("a", 5.0, 10), fit("b", 4.9, 1000), fit("c", 4.0, 99999)]
        )
        assert [f.family.name for f in ranked] == ["b", "a", "c"]

    def test_best_match_on_a_48gb_mac(self, monkeypatch):
        sections = sections_for(monkeypatch, 48, bandwidth=273)

        assert names(sections["best"]) == [
            "Qwen3.8-27B-oQ4e-mtp",
            "gemma-4-31B-it-oQ4e-mtp",
            "Qwen3.6-35B-A3B-oQ4e-mtp",
        ]
        assert names(sections["precise"]) == [
            "Qwen3.8-27B-oQ8e-mtp",
            "gemma-4-31B-it-oQ6e-mtp",
        ]
        assert sections["bigger"] == []

    def test_smarter_and_faster_lower_bit_build_is_promoted(self, monkeypatch):
        sections = sections_for(monkeypatch, 96, bandwidth=400)

        lead = sections["best"][0]
        assert lead["repo_id"] == "Jundot/Qwen3.8-Flash-Next-oQ3.5e-mtp"
        assert lead["table_on_ssd"]

    def test_bigger_and_more_bits_are_separate_groups(self, monkeypatch):
        small = make_family("small-12B", 12.4, {4: 7.92, 8: 13.59}, kv=16 * 1024)
        big = make_family("big-27B", 27.8, {3: 13.79, 4: 16.97}, kv=16 * 1024)

        sections = sections_for(monkeypatch, 24, families=[small, big], bandwidth=273)

        assert names(sections["best"]) == ["small-12B-oQ4e-mtp"]
        assert names(sections["bigger"]) == ["big-27B-oQ3e-mtp"]
        assert names(sections["precise"]) == ["small-12B-oQ8e-mtp"]

    def test_a_promoted_build_does_not_repeat_in_precise(self, monkeypatch):
        lead = make_family("lead-12B", 12.4, {4: 7.9}, kv=16 * 1024)
        wide = make_family(
            "wide-35B",
            36,
            {3.5: 8.0, 6: 13.0, 8: 18.0},
            active_b=4.7,
            kv=20 * 1024,
        )

        sections = sections_for(monkeypatch, 48, families=[lead, wide], bandwidth=273)

        # The dominant oQ8 lands in best, so it must not repeat in precise.
        best_levels = {row["name"]: row["level"] for row in sections["best"]}
        assert best_levels["wide-35B"] == 8.0
        assert names(sections["precise"]) == []

    def test_faster_section_skips_squeezed_builds(self, monkeypatch):
        sections = sections_for(monkeypatch, 512, metal_gib=384, bandwidth=819)

        assert sections["faster"]
        assert all(row["level"] >= 4 for row in sections["faster"])
        shown = {row["name"] for key in ("best", "bigger") for row in sections[key]}
        assert not shown & {row["name"] for row in sections["faster"]}

    def test_low_download_derivatives_are_excluded_from_sections(self, monkeypatch):
        main = make_family("main-27B", 27.8, {4: 17.0}, downloads=50_000)
        obscure = make_family("obscure-28B", 28.0, {4: 17.0}, downloads=95)

        sections = sections_for(
            monkeypatch, 48, families=[main, obscure], bandwidth=273
        )

        assert names(sections["best"]) == ["main-27B-oQ4e-mtp"]

    def test_faster_falls_back_to_lighter_models_when_lead_is_fast_moe(
        self, monkeypatch
    ):
        fast_lead = make_family(
            "fast-moe", 36.0, {4: 35.0}, active_b=5.0, kv=20 * 1024, downloads=70_000
        )
        fast_lead = Family(**{**fast_lead.__dict__, "table_params": int(20e9)})
        dense1 = make_family("dense-28B", 27.8, {4: 17.5}, downloads=55_000)
        dense2 = make_family("dense-31B", 31.7, {4: 20.0}, downloads=36_000)
        light = make_family(
            "light-moe", 26.0, {4: 16.5}, active_b=3.5, kv=16 * 1024, downloads=73_000
        )
        light = Family(**{**light.__dict__, "loop_factor": 2.0})

        sections = sections_for(
            monkeypatch,
            96,
            families=[fast_lead, dense1, dense2, light],
            bandwidth=819,
        )

        assert names(sections["best"]) == [
            "fast-moe-oQ4e-mtp",
            "dense-28B-oQ4e-mtp",
            "dense-31B-oQ4e-mtp",
        ]
        assert names(sections["faster"]) == ["light-moe-oQ4e-mtp"]
        assert sections["faster"][0]["base_name"] == "dense-31B"
        assert sections["faster"][0]["relative_speed"] > 1.3

    def test_unlock_names_the_setting_each_model_needs(self, monkeypatch):
        unlock = sections_for(monkeypatch, 128)["unlock"]

        glm = next(row for row in unlock if row["name"] == "GLM-5.3-Flash")
        assert glm["kind"] == "fits"
        assert glm["needs"] == ["wired_limit"]
        table = next(row for row in unlock if row["kind"] == "table_in_memory")
        assert table["repo_id"] == "Jundot/Qwen3.8-Flash-Next-oQ4e-mtp"
        assert not table["table_on_ssd"]
        assert table["relative_speed"] > 2

    def test_unlock_skips_tables_that_cost_no_speed_on_ssd(self, monkeypatch):
        v41 = make_family(
            "DeepSeek-V4.1-Flash",
            566.6,
            {4: 432.0},
            active_b=31.5,
            kv=80 * 1024,
            table=int(122.9e9),
            model_type="deepseek_v41",
        )

        sections = sections_for(monkeypatch, 512, families=[v41], bandwidth=819)

        assert sections["best"][0]["table_on_ssd"]
        # No SSD slowdown is known for the Engram table, so nothing to unlock.
        assert sections["unlock"] == []

    def test_unlock_is_empty_on_the_highest_settings(self, monkeypatch):
        raised = (128 * GiB - 128 * GiB // 20) / GiB
        sections = sections_for(monkeypatch, 128, metal_gib=raised, tier="aggressive")
        assert sections["unlock"] == []

    def test_builds_for_chip_prefer_mtp_and_fp16_only_where_faster(self):
        builds = (
            Build("Jundot/x-oQ4e", 4.0, False, False, 1),
            Build("Jundot/x-oQ4e-mtp", 4.0, False, True, 1),
            Build("Jundot/x-oQ4e-fp16-mtp", 4.0, True, True, 1),
        )
        family = make_family("x", 1, {})
        family = Family(**{**family.__dict__, "builds": builds})

        assert (
            rec._builds_for_chip(family, prefer_fp16=False)[0].repo_id
            == "Jundot/x-oQ4e-mtp"
        )
        assert (
            rec._builds_for_chip(family, prefer_fp16=True)[0].repo_id
            == "Jundot/x-oQ4e-fp16-mtp"
        )


def row(
    repo_id,
    *,
    tags=(),
    pipeline="image-text-to-text",
    downloads=10,
    total=27e9,
    model_type="qwen3_5",
    last_modified=None,
):
    return SimpleNamespace(
        id=repo_id,
        tags=list(tags),
        pipeline_tag=pipeline,
        downloads=downloads,
        sha="abc",
        last_modified=last_modified,
        config={"model_type": model_type},
        safetensors={"parameters": {"U32": int(total)}, "total": int(total)},
    )


class TestCatalog:
    @pytest.fixture(autouse=True)
    def _reset(self, monkeypatch):
        monkeypatch.setattr(rec, "_catalog", None)
        monkeypatch.setattr(rec, "_facts_cache", {})
        monkeypatch.setattr(rec, "_table_cache", {})
        monkeypatch.setattr(rec, "_get_hf_api", lambda: (object(), None))

    def _patch_hub(self, monkeypatch, rows, sizes, facts):
        monkeypatch.setattr(
            rec,
            "_list_models_stale_token_fallback",
            lambda api, kwargs: (
                [r for r in rows if r.id.startswith(kwargs["author"] + "/")],
                False,
            ),
        )
        monkeypatch.setattr(rec, "_blob_bytes_for_repos", AsyncMock(return_value=sizes))
        monkeypatch.setattr(
            rec,
            "_family_facts",
            lambda api, endpoint, repo_id, revision: facts[repo_id],
        )

    @pytest.mark.asyncio
    async def test_fetch_groups_builds_and_drops_decision_models(self, monkeypatch):
        dense = {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 64}
        rows = [
            row("Jundot/Qwen3.8-27B-oQ4e-mtp", downloads=100),
            row("Jundot/Qwen3.8-27B-oQ8e-mtp", downloads=5),
            row("Jundot/clef-oQ4e", tags=["systemone"]),
            row("mlx-community/Flash-Uncensored-oQ4e", tags=["uncensored"]),
            row("mlx-community/Merge-Uncensored-oQ4e"),
            row("Jundot/embedder-oQ4e", pipeline="feature-extraction"),
            row("Jundot/not-an-oq-build"),
            row("Jundot/DeepSeek-V4.1-Flash-oQ4e-mtp", total=129e9),
        ]
        sizes = {
            "Jundot/Qwen3.8-27B-oQ4e-mtp": int(16.97e9),
            "Jundot/Qwen3.8-27B-oQ8e-mtp": 0,
            "Jundot/DeepSeek-V4.1-Flash-oQ4e-mtp": int(432e9),
        }
        report = {
            "engram": {"tensor_bytes": 122883656000},
            "remaining_weights": {"logical_parameters": 566591466194},
        }
        facts = {
            "Jundot/Qwen3.8-27B-oQ4e-mtp": {"config": dense, "model_type": "qwen3_5"},
            "Jundot/DeepSeek-V4.1-Flash-oQ4e-mtp": {
                "config": {
                    **dense,
                    "omlx_deepseek_v41": {"quantization_report": report},
                },
                "model_type": "deepseek_v41",
                "table_bytes": 122883656000,
                "table_params": 196613849600,
                "total_params": 566591466194,
            },
        }
        self._patch_hub(monkeypatch, rows, sizes, facts)

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)

        by_name = {f.name: f for f in families}
        assert set(by_name) == {"Qwen3.8-27B", "DeepSeek-V4.1-Flash"}
        qwen = by_name["Qwen3.8-27B"]
        assert qwen.downloads == 105
        # The build whose size did not resolve is left out until a retry.
        assert [b.level for b in qwen.builds] == [4.0]
        assert not complete
        v41 = by_name["DeepSeek-V4.1-Flash"]
        assert v41.total_params == 566591466194
        assert v41.table_params == 196613849600
        assert v41.builds[0].table_bytes == 122883656000

    @pytest.mark.asyncio
    async def test_qwen4_exp_reads_the_table_of_every_build(self, monkeypatch):
        rows = [
            row(f"Jundot/Qwen3.8-Flash-Next-oQ{level}e-mtp", model_type="qwen4_exp")
            for level in (4, 6, 8)
        ]
        rows[0].downloads = 100
        sizes = {r.id: int(150e9) for r in rows}
        facts = {
            rows[0].id: {"config": {"num_hidden_layers": 4}, "model_type": "qwen4_exp"}
        }
        self._patch_hub(monkeypatch, rows, sizes, facts)

        def table_bytes(api, endpoint, repo_id, revision):
            if "oQ6e" in repo_id:
                raise TimeoutError
            return int(57.6e9 if "oQ8e" in repo_id else 32.0e9)

        monkeypatch.setattr(rec, "_ngram_table_bytes", table_bytes)

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)

        # oQ8 keeps an 8-bit table; a build whose table is unknown waits for a retry.
        tables = {b.level: b.table_bytes for b in families[0].builds}
        assert tables == {4.0: int(32.0e9), 8.0: int(57.6e9)}
        assert not complete

    @pytest.mark.asyncio
    async def test_qwen4_moe_reads_the_table_of_every_build(self, monkeypatch):
        rows = [
            row(f"Jundot/Qwen4-35B-A3B-oQ{level}e-mtp", model_type="qwen4_moe")
            for level in (4, 6)
        ]
        rows[0].downloads = 100
        sizes = {r.id: int(21e9) for r in rows}
        facts = {
            rows[0].id: {"config": {"num_hidden_layers": 4}, "model_type": "qwen4_moe"}
        }
        self._patch_hub(monkeypatch, rows, sizes, facts)
        monkeypatch.setattr(
            rec,
            "_ngram_table_bytes",
            lambda api, endpoint, repo_id, revision: int(
                5e9 if "oQ6e" in repo_id else 4e9
            ),
        )

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)

        assert complete
        assert {b.level: b.table_bytes for b in families[0].builds} == {
            4.0: int(4e9),
            6.0: int(5e9),
        }
        assert families[0].table_params > 0
        assert families[0].total_params + families[0].table_params == int(27e9)

    @pytest.mark.asyncio
    async def test_looped_family_reads_loop_factor_and_model_max_length(
        self, monkeypatch
    ):
        r = row("mlx-community/Inkling-2-Mini-oQ4e-mtp", model_type="inkling2_loop")
        config = {
            "text_config": {
                "num_hidden_layers": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "local_layer_ids": list(range(20)),
                "sliding_window_size": 1024,
                "model_max_length": 1_048_576,
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
            }
        }
        self._patch_hub(
            monkeypatch,
            [r],
            {r.id: int(16.8e9)},
            {r.id: {"config": config, "model_type": "inkling2_loop"}},
        )

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)

        assert complete
        fam = families[0]
        assert fam.loop_factor == pytest.approx(2.0)
        assert fam.max_context == 1_048_576
        assert fam.kv_bytes_per_token == 4 * 8 * 128 * 4

    def test_parse_build_name_takes_the_level_with_or_without_e(self):
        assert rec.parse_build_name("Jundot/x-oQ4e-mtp") == ("x", 4.0, False, True)
        assert rec.parse_build_name("mlx-community/x-oQ4-mtp") == (
            "x",
            4.0,
            False,
            True,
        )
        assert rec.parse_build_name("Jundot/x-oQ2.9h-mtp") is None

    @pytest.mark.asyncio
    async def test_fetch_lists_builds_from_every_recommendation_author(
        self, monkeypatch
    ):
        rows = [
            row("mlx-community/Inkling-2-Mini-oQ4e-mtp", downloads=9),
            row("Jundot/Qwen3.8-27B-oQ4e-mtp", downloads=8),
        ]
        config = {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 64}
        seen = []
        self._patch_hub(
            monkeypatch,
            rows,
            {r.id: int(17e9) for r in rows},
            {r.id: {"config": config, "model_type": "qwen3_5"} for r in rows},
        )
        orig_listing = rec._list_models_stale_token_fallback
        monkeypatch.setattr(
            rec,
            "_list_models_stale_token_fallback",
            lambda api, kwargs: seen.append(kwargs) or orig_listing(api, kwargs),
        )

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)

        assert complete
        assert sorted(f.name for f in families) == ["Inkling-2-Mini", "Qwen3.8-27B"]
        assert {k["author"] for k in seen} == set(rec.RECOMMENDATION_AUTHORS)
        assert all(k["search"] == "oQ" for k in seen)

    @pytest.mark.asyncio
    async def test_empty_repos_are_skipped_without_shortening_catalog_ttl(
        self, monkeypatch
    ):
        empty = row("mlx-community/Empty-3B-oQ4e", downloads=0)
        empty.safetensors = None
        valid = row("Jundot/Empty-3B-oQ4e", downloads=5)
        config = {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 64}
        self._patch_hub(
            monkeypatch,
            [empty, valid],
            {valid.id: int(17e9)},
            {valid.id: {"config": config, "model_type": "qwen3_5"}},
        )

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)

        assert complete
        assert [f.name for f in families] == ["Empty-3B"]
        assert [b.repo_id for b in families[0].builds] == [valid.id]

    @pytest.mark.asyncio
    async def test_calibrated_build_wins_across_authors_and_ties_keep_the_first(
        self, monkeypatch
    ):
        rows = [
            row("mlx-community/Shared-oQ4-mtp", downloads=100),
            row("Jundot/Shared-oQ4e-mtp", downloads=1),
            row("mlx-community/Tie-oQ4e-mtp", downloads=1),
            row("Jundot/Tie-oQ4e-mtp", downloads=100),
        ]
        sizes = {r.id: int(17e9) for r in rows}
        config = {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 64}
        facts = {r.id: {"config": config, "model_type": "qwen3_5"} for r in rows}
        self._patch_hub(monkeypatch, rows, sizes, facts)

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)

        assert complete
        by_name = {f.name: f for f in families}
        assert [b.repo_id for b in by_name["Shared"].builds] == [
            "Jundot/Shared-oQ4e-mtp"
        ]
        assert [b.repo_id for b in by_name["Tie"].builds] == [
            "mlx-community/Tie-oQ4e-mtp"
        ]

    @pytest.mark.asyncio
    async def test_retired_quiet_family_earns_no_slot(self, monkeypatch):
        now = datetime.now(UTC)
        stale = row(
            "Jundot/Old-Quiet-oQ4e",
            downloads=300,
            last_modified=now - timedelta(days=120),
        )
        fresh = row(
            "mlx-community/New-Quiet-oQ4e",
            downloads=300,
            last_modified=now,
        )
        config = {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 64}
        self._patch_hub(
            monkeypatch,
            [stale, fresh],
            {
                "Jundot/Old-Quiet-oQ4e": int(17e9),
                "mlx-community/New-Quiet-oQ4e": int(17e9),
            },
            {
                "Jundot/Old-Quiet-oQ4e": {"config": config, "model_type": "qwen3_5"},
                "mlx-community/New-Quiet-oQ4e": {
                    "config": config,
                    "model_type": "qwen3_5",
                },
            },
        )

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)

        assert complete
        assert [f.name for f in families] == ["New-Quiet"]

    @pytest.mark.asyncio
    async def test_missing_config_404_is_cached_without_shortening_catalog_ttl(
        self, monkeypatch
    ):
        rows = [
            row("mlx-community/Broken-oQ4e", downloads=10),
            row("Jundot/Good-oQ4e", downloads=10),
        ]
        sizes = {r.id: int(17e9) for r in rows}
        config = {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 64}
        calls: list[str] = []

        def facts(api, endpoint, repo_id, revision):
            calls.append(repo_id)
            if repo_id == "mlx-community/Broken-oQ4e":
                response = httpx.Response(
                    404, request=httpx.Request("GET", "https://huggingface.co")
                )
                raise HfHubHTTPError("404", response=response)
            return {"config": config, "model_type": "qwen3_5"}

        self._patch_hub(monkeypatch, rows, sizes, {})
        monkeypatch.setattr(rec, "_family_facts", facts)

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)
        assert complete
        assert [f.name for f in families] == ["Good"]
        assert calls.count("mlx-community/Broken-oQ4e") == 1

        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)
        assert complete
        assert [f.name for f in families] == ["Good"]
        assert calls.count("mlx-community/Broken-oQ4e") == 1

    @pytest.mark.asyncio
    async def test_one_failed_author_leaves_the_others_recommendable(self, monkeypatch):
        qwen = row("Jundot/Qwen3.8-27B-oQ4e-mtp", downloads=8)
        config = {"num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 64}
        self._patch_hub(
            monkeypatch,
            [qwen],
            {qwen.id: int(17e9)},
            {qwen.id: {"config": config, "model_type": "qwen3_5"}},
        )

        def listing(api, kwargs):
            if kwargs["author"] == "mlx-community":
                raise TimeoutError
            return [qwen], False

        monkeypatch.setattr(rec, "_list_models_stale_token_fallback", listing)
        families, complete = await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)
        assert [f.name for f in families] == ["Qwen3.8-27B"]
        assert not complete

        monkeypatch.setattr(
            rec,
            "_list_models_stale_token_fallback",
            lambda api, kwargs: (_ for _ in ()).throw(TimeoutError()),
        )
        with pytest.raises(RuntimeError):
            await rec._fetch_families(rec.RECOMMENDATION_AUTHORS)

    @pytest.mark.asyncio
    async def test_failed_refresh_serves_the_last_catalog(self, monkeypatch):
        families = [QWEN_27B]
        monkeypatch.setattr(
            rec, "_fetch_families", AsyncMock(return_value=(families, True))
        )
        first, fetched_at, stale = await rec.load_families()
        assert first == families and not stale

        monkeypatch.setattr(rec, "_catalog", (fetched_at, time.time() - 1, families))
        monkeypatch.setattr(rec, "_fetch_families", AsyncMock(side_effect=TimeoutError))
        again, _, stale = await rec.load_families()
        assert again == families and stale
