"""Regression tests for the per-model default temperature bound.

The per-model settings route (PUT /admin/api/models/{id}/settings) accepts a
negative default temperature and persists it unvalidated: on clean main,
``ModelSettingsRequest(temperature=-0.5)`` constructs, the route returns
success and ``set_settings`` receives -0.5. Every later request for that model
that omits ``temperature`` then samples with ``logits * (1 / temperature)``,
which inverts token preference (``categorical_sampling`` in
omlx/utils/sampling.py). The inference API rejects a negative request
``temperature`` with a 400 (landed in 17c645a9) and ``GlobalSettings.validate()``
rejects a negative global default, so the per-model route was the one path
that could still install a negative default.

These tests pin the request-model bound that keeps such values from reaching
the route. The lower bound mirrors the inference API's own request validation
(``_SAMPLING_NUMBER_RANGES`` in omlx/server.py: temperature at least 0.0,
with 0 kept valid for greedy sampling). No upper bound is added: the
inference API accepts any positive request temperature, so a per-model default
must not be stricter than a request.
"""

import asyncio
import copy
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from omlx.admin import routes as admin_routes
from omlx.admin.routes import ModelSettingsRequest
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.model_settings import ModelSettings


class TestModelSettingsTemperatureBound:
    def test_rejects_negative_temperature(self):
        with pytest.raises(ValidationError):
            ModelSettingsRequest(temperature=-0.5)

    def test_rejects_negative_integer_temperature(self):
        with pytest.raises(ValidationError):
            ModelSettingsRequest(temperature=-1)

    def test_accepts_zero_temperature(self):
        assert ModelSettingsRequest(temperature=0.0).temperature == 0.0

    def test_accepts_ordinary_temperature(self):
        assert ModelSettingsRequest(temperature=0.7).temperature == 0.7

    def test_accepts_temperature_above_two_like_the_inference_api(self):
        # The inference API places no upper bound on request temperature, so
        # the per-model default must not either.
        assert ModelSettingsRequest(temperature=3.0).temperature == 3.0


class TestValidModelTemperatureStillPersists:
    """Control: an in-range per-model temperature must still reach persistence."""

    def test_route_persists_valid_temperature(self):
        pool = EnginePool()
        entry = EngineEntry(
            model_id="ling",
            model_path="/tmp/ling",
            model_type="llm",
            engine_type="batched",
            estimated_size=1,
            load_failed=True,
            load_failure_message="trust_remote_code=True required",
            load_failure_at=123.0,
        )
        pool._entries["ling"] = entry

        settings = ModelSettings()
        manager = MagicMock()
        manager.get_settings.return_value = copy.deepcopy(settings)
        manager.get_all_settings.return_value = {}
        captured = {}

        def capture(model_id, updated):
            captured["temperature"] = updated.temperature

        manager.set_settings.side_effect = capture
        state = MagicMock()
        request = ModelSettingsRequest(temperature=0.7)

        with (
            patch("omlx.admin.routes._get_engine_pool", return_value=pool),
            patch("omlx.admin.routes._get_settings_manager", return_value=manager),
            patch("omlx.admin.routes._get_server_state", return_value=state),
        ):
            result = asyncio.run(
                admin_routes.update_model_settings("ling", request, is_admin=True)
            )

        assert result["success"] is True
        assert captured["temperature"] == 0.7
