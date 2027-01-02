"""Regression tests for sampling-default bounds at the settings boundary.

The global settings route applies sampling defaults to live server state
(``_server_state.sampling``) before ``GlobalSettings.validate()`` runs, and a
validation failure there rolls back only two unrelated scheduler fields: the
client receives a 400 while the running server keeps the rejected default.
On clean main, for example, ``sampling_temperature=-0.5`` returns
"Invalid sampling temperature: -0.5 (must be 0.0-2.0)" yet leaves the live
default at -0.5, so every request that omits ``temperature`` samples with
inverted token preference.

These tests pin the request-model bounds that keep such values from reaching
the route at all. The bounds mirror the ones ``GlobalSettings.validate()``
already enforces (settings.py: temperature 0.0-2.0, top_p 0.0-1.0,
top_k >= 0), and match the pydantic constraints the sibling fields in the
same request model already carry (``sampling_max_tokens`` ge=1,
``sampling_repetition_penalty`` ge=0.0).
"""

import asyncio

import pytest
from pydantic import ValidationError

from omlx.admin import routes as admin_routes
from omlx.admin.routes import GlobalSettingsRequest
from omlx.server import SamplingDefaults, _server_state
from omlx.settings import GlobalSettings


class TestSamplingTemperatureBounds:
    def test_rejects_negative_temperature(self):
        with pytest.raises(ValidationError):
            GlobalSettingsRequest(sampling_temperature=-0.5)

    def test_rejects_temperature_above_two(self):
        with pytest.raises(ValidationError):
            GlobalSettingsRequest(sampling_temperature=3.0)

    def test_accepts_boundary_temperatures(self):
        assert (
            GlobalSettingsRequest(sampling_temperature=0.0).sampling_temperature
            == 0.0
        )
        assert (
            GlobalSettingsRequest(sampling_temperature=2.0).sampling_temperature
            == 2.0
        )

    def test_accepts_ordinary_temperature(self):
        request = GlobalSettingsRequest(sampling_temperature=0.7)
        assert request.sampling_temperature == 0.7


class TestSamplingTopPBounds:
    def test_rejects_top_p_above_one(self):
        with pytest.raises(ValidationError):
            GlobalSettingsRequest(sampling_top_p=1.5)

    def test_rejects_negative_top_p(self):
        with pytest.raises(ValidationError):
            GlobalSettingsRequest(sampling_top_p=-0.1)

    def test_accepts_boundary_top_p(self):
        assert GlobalSettingsRequest(sampling_top_p=0.0).sampling_top_p == 0.0
        assert GlobalSettingsRequest(sampling_top_p=1.0).sampling_top_p == 1.0


class TestSamplingTopKBounds:
    def test_rejects_negative_top_k(self):
        with pytest.raises(ValidationError):
            GlobalSettingsRequest(sampling_top_k=-5)

    def test_accepts_zero_and_positive_top_k(self):
        assert GlobalSettingsRequest(sampling_top_k=0).sampling_top_k == 0
        assert GlobalSettingsRequest(sampling_top_k=32).sampling_top_k == 32


class TestValidSamplingDefaultsStillApply:
    """Control: in-range defaults must still reach live server state."""

    def test_route_applies_valid_temperature_live(self):
        gs = GlobalSettings()
        _server_state.sampling = SamplingDefaults()
        original = admin_routes._get_global_settings
        admin_routes._get_global_settings = lambda: gs
        try:
            request = GlobalSettingsRequest(sampling_temperature=0.7)
            result = asyncio.run(
                admin_routes.update_global_settings(request=request, is_admin=True)
            )
        finally:
            admin_routes._get_global_settings = original

        assert result["success"] is True
        assert gs.sampling.temperature == 0.7
        assert _server_state.sampling.temperature == 0.7
