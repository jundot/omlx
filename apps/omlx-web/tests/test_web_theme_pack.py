# SPDX-License-Identifier: Apache-2.0
"""Theme pack serving and first-paint wiring for the admin pages."""

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jinja2 import Environment, FileSystemLoader
from omlx_web import routes as web

WEB_DIR = Path(__file__).resolve().parents[1] / "omlx_web"
TEMPLATES = WEB_DIR / "templates"
I18N = WEB_DIR / "i18n"
LOCALES = sorted(path.stem for path in I18N.glob("*.json"))
PACK_KEYS = (
    "settings.theme.pack.title",
    "settings.theme.pack.description",
    "settings.theme.pack.label",
    "settings.theme.pack.stock",
    "settings.theme.pack.apply",
    "settings.theme.pack.save_failed",
    "settings.theme.pack.empty",
    "settings.theme.pack.reload_hint",
    "settings.theme.pack.missing",
)
# Strings interpolated by Jinja; the rest are resolved in the browser.
SERVER_PACK_KEYS = (
    "settings.theme.pack.title",
    "settings.theme.pack.description",
    "settings.theme.pack.label",
    "settings.theme.pack.stock",
    "settings.theme.pack.apply",
    "settings.theme.pack.reload_hint",
)


def _render_settings(locale: str = "en") -> str:
    """Render the Theme Settings partial alone, with that locale's strings."""
    data = json.loads((I18N / f"{locale}.json").read_text(encoding="utf-8"))
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    env.globals.update(t=lambda key: data.get(key, key), version="test")
    return env.get_template("dashboard/_settings.html").render()


@pytest.fixture(autouse=True)
def _restore_web_host():
    """set_host is process-global; leave it exactly as the other tests found it."""
    old_host = web._host
    old_globals = dict(web.templates.env.globals)
    yield
    web._host = old_host
    web.templates.env.globals.clear()
    web.templates.env.globals.update(old_globals)


def _host(folder: Path | None):
    async def require_admin(request):
        return True

    return web.WebUIHost(
        version="test",
        require_admin=require_admin,
        is_admin=lambda request: True,
        ui_language=lambda: "en",
        main_api_key=lambda: None,
        theme_pack_dir=lambda: folder,
    )


@pytest.fixture()
def pack(tmp_path):
    folder = tmp_path / "themes" / "midnight"
    (folder / "assets").mkdir(parents=True)
    (folder / "theme.css").write_text("body { background: #000; }")
    (folder / "assets" / "art.svg").write_text("<svg/>")
    return folder


@pytest.fixture()
def client(pack):
    app = FastAPI()
    app.include_router(web.router)
    web.set_host(_host(pack))
    return TestClient(app)


def test_serves_pack_stylesheet(client):
    response = client.get("/admin/theme/theme.css")
    assert response.status_code == 200
    assert "text/css" in response.headers["content-type"]
    assert "background" in response.text


def test_serves_pack_asset(client):
    response = client.get("/admin/theme/assets/art.svg")
    assert response.status_code == 200
    assert "svg" in response.headers["content-type"]


def test_404_without_pack(monkeypatch):
    app = FastAPI()
    app.include_router(web.router)
    web.set_host(_host(None))
    response = TestClient(app).get("/admin/theme/theme.css")
    assert response.status_code == 404


@pytest.mark.parametrize(
    "path", ["../theme.css", "../../settings.json", "assets/../../x"]
)
def test_rejects_traversal(client, path):
    response = client.get(f"/admin/theme/{path}")
    assert response.status_code == 404


def test_page_links_pack_stylesheet(pack):
    app = FastAPI()
    app.include_router(web.router)
    web.set_host(_host(pack))
    response = TestClient(app).get("/admin")
    assert response.status_code == 200
    assert 'data-theme-pack="midnight"' in response.text
    assert "/admin/theme/theme.css?v=" in response.text


def test_page_carries_agent_contract(client):
    response = client.get("/admin")
    assert 'name="omlx-theme-api"' in response.text
    assert "ui.theme_pack" in response.text


def test_page_has_no_pack_link_without_pack():
    app = FastAPI()
    app.include_router(web.router)
    web.set_host(_host(None))
    response = TestClient(app).get("/admin")
    assert response.status_code == 200
    assert "data-theme-pack" not in response.text
    assert "/admin/theme/theme.css" not in response.text


def test_theme_settings_renders_pack_picker():
    html = _render_settings()
    assert 'id="theme-pack-select"' in html
    assert 'x-model="themePackDraft"' in html
    assert "installedThemePacks" in html
    assert "applyThemePack()" in html
    assert "Theme Pack" in html
    assert "Installed pack" in html
    assert "Stock (no theme pack)" in html
    assert "Apply Pack" in html
    assert "themePackEmptyHint()" in html


def test_theme_settings_hides_picker_when_no_packs_are_installed():
    html = _render_settings()
    # The select and Apply button only exist while installed packs are listed.
    assert '<template x-if="installedThemePacks.length || themePackSaved">' in html
    assert 'x-show="!installedThemePacks.length"' in html


@pytest.mark.parametrize("locale", LOCALES)
def test_every_locale_has_pack_strings(locale):
    data = json.loads((I18N / f"{locale}.json").read_text(encoding="utf-8"))
    for key in PACK_KEYS:
        assert data.get(key), f"{locale}: {key} is missing"
    assert "{path}" in data["settings.theme.pack.empty"]
    assert "{name}" in data["settings.theme.pack.missing"]


@pytest.mark.parametrize("locale", LOCALES)
def test_pack_picker_renders_in_every_locale(locale):
    html = _render_settings(locale)
    assert 'id="theme-pack-select"' in html
    for key in SERVER_PACK_KEYS:
        assert key not in html, f"{locale}: {key} has no translation"
