# SPDX-License-Identifier: Apache-2.0
"""Theme pack serving and first-paint wiring for the admin pages."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from omlx_web import routes as web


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
