"""Tests for serving one FastMCP server under several hostnames."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import uvicorn
from fastmcp import FastMCP

from fastmcp_seaworthy import serve
from fastmcp_seaworthy.host_router import HostRouter

PRIMARY = "https://mcp.example.io"
ALIAS = "https://mcp.example.com"


@asynccontextmanager
async def _noop_lifespan():
    yield


def _fake_server():
    server = MagicMock(name="server")
    server.lifespan_context.side_effect = lambda: _noop_lifespan()
    return server


def _storage(events: list[str]):
    storage = MagicMock(name="storage")
    storage.open = AsyncMock(side_effect=lambda: events.append("open"))
    storage.close = AsyncMock(side_effect=lambda: events.append("close"))
    return storage


class TestBuildHostRouter:
    def test_one_provider_per_base_url_canonical_first(self):
        built: list[str] = []

        def auth_for(base_url: str):
            built.append(base_url)

        router = serve.build_host_router(FastMCP(name="s"), [PRIMARY, ALIAS], auth_for)

        assert isinstance(router, HostRouter)
        assert built == [PRIMARY, ALIAS]
        assert router.app_for_host(None) is router.app_for_host("mcp.example.io")
        assert router.app_for_host("mcp.example.com") is not router.app_for_host(
            "mcp.example.io"
        )

    def test_rejects_no_base_url(self):
        with pytest.raises(ValueError, match="at least one base URL"):
            serve.build_host_router(FastMCP(name="s"), [], lambda _: None)

    def test_rejects_colliding_hostnames_before_building_any_provider(self):
        auth_for = MagicMock(return_value=None)
        with pytest.raises(ValueError, match="share the hostname"):
            serve.build_host_router(
                FastMCP(name="s"), [ALIAS, "http://mcp.example.com:8080"], auth_for
            )
        auth_for.assert_not_called()

    def test_unset_keywords_are_left_to_http_app(self):
        """Every app is the server's own http_app(), and unset keywords reach it
        unset, so FastMCP's settings fallbacks -- and FASTMCP_* environment
        variables -- apply exactly as they do there."""
        server = FastMCP(name="s")
        with patch.object(server, "http_app", wraps=server.http_app) as http_app:
            serve.build_host_router(server, [PRIMARY], lambda _: None)

        kwargs = http_app.call_args.kwargs
        for keyword in (
            "path",
            "json_response",
            "stateless_http",
            "middleware",
            "host_origin_protection",
            "allowed_hosts",
            "allowed_origins",
            "session_idle_timeout",
        ):
            assert kwargs[keyword] is None, keyword

    def test_auth_is_always_passed_explicitly(self):
        """A provider on the server never leaks into an app: auth_for decides,
        and None serves that hostname unauthenticated."""
        server = FastMCP(name="s")
        with patch.object(server, "http_app", wraps=server.http_app) as http_app:
            serve.build_host_router(server, [PRIMARY, ALIAS], lambda _: None)

        for call in http_app.call_args_list:
            assert "auth" in call.kwargs
            assert call.kwargs["auth"] is None

    def test_default_settings_build_every_app(self):
        """Regression: from FastMCP 4.2.9 on, ``http_host_origin_protection``
        defaults to None, which ``create_streamable_http_app`` refuses, so
        every router built with default settings failed at startup."""
        router = serve.build_host_router(
            FastMCP(name="s"), [PRIMARY, ALIAS], lambda _: None
        )

        assert router.app_for_host("mcp.example.io") is not router.app_for_host(
            "mcp.example.com"
        )

    def test_an_unset_host_origin_protection_setting_builds(self):
        """None in the setting means off, whatever FastMCP's default is."""
        settings = serve.fastmcp.settings.model_copy(
            update={"http_host_origin_protection": None}
        )
        with patch.object(serve.fastmcp, "settings", settings):
            router = serve.build_host_router(
                FastMCP(name="s"), [PRIMARY], lambda _: None
            )

        assert isinstance(router, HostRouter)

    def test_explicit_keywords_reach_every_app(self):
        server = FastMCP(name="s")
        with patch.object(server, "http_app", wraps=server.http_app) as http_app:
            serve.build_host_router(
                server,
                [PRIMARY, ALIAS],
                lambda _: None,
                path="/custom",
                stateless_http=True,
                allowed_hosts=("mcp.example.io", "mcp.example.com"),
            )

        assert http_app.call_count == 2
        for call in http_app.call_args_list:
            assert call.kwargs["path"] == "/custom"
            assert call.kwargs["stateless_http"] is True
            # http_app takes lists; any Sequence is accepted here.
            assert call.kwargs["allowed_hosts"] == ["mcp.example.io", "mcp.example.com"]


class TestServeHttp:
    """The store is opened once per process, before any provider exists, and
    closed once uvicorn stops -- whether it stopped cleanly or not."""

    async def test_store_is_opened_before_providers_and_closed_after_serving(self):
        events: list[str] = []
        storage = _storage(events)

        def auth_for(base_url: str):
            events.append(f"auth {base_url}")

        with (
            patch.object(serve, "HostRouter"),
            patch.object(serve, "uvicorn") as uvicorn_mod,
        ):
            uvicorn_mod.Server.return_value.serve = AsyncMock(
                side_effect=lambda: events.append("serve")
            )
            await serve.serve_http(
                _fake_server(),
                [PRIMARY, ALIAS],
                auth_for,
                client_storage=storage,
                show_banner=False,
            )

        assert events == ["open", f"auth {PRIMARY}", f"auth {ALIAS}", "serve", "close"]

    async def test_store_is_closed_when_serving_fails(self):
        events: list[str] = []
        storage = _storage(events)
        with (
            patch.object(serve, "HostRouter"),
            patch.object(serve, "uvicorn") as uvicorn_mod,
            pytest.raises(OSError, match="address in use"),
        ):
            uvicorn_mod.Server.return_value.serve = AsyncMock(
                side_effect=OSError("address in use")
            )
            await serve.serve_http(
                _fake_server(),
                [PRIMARY],
                lambda _: None,
                client_storage=storage,
                show_banner=False,
            )

        assert events == ["open", "close"]

    async def test_banner_is_shown_once_by_default_before_serving(self):
        """One banner for the server, not one per hostname, as run_http_async
        shows -- and only once the store is open, so a store that cannot be
        used fails startup without a banner suggesting the server is up."""
        events: list[str] = []
        server = _fake_server()
        with (
            patch.object(serve, "HostRouter"),
            patch.object(serve, "uvicorn") as uvicorn_mod,
            patch(
                "fastmcp.utilities.cli.log_server_banner",
                side_effect=lambda server: events.append("banner"),
            ) as banner,
        ):
            uvicorn_mod.Server.return_value.serve = AsyncMock(
                side_effect=lambda: events.append("serve")
            )
            await serve.serve_http(
                server,
                [PRIMARY, ALIAS],
                lambda _: None,
                client_storage=_storage(events),
            )

        banner.assert_called_once_with(server=server)
        assert events == ["open", "banner", "serve", "close"]

    async def test_a_store_that_cannot_open_stops_startup_before_serving(self):
        storage = MagicMock(name="storage")
        storage.open = AsyncMock(side_effect=ValueError("Cannot use DynamoDB table"))
        storage.close = AsyncMock()
        auth_for = MagicMock(return_value=None)
        with (
            patch.object(serve, "uvicorn") as uvicorn_mod,
            pytest.raises(ValueError, match="Cannot use DynamoDB table"),
        ):
            await serve.serve_http(
                _fake_server(),
                [PRIMARY],
                auth_for,
                client_storage=storage,
                show_banner=False,
            )

        auth_for.assert_not_called()
        uvicorn_mod.Server.assert_not_called()
        # ClientStorage.open() closes the backend itself on a failed setup.
        storage.close.assert_not_called()

    async def test_server_lifespan_is_held_around_uvicorn(self):
        events: list[str] = []

        @asynccontextmanager
        async def lifespan():
            events.append("lifespan enter")
            yield
            events.append("lifespan exit")

        server = MagicMock(name="server")
        server.lifespan_context.side_effect = lambda: lifespan()
        with (
            patch.object(serve, "HostRouter"),
            patch.object(serve, "uvicorn") as uvicorn_mod,
        ):
            uvicorn_mod.Server.return_value.serve = AsyncMock(
                side_effect=lambda: events.append("serve")
            )
            await serve.serve_http(server, [PRIMARY], lambda _: None, show_banner=False)

        assert events == ["lifespan enter", "serve", "lifespan exit"]

    async def test_uvicorn_gets_fastmcps_defaults_and_caller_overrides(self):
        with (
            patch.object(serve, "HostRouter") as router_cls,
            patch.object(serve, "uvicorn") as uvicorn_mod,
        ):
            uvicorn_mod.Server.return_value.serve = AsyncMock()
            await serve.serve_http(
                _fake_server(),
                [PRIMARY],
                lambda _: None,
                show_banner=False,
                host="127.0.0.1",
                port=9000,
                uvicorn_config={"timeout_graceful_shutdown": 5},
            )

        args, kwargs = uvicorn_mod.Config.call_args
        assert args == (router_cls.return_value,)
        assert kwargs["host"] == "127.0.0.1"
        assert kwargs["port"] == 9000
        assert kwargs["lifespan"] == "on"
        assert kwargs["timeout_graceful_shutdown"] == 5

    async def test_stateless_is_an_alias_for_stateless_http(self):
        with (
            patch.object(serve, "build_host_router") as build_router,
            patch.object(serve, "uvicorn") as uvicorn_mod,
        ):
            uvicorn_mod.Server.return_value.serve = AsyncMock()
            await serve.serve_http(
                _fake_server(),
                [PRIMARY],
                lambda _: None,
                show_banner=False,
                stateless=True,
            )

        assert build_router.call_args.kwargs["stateless_http"] is True


class _StopOnceStarted(uvicorn.Server):
    """A real uvicorn server that asks to stop as soon as it has started, so a
    test sees a complete startup and shutdown, lifespans included."""

    started_once = False

    async def startup(self, sockets=None):
        await super().startup(sockets)
        type(self).started_once = self.started
        self.should_exit = True


class TestServeHttpStartsForReal:
    async def test_starts_with_default_settings(self, monkeypatch):
        """Regression: on FastMCP 4.2.9 and later, a server served with default
        settings failed at startup on the unset ``http_host_origin_protection``.
        Nothing is mocked: the real router is served by a real uvicorn, whose
        startup fails when any app's lifespan does."""
        monkeypatch.setattr(_StopOnceStarted, "started_once", False)
        server = FastMCP(name="s")

        @server.tool()
        def ping() -> str:
            return "pong"

        with patch.object(serve.uvicorn, "Server", _StopOnceStarted):
            await serve.serve_http(
                server,
                [PRIMARY, ALIAS],
                lambda _: None,
                show_banner=False,
                host="127.0.0.1",
                port=0,
            )

        assert _StopOnceStarted.started_once

    async def test_the_server_lifespan_runs_once_for_every_hostname(self, monkeypatch):
        """Every hostname's app enters the server lifespan, and serve_http owns
        it around them all, so the user lifespan starts once per process."""
        monkeypatch.setattr(_StopOnceStarted, "started_once", False)
        events: list[str] = []

        @asynccontextmanager
        async def lifespan(_server):
            events.append("enter")
            yield {}
            events.append("exit")

        with patch.object(serve.uvicorn, "Server", _StopOnceStarted):
            await serve.serve_http(
                FastMCP(name="s", lifespan=lifespan),
                [PRIMARY, ALIAS],
                lambda _: None,
                show_banner=False,
                host="127.0.0.1",
                port=0,
            )

        assert _StopOnceStarted.started_once
        assert events == ["enter", "exit"]
