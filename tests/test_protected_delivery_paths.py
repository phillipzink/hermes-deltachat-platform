"""Protected Delta Chat data/log paths on every delivery path.

Hermes' delivery policy denylists its own secrets (.env, state.db, ~/.ssh)
but knows nothing about ours: dc.db holds the PGP secret key, mail password
and every chat, and the logs carry message content. dc_safe_rpc_call already
refused those paths; the reply-flow media filters, dc_send_message and the
direct send_* methods did not.
"""

import json
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

import adapter
from adapter import DeltaChatAdapter

SECRETS = [
    "deltachat-platform/accounts.toml",
    "deltachat-platform/acc/dc.db",
    "deltachat-platform/acc/dc.db-blobs/photo.jpg",
    "deltachat-platform/invite.txt",
    "logs/gateway.log",
]


@pytest.fixture
def hermes_home(tmp_path):
    home = tmp_path / "hermes-home"
    for rel in SECRETS:
        p = home / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("secret")
    safe = home / "cache" / "documents" / "report.pdf"
    safe.parent.mkdir(parents=True, exist_ok=True)
    safe.write_text("public")
    return home


def _make_adapter(platform_config, hermes_home, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    a = DeltaChatAdapter(platform_config)
    a.rpc = MagicMock()
    a.rpc.send_msg = AsyncMock(return_value=99)
    a.account_id = 1
    return a


def _safe_path(home) -> str:
    return str(home / "cache" / "documents" / "report.pdf")


class TestDeliveryFiltersDropProtectedPaths:
    def test_media_filter_drops_dc_data_and_logs(
        self, platform_config, hermes_home, monkeypatch
    ):
        a = _make_adapter(platform_config, hermes_home, monkeypatch)
        media = [(str(hermes_home / rel), False) for rel in SECRETS]
        media.append((_safe_path(hermes_home), True))

        assert a.filter_media_delivery_paths(media) == [(_safe_path(hermes_home), True)]

    def test_local_filter_drops_dc_data_and_logs(
        self, platform_config, hermes_home, monkeypatch
    ):
        a = _make_adapter(platform_config, hermes_home, monkeypatch)
        paths = [str(hermes_home / rel) for rel in SECRETS]
        paths.append(_safe_path(hermes_home))

        assert a.filter_local_delivery_paths(paths) == [_safe_path(hermes_home)]

    def test_symlink_alias_to_dc_db_is_dropped(
        self, platform_config, hermes_home, monkeypatch, tmp_path
    ):
        a = _make_adapter(platform_config, hermes_home, monkeypatch)
        alias = tmp_path / "harmless.pdf"
        os.symlink(hermes_home / "deltachat-platform/acc/dc.db", alias)

        assert a.filter_local_delivery_paths([str(alias)]) == []
        assert a.filter_media_delivery_paths([(str(alias), False)]) == []


class TestSendPathsRefuseProtectedPaths:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("rel", SECRETS)
    async def test_send_document_refuses_protected(
        self, platform_config, hermes_home, monkeypatch, rel
    ):
        a = _make_adapter(platform_config, hermes_home, monkeypatch)
        res = await a.send_document("7", str(hermes_home / rel))
        assert res.success is False
        assert "protected" in (res.error or "")
        a.rpc.send_msg.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_image_file_refuses_protected_local_path(
        self, platform_config, hermes_home, monkeypatch
    ):
        a = _make_adapter(platform_config, hermes_home, monkeypatch)
        res = await a.send_image_file(
            "7", str(hermes_home / "deltachat-platform/acc/dc.db")
        )
        assert res.success is False
        a.rpc.send_msg.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_video_and_voice_refuse_protected(
        self, platform_config, hermes_home, monkeypatch
    ):
        a = _make_adapter(platform_config, hermes_home, monkeypatch)
        secret = str(hermes_home / "deltachat-platform/acc/dc.db")

        assert (await a.send_video("7", secret)).success is False
        assert (await a.send_voice("7", secret)).success is False
        a.rpc.send_msg.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_public_document_still_sends(
        self, platform_config, hermes_home, monkeypatch
    ):
        a = _make_adapter(platform_config, hermes_home, monkeypatch)
        res = await a.send_document("7", _safe_path(hermes_home))
        assert res.success is True
        a.rpc.send_msg.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_dc_send_message_refuses_protected_file(
        self, platform_config, hermes_home, monkeypatch
    ):
        a = _make_adapter(platform_config, hermes_home, monkeypatch)
        monkeypatch.setattr(adapter, "_active_adapter", a)
        monkeypatch.setitem(adapter._chat_token_to_id, "tok123", 7)
        ctx = MagicMock()
        adapter.register_rpc_tools(ctx)
        handler = next(
            call.kwargs["handler"]
            for call in ctx.register_tool.call_args_list
            if call.kwargs.get("name") == "dc_send_message"
        )

        result = json.loads(
            await handler(
                {
                    "chat_token": "tok123",
                    "file_path": str(hermes_home / "deltachat-platform/acc/dc.db"),
                }
            )
        )

        assert "error" in result
        assert not a.rpc.send_msg.await_count
