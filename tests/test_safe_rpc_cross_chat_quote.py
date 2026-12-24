"""dc_safe_rpc_call refuses quoted messages that belong to another chat.

The chat token scopes the target chatId, but quotedMessageId is a global
message row id. Core's own cross-chat quote guard in prepare_send_msg is
skipped for bot accounts (Config::Bot, always set by the adapter), so without
this check a caller could embed any other chat's message text in a reply.
"""

import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import adapter

SPEC = {
    "methods": [
        {
            "name": "send_msg",
            "params": [{"name": "accountId"}, {"name": "chatId"}, {"name": "data"}],
        },
        {
            "name": "misc_send_msg",
            "params": [
                {"name": "accountId"},
                {"name": "chatId"},
                {"name": "text"},
                {"name": "file"},
                {"name": "filename"},
                {"name": "location"},
                {"name": "quotedMessageId"},
            ],
        },
        {
            "name": "misc_set_draft",
            "params": [
                {"name": "accountId"},
                {"name": "chatId"},
                {"name": "text"},
                {"name": "file"},
                {"name": "filename"},
                {"name": "quotedMessageId"},
                {"name": "viewType"},
            ],
        },
    ]
}

CHAT_ID = 4242
TOKEN = "deadbeef"
OWN_MSG = 501
OTHER_CHAT_MSG = 777


@pytest.fixture
def safe_handler():
    handlers = {}
    ctx = MagicMock()
    ctx.register_tool.side_effect = lambda **kw: handlers.__setitem__(
        kw["name"], kw["handler"]
    )
    env = {k: v for k, v in os.environ.items() if k != "DELTACHAT_ENABLE_RAW_RPC"}
    with patch.dict(os.environ, env, clear=True):
        adapter.register_rpc_tools(ctx)
    return handlers["dc_safe_rpc_call"]


@pytest.fixture
def connected(monkeypatch):
    fake = MagicMock()
    fake.account_id = 1
    fake.rpc = MagicMock()
    for name in ("send_msg", "misc_send_msg", "misc_set_draft"):
        setattr(fake.rpc, name, AsyncMock(return_value=1))

    async def get_message(account_id, msg_id):
        if msg_id == OWN_MSG:
            return {"id": OWN_MSG, "chat_id": CHAT_ID, "text": "ours"}
        if msg_id == OTHER_CHAT_MSG:
            return {"id": OTHER_CHAT_MSG, "chat_id": 9, "text": "other chat secret"}
        return None

    fake.rpc.get_message = AsyncMock(side_effect=get_message)
    monkeypatch.setattr(adapter, "_active_adapter", fake)
    monkeypatch.setattr(adapter, "_spec_cache", SPEC)
    monkeypatch.setattr(adapter, "_resolve_chat_token", AsyncMock(return_value=CHAT_ID))
    return fake


def _call(safe_handler, method, params):
    return safe_handler({"method": method, "chat_token": TOKEN, "params": params})


class TestForeignQuoteRefused:
    @pytest.mark.asyncio
    async def test_send_msg_camel_case_quote_from_other_chat(
        self, safe_handler, connected
    ):
        result = json.loads(
            await _call(
                safe_handler,
                "send_msg",
                [{"text": "x", "quotedMessageId": OTHER_CHAT_MSG}],
            )
        )
        assert "outside this chat" in result["error"]
        connected.rpc.send_msg.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_msg_snake_case_quote_from_other_chat(
        self, safe_handler, connected
    ):
        result = json.loads(
            await _call(
                safe_handler,
                "send_msg",
                [{"text": "x", "quoted_message_id": OTHER_CHAT_MSG}],
            )
        )
        assert "outside this chat" in result["error"]
        connected.rpc.send_msg.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_misc_send_msg_quote_from_other_chat(self, safe_handler, connected):
        result = json.loads(
            await _call(
                safe_handler,
                "misc_send_msg",
                ["hi", None, None, None, OTHER_CHAT_MSG],
            )
        )
        assert "outside this chat" in result["error"]
        connected.rpc.misc_send_msg.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_misc_set_draft_quote_from_other_chat(self, safe_handler, connected):
        result = json.loads(
            await _call(
                safe_handler,
                "misc_set_draft",
                ["hi", None, None, OTHER_CHAT_MSG],
            )
        )
        assert "outside this chat" in result["error"]
        connected.rpc.misc_set_draft.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unknown_quote_fails_closed(self, safe_handler, connected):
        result = json.loads(
            await _call(
                safe_handler,
                "send_msg",
                [{"text": "x", "quotedMessageId": 123456}],
            )
        )
        assert "refers to a message outside" in result["error"]
        connected.rpc.send_msg.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_error_from_get_message_fails_closed(self, safe_handler, connected):
        connected.rpc.get_message = AsyncMock(side_effect=RuntimeError("db gone"))
        result = json.loads(
            await _call(
                safe_handler,
                "send_msg",
                [{"text": "x", "quotedMessageId": OWN_MSG}],
            )
        )
        assert "could not be verified" in result["error"]
        connected.rpc.send_msg.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_invalid_quote_id_refused(self, safe_handler, connected):
        result = json.loads(
            await _call(
                safe_handler,
                "send_msg",
                [{"text": "x", "quotedMessageId": "not-an-id"}],
            )
        )
        assert "must be a quoted message id" in result["error"]
        connected.rpc.send_msg.assert_not_awaited()


class TestSameChatQuoteAllowed:
    @pytest.mark.asyncio
    async def test_send_msg_quote_from_own_chat(self, safe_handler, connected):
        raw = await _call(
            safe_handler,
            "send_msg",
            [{"text": "x", "quotedMessageId": OWN_MSG}],
        )
        assert json.loads(raw) == 1
        connected.rpc.send_msg.assert_awaited_once_with(
            1, CHAT_ID, {"text": "x", "quotedMessageId": OWN_MSG}
        )

    @pytest.mark.asyncio
    async def test_misc_send_msg_quote_from_own_chat(self, safe_handler, connected):
        raw = await _call(
            safe_handler,
            "misc_send_msg",
            ["hi", None, None, None, OWN_MSG],
        )
        assert json.loads(raw) == 1
        connected.rpc.misc_send_msg.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_quote_does_not_fetch_messages(self, safe_handler, connected):
        raw = await _call(safe_handler, "send_msg", [{"text": "hi"}])
        assert json.loads(raw) == 1
        connected.rpc.get_message.assert_not_awaited()
        connected.rpc.send_msg.assert_awaited_once_with(1, CHAT_ID, {"text": "hi"})
