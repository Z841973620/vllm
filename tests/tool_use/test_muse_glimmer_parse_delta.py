# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""parse_delta-level regression tests for the MuseGlimmer parsers.

These drive the UNIFIED parser-engine streaming API the serving layer actually
uses (``DelegatingParser.parse_delta``), NOT the ``extract_*_streaming`` methods
directly. This is the coverage that was missing when a live no-tools streaming
request leaked raw harmony framing into ``content``: the phase machine marked
``reasoning_ended=True`` at the prompt boundary (because ``is_reasoning_end`` on
a prompt with no ``to=self`` wrongly returned True), skipping the reasoning
phase for the whole generation.

Requires a real MuseGlimmer tokenizer; skipped if the checkpoint is unavailable.
"""

import json
import os

import pytest

CKPT = os.environ.get("MUSE_GLIMMER_CKPT", "")

pytestmark = pytest.mark.skipif(
    not os.path.isdir(CKPT), reason=f"MuseGlimmer checkpoint not found at {CKPT}"
)

_FRAMING = [
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "to=self",
    "to=user",
    "to=commentary",
    "<atem:",
]

PROMPT = "<|start|>user<|message|>hi<|eom|><|start|>assistant"


class _Req:
    tools = None
    tool_choice = None
    include_reasoning = True


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)


@pytest.fixture(scope="module")
def parser_cls():
    from vllm.parser import ParserManager

    return ParserManager.get_parser(
        tool_parser_name="muse_glimmer",
        reasoning_parser_name="muse_glimmer",
        enable_auto_tools=True,
    )


def _drive(parser_cls, tok, gen_text, req=None, chunk=1):
    """Feed token chunks through the serving parser."""
    from vllm.parser.abstract_parser import StreamState

    if req is None:
        req = _Req()
    parser = parser_cls(tok)
    parser._stream_state = StreamState()
    prompt_ids = tok.encode(PROMPT, add_special_tokens=False)
    gen_ids = tok.encode(gen_text, add_special_tokens=False)
    reasoning, content, tools = [], [], []
    for i in range(0, len(gen_ids), chunk):
        ids = gen_ids[i : i + chunk]
        dm = parser.parse_delta(
            tok.decode(ids),
            ids,
            req,
            prompt_token_ids=prompt_ids if i == 0 else None,
            finished=i + chunk >= len(gen_ids),
        )
        if dm is None:
            continue
        if getattr(dm, "reasoning", None):
            reasoning.append(dm.reasoning)
        if getattr(dm, "content", None):
            content.append(dm.content)
        for tc in getattr(dm, "tool_calls", None) or []:
            fn = tc.function
            name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
            args = (
                fn.get("arguments")
                if isinstance(fn, dict)
                else getattr(fn, "arguments", None)
            )
            tools.append((tc.index, name, args))
    return "".join(reasoning), "".join(content), tools


def _assert_no_framing(text):
    for f in _FRAMING:
        assert f not in text, f"framing {f!r} leaked: {text!r}"


def test_parse_delta_no_tools_reasoning_then_answer(parser_cls, tok):
    # The core regression: reasoning phase must stay active for a no-tools turn.
    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=self<|message|>Let me think step by step about the sum.<|eom|>"
        "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>",
    )
    _assert_no_framing(content)
    assert reasoning == "Let me think step by step about the sum.", repr(reasoning)
    assert content == "The answer is 42.", repr(content)
    assert tools == []


def test_parse_delta_content_only(parser_cls, tok):
    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=user<|message|>Just a direct answer.<|eot|>",
    )
    _assert_no_framing(content)
    assert content == "Just a direct answer.", repr(content)
    assert tools == []


@pytest.mark.parametrize("chunk", [1, 7, 10_000])
@pytest.mark.parametrize("call_tool", [False, True])
def test_commentary_survives_channel_changes(parser_cls, tok, chunk, call_tool):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "weather.get"}}],
    )
    raw = (
        " to=self<|message|>Plan.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking. <|eom|>"
    )
    if call_tool:
        raw += (
            "<|start|>assistant to=weather.get<|message|>"
            '<atem:function_calls><atem:invoke name="weather.get"></atem:invoke>'
            "</atem:function_calls><|eom|>"
        )
    else:
        raw += "<|start|>assistant to=user<|message|>Done.<|eot|>"
    content = "Checking. " if call_tool else "Checking. Done."
    names = ["weather.get"] if call_tool else []
    reasoning, parsed, calls = parser_cls(tok).parse(raw, request, True)
    assert (reasoning, parsed) == ("Plan.", content)
    assert [call.name for call in calls or []] == names
    reasoning, streamed, tools = _drive(parser_cls, tok, raw, request, chunk)
    assert (reasoning, streamed) == ("Plan.", content)
    assert [name for _, name, _ in tools] == names


def test_counts_only_self_reasoning(tok):
    from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser

    raw = (
        " to=self<|message|>Plan.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking.<|eom|>"
        "<|start|>assistant<|message|>Done.<|eot|>"
    )
    ids = tok.encode(raw, add_special_tokens=False)
    count = MuseGlimmerReasoningParser(tok).count_reasoning_tokens(ids)
    assert count == len(tok.encode("Plan.", add_special_tokens=False))


def test_parse_delta_tool_call(parser_cls, tok):
    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=self<|message|>I should read the hostname.<|eom|>"
        "<|start|>assistant to=read.read<|message|>"
        '<atem:function_calls>\n<atem:invoke name="read.read">\n'
        '<atem:parameter name="path">/etc/hostname</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>",
    )
    _assert_no_framing(content)
    assert reasoning == "I should read the hostname.", repr(reasoning)
    assert len(tools) == 1, tools
    idx, name, args = tools[0]
    assert idx == 0 and name == "read.read"
    assert json.loads(args) == {"path": "/etc/hostname"}


def test_parse_delta_truncated_cot_no_toolcall(parser_cls, tok):
    # Contemplated invoke inside an unterminated to=self block: no tool call,
    # no framing leak into content, partial reasoning recovered.
    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=self<|message|>Maybe I should call "
        '<atem:function_calls>\n<atem:invoke name="read.read">\n'
        '<atem:parameter name="path">/etc/hostname</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls> but wait",
    )
    _assert_no_framing(content)
    assert tools == [], f"contemplated invoke leaked as tool call: {tools}"
    assert "Maybe I should call" in reasoning, repr(reasoning)


def test_parse_delta_reasoning_suppressed_when_not_requested(parser_cls, tok):
    class _NoReasonReq:
        tools = None
        tool_choice = None
        include_reasoning = False

    reasoning, content, tools = _drive(
        parser_cls,
        tok,
        " to=self<|message|>secret thoughts<|eom|>"
        "<|start|>assistant to=user<|message|>Public answer.<|eot|>",
        req=_NoReasonReq(),
    )
    assert reasoning == "", repr(reasoning)  # suppressed
    assert content == "Public answer.", repr(content)
    _assert_no_framing(content)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
