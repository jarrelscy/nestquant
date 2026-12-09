"""CPU test of the Anthropic adapter's tool_reference -> text conversion (VLLM_ANTHROPIC_TOOL_REF_AS_TEXT).

Claude Code (deferred tools) answers ToolSearch("select:TaskStop") with a tool_result whose content is
[{"type": "tool_reference", "tool_name": "TaskStop"}]. The overlay used to pass it through as a content part, the Ergo
renderer (vllm/renderers/ergo.py `_text`) raised "accept only text content parts" -> 400 -> client retry in another
form -> cold re-prefill (2026-12-08 11:24, 19:58, 2026-12-09 07:22).

Checks:
 1. conversion: tool_reference -> "Tool loaded: <name>\\nDescription: ...\\nInput schema: <json>", unknown tool -> name
    only, extra text kept, nothing else in the request changes
 2. requests without tool_reference: to_chat_completion_request output byte-identical with the flag on and off
 3. flag off: old passthrough (and the Ergo renderer still rejects it = the bug)
 4. Ergo renderer (real tokenizer): the tool_reference conversation renders; deferred tools are in the tool block
    (renderer ignores defer_loading); the turn-N prompt starts with the full turn-(N-1) prompt token for token, also
    when the client un-defers the tool (defer_loading dropped / tool_addition) on turn N
 5. tool-call grammar (ergo structural tag) covers the deferred tool

Run in a throwaway container from the serving image, no GPU, no network:
  docker run --rm --network none --entrypoint python3 \\
    -v $PWD/overlays/anthropic/serving.py:/usr/local/lib/python3.14/dist-packages/vllm/entrypoints/anthropic/serving.py:ro \\
    -v $PWD/test_toolref_cpu.py:/t.py:ro -v /pool/jarrelscy/models/Ergo-mxfp4/tokenizer.model:/tok/tokenizer.model:ro \\
    -e ERGO_TOKENIZER=/tok/tokenizer.model vllm/vllm-openai:amazon-fmr-ergo /t.py
"""
import copy
import json
import os
import sys

from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages as S

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name}{(': ' + extra) if extra else ''}")


def convert(body, flag="1"):
    os.environ["VLLM_ANTHROPIC_TOOL_REF_AS_TEXT"] = flag
    return S.to_chat_completion_request(AnthropicMessagesRequest.model_validate(copy.deepcopy(body)))


def msgs(req):
    return [dict(m) for m in req.messages]


TASKSTOP_SCHEMA = {"type": "object", "properties": {"task_id": {"type": "string", "description": "Task id"}},
                   "required": ["task_id"], "additionalProperties": False}
TOOLS = [
    {"name": "Bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "ToolSearch", "description": "Load deferred tools. Use select:<name>.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "TaskStop", "description": "Stop a running background task — by id.", "input_schema": TASKSTOP_SCHEMA,
     "defer_loading": True},
]
SYSTEM = [{"type": "text", "text": "You are Claude Code."}]
TURN_A = [  # ... user asks, model calls ToolSearch, client answers with a tool_reference
    {"role": "user", "content": [{"type": "text", "text": "Stop task t1."}]},
    {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "Need TaskStop; it is deferred.", "signature": "x"},
        {"type": "tool_use", "id": "toolu_1", "name": "ToolSearch", "input": {"query": "select:TaskStop"}}]},
    {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "tool_reference", "tool_name": "TaskStop"}]}]},
]
TURN_B = TURN_A + [  # ... next turn: the model calls the loaded tool, client sends its result
    {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "Now call it.", "signature": "y"},
        {"type": "tool_use", "id": "toolu_2", "name": "TaskStop", "input": {"task_id": "t1"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "content": "Stopped t1."}]},
]


def body(messages, tools=TOOLS):
    return {"model": "ergo-nq", "max_tokens": 1024, "system": SYSTEM, "tools": tools, "messages": messages,
            "stream": True}


# 1. conversion
req = convert(body(TURN_A))
tool_msgs = [m for m in msgs(req) if m["role"] == "tool"]
expect = ("Tool loaded: TaskStop\nDescription: Stop a running background task — by id.\nInput schema: "
          + json.dumps(TASKSTOP_SCHEMA, ensure_ascii=False, separators=(",", ":")))
check("1a tool_reference -> text with description + schema", tool_msgs[-1]["content"] == expect,
      repr(tool_msgs[-1]["content"]))
off = convert(body(TURN_A), "0")
on_m, off_m = msgs(req), msgs(off)
check("1b only the tool_reference message differs",
      len(on_m) == len(off_m) and [i for i, (a, b) in enumerate(zip(on_m, off_m)) if a != b] == [len(on_m) - 1])
check("1c tools / tool_choice unchanged (deferred tool still declared)",
      [t.model_dump() for t in req.tools] == [t.model_dump() for t in off.tools] and req.tool_choice == off.tool_choice
      and "TaskStop" in [t.function.name for t in req.tools])
mixed = copy.deepcopy(TURN_A)
mixed[-1]["content"][0]["content"] = [{"type": "tool_reference", "tool_name": "TaskStop"},
                                      {"type": "tool_reference", "tool_name": "NoSuchTool"},
                                      {"type": "text", "text": "2 tools loaded"}]
m = msgs(convert(body(mixed)))[-1]["content"]
check("1d several refs + unknown tool + text", m == expect + "\n\nTool loaded: NoSuchTool\n\n2 tools loaded", repr(m))
noschema_tools = copy.deepcopy(TOOLS)
noschema_tools[2]["description"] = None
m = msgs(convert(body(TURN_A, noschema_tools)))[-1]["content"]
check("1e no description", m.startswith("Tool loaded: TaskStop\nInput schema: {"), repr(m))

# 2. byte-identical without tool_reference
plain = copy.deepcopy(TURN_A)
plain[-1]["content"][0]["content"] = [{"type": "text", "text": "No matching tools"}]
plain2 = [plain[0], {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
          {"role": "user", "content": "<total_tokens>5 tokens left</total_tokens> more"}]
for i, b in enumerate((body(plain), body(plain2), body(TURN_A[:1]), body(TURN_A[:1], None))):
    check(f"2.{i} no tool_reference: flag on == flag off (byte-identical)",
          convert(b, "1").model_dump_json(exclude={"request_id"})  # request_id is random per request
          == convert(b, "0").model_dump_json(exclude={"request_id"}))

# 3. flag off = old passthrough
check("3a flag off keeps the tool_reference part",
      off_m[-1]["content"] == [{"type": "tool_reference", "name": "TaskStop"}], repr(off_m[-1]["content"]))

# 4./5. Ergo renderer + grammar (needs the tokenizer)
tok_path = os.environ.get("ERGO_TOKENIZER")
if not tok_path:
    print("SKIP 4/5: set ERGO_TOKENIZER=<tokenizer.model>")
else:
    from vllm.renderers.ergo import encode_ergo_messages
    from vllm.tokenizers.ergo import ErgoTokenizer

    tok = ErgoTokenizer(tok_path)

    def render(r):
        return encode_ergo_messages(msgs(r), tok, tools=[t.model_dump() for t in r.tools] if r.tools else None)

    try:
        render(off)
        check("3b flag off: renderer rejects tool_reference (the bug)", False)
    except ValueError as e:
        check("3b flag off: renderer rejects tool_reference (the bug)", "only text content parts" in str(e), str(e))
    ids_a = render(req)
    check("4a tool_reference conversation renders", len(ids_a) > 0, f"{len(ids_a)} tokens")
    text_a = tok.decode(ids_a)
    sys_turn = text_a.split("Stop task t1.")[0]
    check("4b deferred TaskStop declared in the system tool block", '"name":"TaskStop"' in sys_turn)
    check("4c loaded-tool text in the CodeExecutor turn", "Tool loaded: TaskStop" in text_a.split("Stop task t1.")[1])
    for label, tools_b, extra in (
        ("same tools", TOOLS, None),
        ("TaskStop un-deferred in tools", [*TOOLS[:2], {k: v for k, v in TOOLS[2].items() if k != "defer_loading"}], None),
    ):
        ids_b = render(convert(body(TURN_B, tools_b)))
        check(f"4d turn N prompt starts with the turn N-1 prompt ({label})", ids_b[:len(ids_a)] == ids_a,
              f"{len(ids_a)} / {len(ids_b)} tokens")
    # the tool block is identical whether TaskStop is deferred or not (renderer drops defer_loading)
    ids_nodefer = render(convert(body(TURN_A, [*TOOLS[:2], {k: v for k, v in TOOLS[2].items() if k != "defer_loading"}])))
    check("4e defer_loading does not change rendered tokens", ids_nodefer == ids_a)

    from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag
    from vllm.tool_parsers.tool_strict_level import ToolStrictLevel

    try:
        tag = get_model_structural_tag(model="ergo", tools=req.tools, tool_choice=req.tool_choice, reasoning=True,
                                       strict_level=ToolStrictLevel.FUNCTION)
        dumped = tag.model_dump_json() if hasattr(tag, "model_dump_json") else json.dumps(tag, default=str)
        check("5 ergo structural tag (tool-call grammar) allows TaskStop",
              '"TaskStop"' in dumped or "TaskStop" in dumped, f"{len(dumped)} chars")
    except Exception as e:  # noqa: BLE001
        check("5 ergo structural tag (tool-call grammar) allows TaskStop", False, f"{type(e).__name__}: {e}")

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
