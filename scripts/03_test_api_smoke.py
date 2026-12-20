"""
Step 3: 1-minute Dual-API Smoke Test for DeepSeek V4.1 Flash (Tongji AGI or DeepSeek Official).
Verifies:
  1) Explicit thinking mode and max reasoning effort
  2) Multi-turn Function Calling + `reasoning_content` echo (the critical DeepSeek V4.1 Flash check!)

Usage:
    E:\MSagent\.conda\python.exe scripts/03_test_api_smoke.py --provider tongji
    E:\MSagent\.conda\python.exe scripts/03_test_api_smoke.py --provider deepseek
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.llm_client import DualAPIClient, extract_reasoning_content, message_to_history_dict


DEMO_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_candidate_mass",
            "description": "Look up exact neutral mass for a candidate compound ID.",
            "parameters": {
                "type": "object",
                "properties": {"cid": {"type": "string"}},
                "required": ["cid"],
            },
        },
    }
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test Tongji AGI or DeepSeek Official API.")
    parser.add_argument("--provider", choices=["tongji", "deepseek"], default=None, help="Override API_PROVIDER in .env")
    args = parser.parse_args()

    client = DualAPIClient(provider_override=args.provider)
    cfg = client.config
    print(f"Testing provider='{cfg.provider}' | thinking=enabled | model={cfg.model} | reasoning_effort={cfg.reasoning_effort}")

    # Test 1: Multi-turn tool call + reasoning_content replay
    messages = [
        {"role": "system", "content": "You are a mass spectrometry assistant. Use tools when asked."},
        {"role": "user", "content": "Please call lookup_candidate_mass for cid='2256' and then tell me the mass."},
    ]

    print("\n[Turn 1] Sending tool-calling request...")
    resp1, usage1 = client.chat_completion(messages=messages, tools=DEMO_TOOLS, tool_choice="auto")
    msg1 = resp1.choices[0].message
    rc1 = extract_reasoning_content(msg1)
    print(f"  OK ({usage1['latency_sec']}s, tokens={usage1['total_tokens']})")
    print(f"  reasoning_content present: {rc1 is not None} (len={len(rc1) if rc1 else 0})")
    print(f"  tool_calls count: {len(msg1.tool_calls) if msg1.tool_calls else 0}")

    if resp1.choices[0].finish_reason != "tool_calls" or not rc1 or len(msg1.tool_calls or []) != 1:
        raise SystemExit("Expected a complete thinking response with one tool call")
    fn = msg1.tool_calls[0].function
    if fn.name != "lookup_candidate_mass" or json.loads(fn.arguments) != {"cid": "2256"}:
        raise SystemExit("Incorrect tool call or candidate identifier")

    # Append assistant message preserving reasoning_content verbatim
    messages.append(message_to_history_dict(msg1))
    tc = msg1.tool_calls[0]
    print(f"  Tool requested: {tc.function.name}({tc.function.arguments})")

    messages.append(
        {
            "role": "tool",
            "tool_call_id": tc.id,
            "content": json.dumps({"cid": "2256", "name": "Atrazine", "neutral_mass": 215.09377}),
        }
    )

    print("\n[Turn 2] Echoing reasoning_content + tool result back to API...")
    resp2, usage2 = client.chat_completion(messages=messages, tools=DEMO_TOOLS, tool_choice="auto")
    msg2 = resp2.choices[0].message
    print(f"  OK ({usage2['latency_sec']}s, tokens={usage2['total_tokens']})")
    if resp2.choices[0].finish_reason != "stop" or msg2.tool_calls or "215.09377" not in (msg2.content or ""):
        raise SystemExit("Missing or truncated answer or incorrect mass")
    print(f"  Verified 215.09377 Da with {cfg.max_tokens} tokens available per turn.")
    print("\nSMOKE TEST PASSED! Multi-turn Function Calling + reasoning_content replay works cleanly.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        from src.records import error_label
        raise SystemExit(error_label(exc)) from None
