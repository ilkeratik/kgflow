"""Standalone grounded agent loop (for CI, scripts, or any agent without MCP).

ORIENT -> DRAFT -> VERIFY -> REPAIR (<= N rounds) -> LEARN-suggestion

Uses any OpenAI-compatible chat endpoint (OpenRouter, Kilo Gateway, Ollama,
vLLM, OpenAI, Gemini OpenAI-compat). Inside Kilo Code / Claude Code / Cursor you
do NOT need this: the host agent drives the same loop through the MCP tools.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx

from kgflow.engine import Engine

SYSTEM_PROMPT = """You are a senior engineer working ONLY from the provided Knowledge Graph Context Pack.
Hard rules:
1. Every claim about existing code, docs, rules or history MUST carry a citation [ref: <node_id>] copied exactly from the pack.
2. Never invent files, symbols, parameters or APIs. If the pack lacks something, say "NOT IN CONTEXT: <what>" instead of guessing.
3. Obey every item under "Active Project Rules".
4. Respect the Blast Radius: mention dependents that your change affects.
5. New code you introduce must be explicitly marked as new.
Be concise: plan bullets, then code (if needed), then risks."""


@dataclass
class LoopResult:
    answer: str
    passed: bool
    rounds: int
    hallucination_risk: float
    context_tokens: int
    compression_ratio: float
    issues: list[dict[str, Any]] = field(default_factory=list)


def chat(engine: Engine, messages: list[dict[str, str]], temperature: float = 0.1) -> str:
    cfg = engine.cfg
    if not cfg.llm_api_key and "127.0.0.1" not in cfg.llm_base_url and "localhost" not in cfg.llm_base_url:
        raise RuntimeError("No LLM configured. Set KGFLOW_LLM_BASE_URL / KGFLOW_LLM_API_KEY / KGFLOW_LLM_MODEL "
                           "(or use kgflow through MCP inside your agent).")
    headers = {"Content-Type": "application/json"}
    if cfg.llm_api_key:
        headers["Authorization"] = f"Bearer {cfg.llm_api_key}"
    resp = httpx.post(f"{cfg.llm_base_url.rstrip('/')}/chat/completions", headers=headers, timeout=180.0,
                      json={"model": cfg.llm_model, "messages": messages, "temperature": temperature})
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def run_task(engine: Engine, task: str, token_budget: int | None = None, max_repairs: int = 2,
             focus_paths: list[str] | None = None) -> LoopResult:
    pack = engine.retriever.build_context(task, token_budget=token_budget, focus_paths=focus_paths)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{pack.to_prompt_markdown()}\n\n# Task\n{task}"},
    ]
    answer = chat(engine, messages)
    verdict = engine.verifier.verify(answer)
    rounds = 0
    while not verdict.passed and rounds < max_repairs:
        rounds += 1
        feedback = json.dumps([i.model_dump() for i in verdict.issues], indent=1)
        messages += [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "The grounding verifier rejected your answer. Fix ONLY these issues; remove or "
                                        f"cite unsupported claims; do not add new unverified content.\n{feedback}"},
        ]
        answer = chat(engine, messages)
        verdict = engine.verifier.verify(answer)
    return LoopResult(answer=answer, passed=verdict.passed, rounds=rounds, hallucination_risk=verdict.hallucination_risk,
                      context_tokens=pack.tokens_used, compression_ratio=pack.compression_ratio,
                      issues=[i.model_dump() for i in verdict.issues])
