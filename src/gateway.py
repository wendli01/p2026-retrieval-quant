"""OpenAI-compatible chat client for the RAG test's generator and judge (E28 gen28.py / judge28.py, E37).

The experiments called a hosted generator and judge through an institutional LLM gateway. Nothing about that gateway
is part of this repository: endpoint and key come from the environment, or from a local `.env` file the user supplies
(never printed, logged or written anywhere):

  LLM_BASE_URL   base URL of an OpenAI-compatible API (with or without the trailing /v1)
  LLM_API_KEY    bearer token

Requests as run: one user message, temperature 0; generator max_tokens 64, judge max_tokens 1024 with an optional
`reasoning_effort` ("low" in E28/E37). The generator was RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8, the judge
gpt-oss-120b; any OpenAI-compatible deployment of the same models can stand in.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

ENV_ALIASES = {"LLM_BASE_URL": ("LLM_BASE_URL",), "LLM_API_KEY": ("LLM_API_KEY",)}


def _dotenv(path: Path) -> dict:
    d = {}
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$", line)
            if m:
                d[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return d


def endpoint(dotenv: str | Path | None = None) -> tuple[str, str]:
    """(base URL ending in /v1, key) from the environment, else from `dotenv` (default ./.env). Raises if missing."""
    env = {**_dotenv(Path(dotenv) if dotenv else Path(".env")), **os.environ}
    vals = {}
    for k, names in ENV_ALIASES.items():
        vals[k] = next((env[n] for n in names if env.get(n)), None)
        if not vals[k]:
            raise SystemExit(f"{k} is not set (environment or .env); the RAG test needs an OpenAI-compatible endpoint")
    base = vals["LLM_BASE_URL"].rstrip("/")
    return (base if base.endswith("/v1") else base + "/v1"), vals["LLM_API_KEY"]


def chat(base: str, key: str, model: str, prompt: str, max_tokens: int = 64, effort: str | None = None,
         timeout: int = 180) -> dict:
    """One chat-completions request at temperature 0; returns the parsed JSON response."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def text_of(resp: dict) -> str:
    return (resp["choices"][0]["message"].get("content") or "").strip()
