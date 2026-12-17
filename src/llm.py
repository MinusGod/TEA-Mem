"""Async OpenAI-compatible LLM client with SHA-256 disk caching, retries, and concurrency control.

Configure endpoints and API keys via environment variables or a `.env` file at the
repository root (see `.env.example`):
  - Backbone (memory construction, query decomposition, answering):
      LLM_BACKBONE_URL, LLM_BACKBONE_MODEL (default: qwen3.8-flash), LLM_BACKBONE_API_KEY
  - Cross-source Judge (LLM-as-Judge evaluation):
      LLM_JUDGE_URL, LLM_JUDGE_MODEL (default: deepseek-v4.1-flash), LLM_JUDGE_API_KEY
  - Optional shared fallback key:
      LLM_API_KEY

All responses are cached on disk keyed by the SHA-256 hash of the request payload
to ensure deterministic, reproducible evaluation.
"""
import asyncio
import hashlib
import json
import os
import httpx

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_dotenv(path=None):
    """Lightweight `.env` loader (no extra dependency; never overrides existing env vars)."""
    env_path = path or os.path.join(ROOT_DIR, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_dotenv()

CACHE_DIR = os.environ.get(
    "LLM_CACHE_DIR",
    os.path.join(ROOT_DIR, "results", "llm_cache"),
)
os.makedirs(CACHE_DIR, exist_ok=True)

_DEFAULT_URL = "https://api.example.com/v1/chat/completions"
_SHARED_KEY = os.environ.get("LLM_API_KEY", "")

ENDPOINTS = {
    "qwen": dict(
        url=os.environ.get("LLM_BACKBONE_URL", _DEFAULT_URL),
        model=os.environ.get("LLM_BACKBONE_MODEL", "qwen3.8-flash"),
        api_key=os.environ.get("LLM_BACKBONE_API_KEY", _SHARED_KEY),
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "deepseek": dict(
        url=os.environ.get("LLM_JUDGE_URL", _DEFAULT_URL),
        model=os.environ.get("LLM_JUDGE_MODEL", "deepseek-v4.1-flash"),
        api_key=os.environ.get("LLM_JUDGE_API_KEY", _SHARED_KEY),
        extra={"chat_template_kwargs": {"thinking": True}},
    ),
}

_sems = {
    "qwen": asyncio.Semaphore(int(os.environ.get("LLM_SEM_QWEN", "8"))),
    "deepseek": asyncio.Semaphore(int(os.environ.get("LLM_SEM_DS", "6"))),
}
_client = None
_stats = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}

# Role assignment (cross-backbone robustness experiments swap these via set_roles)
BACKBONE = "qwen"
JUDGE = "deepseek"


def set_roles(backbone=None, judge=None):
    global BACKBONE, JUDGE
    if backbone:
        BACKBONE = backbone
    if judge:
        JUDGE = judge


def _key(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _validate_endpoint(who, ep):
    url = ep["url"]
    key = ep["api_key"]
    if "api.example.com" in url:
        raise RuntimeError(
            f"Endpoint '{who}' is still using placeholder URL ({url}). "
            "Copy `.env.example` to `.env` and set LLM_BACKBONE_URL / LLM_JUDGE_URL."
        )
    if not key or key.startswith("your-"):
        raise RuntimeError(
            f"API key for endpoint '{who}' is not configured. "
            "Set LLM_BACKBONE_API_KEY / LLM_JUDGE_API_KEY (or LLM_API_KEY) in `.env`."
        )


async def chat(messages, who="qwen", temperature=0.0, max_tokens=1024, use_cache=True,
               thinking=None):
    global _client
    ep = ENDPOINTS[who]
    extra = ep["extra"]
    if thinking is not None:
        kw = dict(extra.get("chat_template_kwargs", {}))
        if who == "deepseek":
            kw["thinking"] = bool(thinking)
        else:
            kw["enable_thinking"] = bool(thinking)
        extra = dict(extra)
        extra["chat_template_kwargs"] = kw
    payload = dict(
        model=ep["model"],
        messages=messages,
        stream=False,
        temperature=temperature,
        max_tokens=max_tokens,
        **extra,
    )
    k = _key(payload)
    cf = os.path.join(CACHE_DIR, k + ".json")
    if use_cache and os.path.exists(cf):
        _stats["cache_hits"] += 1
        with open(cf, encoding="utf-8") as f:
            return json.load(f)

    _validate_endpoint(who, ep)
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0))
    async with _sems[who]:
        err = "unknown error"
        for attempt in range(8):
            try:
                r = await _client.post(
                    ep["url"],
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {ep['api_key']}",
                        "Content-Type": "application/json",
                    },
                )
                if r.status_code == 200:
                    j = r.json()
                    msg = j["choices"][0]["message"]
                    out = {
                        "content": msg.get("content") or "",
                        "usage": j.get("usage", {}),
                    }
                    _stats["calls"] += 1
                    _stats["prompt_tokens"] += j.get("usage", {}).get("prompt_tokens", 0)
                    _stats["completion_tokens"] += j.get("usage", {}).get("completion_tokens", 0)
                    with open(cf, "w", encoding="utf-8") as f:
                        json.dump(out, f)
                    return out
                err = f"HTTP {r.status_code}: {r.text[:200]}"
            except Exception as e:
                err = repr(e)
                try:
                    await _client.aclose()
                except Exception:
                    pass
                _client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0))
            await asyncio.sleep(min(60, 3 * (attempt + 1)))
        raise RuntimeError(f"LLM call failed after retries: {err}")


async def chat_text(messages, **kw):
    out = await chat(messages, **kw)
    return out["content"].strip()


def stats():
    return dict(_stats)


def extract_json(text):
    """Robustly extract the first JSON object or array from LLM output."""
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) > 1:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
    try:
        return json.loads(text)
    except Exception:
        pass
    for op, cl in [("{", "}"), ("[", "]")]:
        i, j = text.find(op), text.rfind(cl)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except Exception:
                continue
    return None
