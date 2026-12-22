#!/usr/bin/env python3
"""cu-local: run OpenAI Codex Computer Use on your Mac with your own model.

Drives the Computer Use plugin from your installed ChatGPT.app with any
self-hosted model behind an OpenAI-compatible endpoint (vLLM, SGLang,
llama.cpp, Ollama, LM Studio, ...). Endpoints that only speak Chat
Completions are bridged by a built-in Responses-API shim.

Not affiliated with or endorsed by OpenAI. cu-local ships none of OpenAI's
code; it reads your local ChatGPT.app installation at runtime.

Python 3.9+, standard library only.  https://github.com/puretensor/cu-local
"""
import argparse
import contextlib
import glob
import hashlib
import http.server
import io
import itertools
import json
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import urllib.parse
import uuid
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

__version__ = "1.1.45"

# --------------------------------------------------------------------------- paths

HOME = os.path.expanduser("~")
STATE = os.environ.get("CU_LOCAL_HOME", os.path.join(HOME, ".cu-local"))
APP = os.environ.get("CU_CHATGPT_APP", "/Applications/ChatGPT.app")
SRC_CODEX_HOME = os.environ.get("CU_SOURCE_CODEX_HOME", os.path.join(HOME, ".codex"))
USER_CONFIG = os.path.join(STATE, "config.json")

# Codex's own catalog entries we clone instructions from, best first.
PREFERRED_PROFILES = ["gpt-6.1-sol", "gpt-6-sol", "gpt-6.1-terra", "gpt-5.6-sol", "gpt-6-astra"]

# Feature flags that strip Codex down to the computer-use tool. Unknown keys are
# ignored by Codex, so the list can carry names from several Codex versions.
SLIM_FEATURES = {
    "shell_tool": False,
    "goals": False,
    "collaboration_modes": False,
    "default_mode_request_user_input": False,
    "view_image": False,
    "multi_agent": False,
    "multi_agent_v2": False,
    "apply_patch_freeform": False,
    "skip_host_skill_discovery": True,
    "skill_search": False,
    "omit_skill_descriptions": True,
    "image_generation": False,
}

# model_messages sections that only matter for OpenAI-hosted multi-agent/guardian modes.
DROP_MODEL_MESSAGES = ("multi_agent", "guardian_v2", "auto_review", "token_budget", "collaboration_modes")


def die(msg: str, code: int = 1) -> None:
    sys.stderr.write("cu-local: " + msg.rstrip() + "\n")
    sys.exit(code)


def info(msg: str) -> None:
    sys.stderr.write("cu-local: " + msg + "\n")


def codex_binary() -> str:
    explicit = os.environ.get("CU_CODEX")
    if explicit:
        return explicit
    return os.path.join(APP, "Contents/Resources/codex-cli/bin/codex")


def executable_file(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def load_user_config() -> Dict[str, Any]:
    try:
        with open(USER_CONFIG) as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise ValueError("expected a JSON object")
        return cfg
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        die("cannot read %s: %s" % (USER_CONFIG, e))


@contextlib.contextmanager
def edit_user_config() -> Iterator[Dict[str, Any]]:
    os.makedirs(STATE, exist_ok=True)
    # Lock a stable inode. The config inode itself changes at each atomic replace.
    with open(USER_CONFIG + ".lock", "a") as lock:
        # Windows has no fcntl, and some network file systems cannot lock. Then two commands that save at the same
        # moment can lose one of the changes, which is better than not running.
        with contextlib.suppress(ImportError, OSError):
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        cfg = load_user_config()
        yield cfg
        _write_atomic(USER_CONFIG, json.dumps(cfg, indent=2, sort_keys=True))


# --------------------------------------------------------------------------- plugin + catalog

def find_plugin_manifest(src_home: str = SRC_CODEX_HOME) -> str:
    cache = os.path.join(src_home, "plugins", "cache")
    found = glob.glob(os.path.join(cache, "*", "unified-computer-use", "*", ".mcp.json"))
    if not found:
        raise FileNotFoundError(
            "Computer Use plugin not found under %s/plugins. Open ChatGPT.app, enable "
            "Computer Use once, then retry." % src_home)
    bundled = os.path.join(cache, "openai-bundled", "")
    return max(found, key=lambda path: (os.path.getmtime(path), path.startswith(bundled)))


def load_cua_server(manifest_path: str) -> Dict[str, Any]:
    with open(manifest_path) as f:
        data = json.load(f)
    servers = data.get("mcpServers") or {}
    srv = servers.get("cua_repl")
    if not srv or "command" not in srv:
        raise ValueError("unrecognised plugin manifest %s: no mcpServers.cua_repl" % manifest_path)
    return srv


def pick_profile(models: List[Dict[str, Any]], preferred: Iterable[str] = PREFERRED_PROFILES) -> Dict[str, Any]:
    usable = [m for m in models if isinstance(m, dict)
              and (m.get("base_instructions") or isinstance(m.get("model_messages"), dict) and m["model_messages"])]
    by_slug = {m.get("slug"): m for m in usable}
    for slug in preferred:
        if slug in by_slug:
            return by_slug[slug]
    for m in usable:
        if m.get("tool_mode"):  # which marks Codex's agent models; build_catalog_entry sets its own value
            return m
    raise ValueError("no usable model profile in Codex's model cache")


def build_catalog_entry(base: Dict[str, Any], model: str, context: int, text_only: bool,
                        allow_shell: bool = False) -> Dict[str, Any]:
    """Clone a Codex model profile for a self-hosted model.

    Keeps the instructions template (it measurably cuts the number of steps) and
    switches everything that depends on OpenAI's servers off.
    """
    m = json.loads(json.dumps(base))  # deep copy
    msgs = m.get("model_messages")
    if isinstance(msgs, dict):
        for k in DROP_MODEL_MESSAGES:
            msgs.pop(k, None)
    elif not m.get("base_instructions"):
        raise ValueError("model profile has neither model_messages nor base_instructions")
    m.update({
        "slug": model,
        "display_name": model,
        "description": "self-hosted model via cu-local",
        "visibility": "list",
        "supported_in_api": True,
        "priority": 0,
        "additional_speed_tiers": [],
        "service_tiers": [],
        "availability_nux": None,
        "upgrade": None,
        # OpenAI-only machinery a third-party server cannot honour:
        "tool_mode": "direct",              # code_mode_only needs OpenAI's runtime
        "supports_search_tool": False,      # server-side tool_search
        "use_responses_lite": False,
        "supports_reasoning_effort_updates": False,
        "experimental_supported_tools": [],
        "include_skills_usage_instructions": False,
        "include_plugin_usage_instructions": False,
        "include_apps_usage_instructions": False,
        "context_window": int(context),
        "max_context_window": int(context),
        "effective_context_window_percent": 90,
        "auto_compact_token_limit": int(context * 0.8),
        "truncation_policy": {"mode": "tokens", "limit": min(10000, max(2000, context // 8))},
        "input_modalities": ["text"] if text_only else ["text", "image"],
    })
    # Codex rejects null for these; absent means "not offered".
    drop = ["multi_agent_version", "multi_agent_reasoning_effort", "web_search_tool_type"]
    if not allow_shell:
        drop.append("apply_patch_tool_type")
    for k in drop:
        m.pop(k, None)
    return m


def load_model_cache(src_home: str = SRC_CODEX_HOME) -> List[Dict[str, Any]]:
    path = os.path.join(src_home, "models_cache.json")
    try:
        with open(path) as f:
            data = json.load(f)
    except OSError:
        raise FileNotFoundError(
            "%s not found. Sign in to ChatGPT.app and open Codex once so it caches its model list." % path)
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list) or not models:
        raise ValueError("unrecognised model cache format in %s" % path)
    return models


# --------------------------------------------------------------------------- codex home

def toml_str(s: str) -> str:
    """TOML basic string. JSON escaping is valid TOML except for DEL and lone surrogates."""
    s = s.encode("utf-8", "replace").decode("utf-8")  # lone surrogates -> "?"
    return json.dumps(s, ensure_ascii=False).replace("\x7f", "\\u007f")


def toml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return toml_str(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_val(x) for x in v) + "]"
    raise TypeError("cannot encode %r as TOML" % (v,))


def render_codex_config(cua: Dict[str, Any], *, model: str, base_url: str, effort: str,
                        catalog_path: str, api_key_env: Optional[str], allow_shell: bool,
                        idle_timeout_ms: int) -> str:
    L = [
        "# Generated by cu-local %s on every run. Do not edit." % __version__,
        'model_provider = "cu_local"',
        "model = %s" % toml_str(model),
        "model_reasoning_effort = %s" % toml_str(effort),
        "model_catalog_json = %s" % toml_str(catalog_path),
        'model_verbosity = "low"',
        'approval_policy = "never"',
        # The shell tool is removed (unless --allow-shell), so the only capability
        # the model has is the Computer Use plugin, which asks per app.
        'sandbox_mode = "danger-full-access"',
        'web_search = "disabled"',
        "",
        "[features]",
    ]
    for k, v in SLIM_FEATURES.items():
        if allow_shell and k in ("shell_tool", "apply_patch_freeform"):
            continue
        L.append("%s = %s" % (k, toml_val(v)))
    L += [
        "",
        "[analytics]",
        "enabled = false",
        "",
        "[model_providers.cu_local]",
        'name = "cu-local"',
        "base_url = %s" % toml_str(base_url),
        'wire_api = "responses"',
        "stream_idle_timeout_ms = %d" % idle_timeout_ms,
        "request_max_retries = 2",
        "stream_max_retries = 2",
    ]
    if api_key_env:
        L.append("env_key = %s" % toml_str(api_key_env))
    L += [
        "",
        "[mcp_servers.cua_repl]",
        "command = %s" % toml_str(cua["command"]),
        "args = %s" % toml_val([str(a) for a in cua.get("args", [])]),
        "startup_timeout_sec = %d" % int(cua.get("startup_timeout_sec", 120)),
    ]
    if cua.get("enabled_tools"):
        L.append("enabled_tools = %s" % toml_val(list(cua["enabled_tools"])))
    if cua.get("env_vars"):
        L.append("env_vars = %s" % toml_val(list(cua["env_vars"])))
    env = cua.get("env") or {}
    if env:
        L += ["", "[mcp_servers.cua_repl.env]"]
        L += ["%s = %s" % (toml_str(str(k)), toml_str(str(v))) for k, v in env.items()]
    return "\n".join(L) + "\n"


def screen_locked() -> Optional[bool]:
    """True if the macOS login session's screen is locked (Computer Use then sees no windows)."""
    if sys.platform != "darwin":
        return None
    import plistlib
    try:
        out = subprocess.run(["ioreg", "-n", "Root", "-d1", "-a"], capture_output=True, timeout=10).stdout
        data = plistlib.loads(out)
    except Exception:  # noqa: BLE001
        return None

    def find(o: Any) -> Optional[bool]:
        if isinstance(o, dict):
            if "CGSSessionScreenIsLocked" in o:
                return bool(o["CGSSessionScreenIsLocked"])
            for v in o.values():
                r = find(v)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = find(v)
                if r is not None:
                    return r
        return None
    found = find(data)
    return False if found is None else found


# --------------------------------------------------------------------------- HTTP helpers

class Redirected(urllib.error.URLError):
    """The server answered with a redirect that must not be followed."""


class EndpointRedirectHandler(urllib.request.HTTPRedirectHandler):
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302  # Python 3.9 has no 308

    @staticmethod
    def origin(url: str) -> Tuple[str, Optional[str], Optional[int]]:
        parts = urllib.parse.urlsplit(url)
        port = parts.port if parts.port is not None else {"http": 80, "https": 443}.get(parts.scheme)
        return parts.scheme, parts.hostname, port

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = self.origin(req.full_url), self.origin(newurl)
        # 303 asks for a GET of the result, as hosts such as Modal do for slow requests.
        if (req.get_method() == "POST" and code != 303) or (old[0], new[0], new[1]) == ("http", "https", old[1]):
            # urllib would resend a POST without its body, and a GET without the key: a 405 or 401 that explains nothing.
            raise Redirected("the server redirects to %s (if it has moved there, change the endpoint URL)" % newurl)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and old != self.origin(redirected.full_url):
            redirected.remove_header("Authorization")
        return redirected


LOOPBACK = ("localhost", "127.0.0.1", "::1")


def open_endpoint(req: urllib.request.Request, timeout: float) -> Any:
    handlers: List[Any] = [EndpointRedirectHandler()]
    if urllib.parse.urlsplit(req.full_url).hostname in LOOPBACK:
        handlers.append(urllib.request.ProxyHandler({}))  # no proxy can reach a server on this machine
    return urllib.request.build_opener(*handlers).open(req, timeout=timeout)


def redact(text: str, *secrets: Optional[str]) -> str:
    """Remove credentials from server text before it is shown, logged or returned."""
    for sec in secrets:
        if sec and len(sec) >= 8:
            text = text.replace(sec, "[redacted]")
        elif sec:
            # A placeholder such as "x" or "ollama" is in ordinary text too, so hide it only where it is named as the key.
            text = re.sub(r"(?i:(bearer\s+|api[ _-]?key(?:\s+provided)?[\"'=: ]+))%s(?!\w)" % re.escape(sec), r"\1[redacted]", text)
    return re.sub(r"(?i)(bearer\s+|api[_-]?key[\"'=: ]+)[A-Za-z0-9._\-]{8,}", r"\1[redacted]", text)


def http_json(url: str, body: Optional[Dict[str, Any]] = None, timeout: float = 30,
              api_key: Optional[str] = None) -> Tuple[int, Any]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with open_endpoint(req, timeout=timeout) as r:
            raw = r.read()
            code = r.status
    except urllib.error.HTTPError as e:
        with e:
            raw, code = e.read(), e.code
    try:
        return code, json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return code, raw.decode("utf-8", "replace")


def error_text(data: Any, key: Optional[str] = None) -> str:
    """What a server's error reply says, on one short line and without the API key."""
    if isinstance(data, dict):
        data = data.get("error") or data.get("detail") or data.get("message") or data
        if isinstance(data, dict):
            data = data.get("message") or data
    return " ".join(redact(str(data), key).split())[:200]  # cut last: a cut key would not be recognised


def list_models(base_url: str, api_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """The models a server lists. RuntimeError means that it answered with something else."""
    code, data = http_json(base_url.rstrip("/") + "/models", timeout=15, api_key=api_key)
    if code != 200:
        raise RuntimeError("GET %s/models returned %s: %s" % (base_url, code, error_text(data, api_key)))
    entries = data.get("data", data) if isinstance(data, dict) else data
    if entries is None:
        entries = []  # Ollama before 0.40.16, when it has no models
    if not isinstance(entries, list):
        raise RuntimeError("GET %s/models returned no list of models" % base_url)
    return [m for m in entries if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"].strip()]


def detect_context(models: List[Dict[str, Any]], model: str) -> Optional[int]:
    """Serving context window as advertised by /v1/models (vLLM, SGLang, llama.cpp, LM Studio)."""
    # A server that lists one model answers any name with it, or refuses the name.
    for m in [m for m in models if m.get("id") == model] or (models if len(models) == 1 else []):
        meta = m.get("meta") or {}
        # Serving limits first; llama.cpp's n_ctx_train is only the training length.
        for v in (m.get("max_model_len"), m.get("context_length"), m.get("context_window"),
                  m.get("n_ctx"), meta.get("n_ctx"), meta.get("n_ctx_train")):
            if isinstance(v, int) and v > 0:
                return v
    return None


# --------------------------------------------------------------------------- Responses -> Chat shim

SEP = "__"  # namespace separator for flattened tool names


def _flat(ns: Optional[str], name: str) -> str:
    flat = "%s%s%s" % (ns, SEP, name) if ns else name
    if len(flat) <= 64:
        return flat
    return flat[:47] + "_" + hashlib.sha256(flat.encode()).hexdigest()[:16]


def _text_of(parts: Any) -> str:
    if isinstance(parts, str):
        return parts
    out = []
    for p in parts or []:
        if isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text", "reasoning_text", "summary_text", "refusal"):
            out.append(p.get("text") or p.get("refusal") or "")
    return "".join(out)


def _image_url(p: Dict[str, Any]) -> Optional[str]:
    u = p.get("image_url")
    if isinstance(u, dict):
        u = u.get("url")
    return u if isinstance(u, str) and u else None


def _user_content(parts: Any, text_only: bool) -> Any:
    if isinstance(parts, str):
        return parts
    out: List[Dict[str, Any]] = []
    for p in parts or []:
        if not isinstance(p, dict):
            continue
        t = p.get("type")
        if t in ("input_text", "output_text", "text"):
            out.append({"type": "text", "text": p.get("text") or ""})
        elif t == "input_image":
            url = _image_url(p)
            if url and not text_only:
                out.append({"type": "image_url", "image_url": {"url": url}})
            else:
                out.append({"type": "text", "text": "[image omitted: text-only model]"})
        elif t == "input_file":
            out.append({"type": "text", "text": "[file omitted]"})
    if all(x["type"] == "text" for x in out):
        return "".join(x["text"] for x in out)
    return out


def _follow_ref(branch: Dict[str, Any], root: Dict[str, Any], followed: Tuple[str, ...]) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """Fill in a branch that is a reference into the same schema, as pydantic writes its unions."""
    while isinstance(branch.get("$ref"), str) and branch["$ref"].startswith("#/"):
        ref = branch["$ref"]
        target: Any = root
        for key in urllib.parse.unquote(ref[2:]).split("/"):
            target = target.get(key.replace("~1", "/").replace("~0", "~")) if isinstance(target, dict) else None
        if ref in followed or not isinstance(target, dict):
            # a cycle, or a reference to nothing: only what is written next to it counts
            return {k: v for k, v in branch.items() if k != "$ref"}, followed
        followed += (ref,)
        branch = dict(target, **{k: v for k, v in branch.items() if k != "$ref"})
    return branch, followed


def flatten_schema(schema: Dict[str, Any], root: Optional[Dict[str, Any]] = None,
                   followed: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """Some upstreams reject oneOf/anyOf/allOf at the top level of a tool schema. Merge the branches
    into one object schema: properties are unioned; a field stays required only if every oneOf/anyOf
    branch requires it (allOf: if any does). Every call that uses only arguments its branch lists
    still fits. A oneOf/anyOf branch that merely tolerates an argument does not count: that would
    turn its schema into {} and hide the type from the model.

    root and followed are for the recursion: references start at the whole schema, and can form a cycle."""
    root = schema if root is None else root
    keys = [k for k in ("oneOf", "anyOf", "allOf") if isinstance(schema.get(k), list)]
    if not keys:
        return schema
    def refers_to_removed_branch(value: Any) -> bool:
        if isinstance(value, dict):
            ref = value.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/") and ref[2:].split("/", 1)[0] in keys:
                return True
            return any(refers_to_removed_branch(v) for v in value.values())
        return isinstance(value, list) and any(refers_to_removed_branch(v) for v in value)

    out = {k: v for k, v in schema.items() if k not in ("oneOf", "anyOf", "allOf")}
    props = dict(out.get("properties") or {})
    required = set(out.get("required") or [])
    for k in keys:
        branches = []
        for b in schema[k]:
            if isinstance(b, dict):
                b, path = _follow_ref(b, root, followed)
                branches.append(flatten_schema(b, root, path))
            elif b is not False:
                branches.append({})
        reqs = [set(b.get("required") or []) for b in branches]
        names = {name for b in branches for name in b.get("properties") or {}}
        for name in sorted(names - props.keys()):
            distinct = {}
            for b in branches:
                if name in (b.get("properties") or {}):
                    sub = b["properties"][name]
                elif k == "allOf":
                    # Ignoring unnamed branch constraints can only loosen the intersection.
                    continue
                elif b.get("additionalProperties") and isinstance(b["additionalProperties"], dict):
                    sub = b["additionalProperties"]
                else:
                    continue
                if sub is False:
                    continue
                if not isinstance(sub, dict) or refers_to_removed_branch(sub):
                    sub = {}  # true, or a null that is no schema at all
                distinct.setdefault(json.dumps(sub, sort_keys=True), sub)
            variants = list(distinct.values())
            if not variants:
                continue
            if k == "allOf":
                # Any one conjunct is a safe approximation of the intersection.
                props[name] = next((v for v in variants if v), {})
            elif len(variants) == 1:
                props[name] = variants[0]
            elif {} in variants:
                props[name] = {}
            else:
                props[name] = {"anyOf": variants}
        if reqs:
            required |= set.union(*reqs) if k == "allOf" else set.intersection(*reqs)
    out["type"] = "object"
    out["properties"] = props
    if required:
        out["required"] = sorted(required)
    else:
        out.pop("required", None)
    return out


def _unused_wire_name(base: str, used: Iterable[str]) -> str:
    name = base
    for n in itertools.count(2):
        if name not in used:
            return name
        suffix = "_%d" % n
        name = base[:64 - len(suffix)] + suffix


def translate_tools(tools: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Tuple[Optional[str], str]]]:
    """Responses tools -> Chat tools. Returns (chat_tools, flat_name -> (namespace, name))."""
    out: List[Dict[str, Any]] = []
    names: Dict[str, Tuple[Optional[str], str]] = {}
    offered = set()

    def add(fn: Dict[str, Any], ns: Optional[str]) -> None:
        if fn.get("parameters") is not None and not isinstance(fn["parameters"], dict):
            raise ValueError("function parameters must be a JSON object")
        name = fn.get("name")
        if not name or (ns, name) in offered:
            return
        offered.add((ns, name))
        flat = _unused_wire_name(_flat(ns, name), names.keys())
        names[flat] = (ns, name)
        f = {"name": flat, "parameters": flatten_schema(fn.get("parameters") or {"type": "object", "properties": {}})}
        if fn.get("description"):
            f["description"] = fn["description"]
        out.append({"type": "function", "function": f})

    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function":
            add(t, None)
        elif t.get("type") == "namespace":
            for inner in t.get("tools") or []:
                if isinstance(inner, dict) and inner.get("type", "function") == "function":
                    add(inner, t.get("name") or None)
        # custom / web_search / file_search / etc. have no Chat equivalent: dropped.
    return out, names


def namespace_instructions(tools: List[Dict[str, Any]]) -> List[str]:
    """What MCP servers say about their tools. Chat has no field for it, and some servers limit the length of a tool
    description, so it goes into the system message."""
    out = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type") == "namespace" and t.get("tools"):
            text = str(t.get("description") or "").strip()
            if text and not re.fullmatch(r"Tools in the \S+ namespace\.", text):  # Codex's words when there are none
                out.append("Instructions for the %s tools:\n%s" % (t.get("name") or "following", text))
    return out


def repair_tool_pairs(msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Chat servers require every tool message to answer a call in the assistant turn just
    before it, and every call to be answered. Codex history can break this after compaction."""
    out: List[Dict[str, Any]] = []
    pending: List[str] = []
    answered: set = set()

    def close() -> None:
        for cid in pending:
            if cid not in answered:
                out.append({"role": "tool", "tool_call_id": cid, "content": "(no output recorded)"})
        del pending[:]
        answered.clear()

    for m in msgs:
        role = m.get("role")
        if role == "tool":
            cid = m.get("tool_call_id")
            if cid in pending and cid not in answered:
                answered.add(cid)
                out.append(m)
            else:  # orphan output: keep its text, as a user message
                close()
                out.append({"role": "user", "content": "(output of an earlier tool call)\n%s" % (m.get("content") or "")})
            continue
        close()
        out.append(m)
        if role == "assistant" and m.get("tool_calls"):
            pending.extend(tc["id"] for tc in m["tool_calls"])
    close()
    return out


def _history_arguments(raw: Any) -> str:
    """The arguments of a past call, as a JSON object that any Chat server can parse.

    Codex keeps a call it could not parse and resends it with every request, and SGLang, Ollama, llama.cpp and
    vLLM before 0.29 refuse the whole request over one bad string. The raw text stays for the model to read next
    to Codex's error. Valid objects pass byte for byte, so the server's prompt cache still matches.
    """
    if not isinstance(raw, str):
        raw = "" if raw is None else json.dumps(raw)
    if not raw.strip():
        return "{}"  # Codex runs a blank string as a call without arguments
    try:
        args = json.loads(raw)
        # Python also takes NaN, 1e999 and lone surrogates, which other parsers refuse.
        json.dumps(args, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if isinstance(args, dict):
            return raw
    except (ValueError, RecursionError):
        pass
    return json.dumps({"_malformed_arguments": raw.encode("utf-8", "replace").decode("utf-8")}, ensure_ascii=False)


def translate_request(req: Dict[str, Any], *, text_only: bool = False, replay_reasoning: bool = False,
                      model_override: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Tuple[Optional[str], str]]]:
    """Responses API request -> Chat Completions request (stateless; Codex resends history)."""
    if not isinstance(req, dict):
        raise ValueError("request must be a JSON object")
    for key, types in (("reasoning", (dict,)), ("input", (str, list)), ("tools", (list,))):
        if req.get(key) and not isinstance(req[key], types):  # an empty value of any type means "none"
            raise ValueError("invalid type for " + key)
    tools, names = translate_tools(req.get("tools") or [])
    aliases = {identity: wire for wire, identity in names.items()}
    # Flat name -> wire name of the one namespaced tool it spells (None if two share it). A "_2" that
    # _unused_wire_name added is no flat name: clients never see it, so it must mean another tool.
    flat_names: Dict[str, Optional[str]] = {}
    for wire, (ns, name) in names.items():
        if ns:
            flat = _flat(ns, name)
            flat_names[flat] = None if flat in flat_names else wire

    used_names = set(names)

    def wire_name(item: Dict[str, Any]) -> str:
        ns, name = item.get("namespace") or None, item.get("name") or "tool"
        identity = (ns, name)
        if identity not in aliases:
            flat = _flat(ns, name)
            # tool_choice has no namespace field, and neither do the calls in old Codex histories.
            alias = None if ns else flat_names.get(flat)
            if alias is None:
                alias = _unused_wire_name(flat, used_names)
                used_names.add(alias)
            aliases[identity] = alias
        return aliases[identity]

    msgs: List[Dict[str, Any]] = []
    system_parts: List[str] = []
    if req.get("instructions"):
        system_parts.append(str(req["instructions"]))
    seen_non_system = False
    pending_assistant: Optional[Dict[str, Any]] = None
    pending_reasoning: List[str] = []
    pending_images: List[Dict[str, Any]] = []

    def flush_assistant() -> None:
        nonlocal pending_assistant
        if pending_assistant is not None:
            msgs.append(pending_assistant)
            pending_assistant = None

    def flush_images() -> None:
        if pending_images:
            msgs.append({"role": "user", "content": [{"type": "text", "text": "(images returned by the previous tool call)"}] + pending_images[:]})
            del pending_images[:]

    def assistant() -> Dict[str, Any]:
        nonlocal pending_assistant
        if pending_assistant is None:
            flush_images()
            pending_assistant = {"role": "assistant", "content": ""}
        if pending_reasoning:
            if replay_reasoning:
                prev = pending_assistant.get("reasoning_content")
                pending_assistant["reasoning_content"] = "\n".join(([prev] if prev else []) + pending_reasoning)
            del pending_reasoning[:]
        return pending_assistant

    items = req.get("input")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    for it in items or []:
        if not isinstance(it, dict):
            continue
        typ = it.get("type") or ("message" if "role" in it else None)
        if typ == "message":
            role = it.get("role")
            content = it.get("content")
            if role in ("developer", "system"):
                text = _text_of(content)
                if not seen_non_system:
                    system_parts.append(text)
                else:
                    flush_assistant(); flush_images()
                    msgs.append({"role": "user", "content": "<developer>\n%s\n</developer>" % text})
            elif role == "assistant":
                a = assistant()
                a["content"] = (a.get("content") or "") + _text_of(content)
                seen_non_system = True
            else:
                flush_assistant(); flush_images()
                msgs.append({"role": "user", "content": _user_content(content, text_only)})
                seen_non_system = True
        elif typ == "reasoning":
            # Reasoning precedes the assistant turn it belongs to; it never splits a turn.
            t = _text_of(it.get("content")) or _text_of(it.get("summary"))
            if t:
                pending_reasoning.append(t)
        elif typ in ("function_call", "custom_tool_call"):
            a = assistant()
            args = it.get("arguments") if typ == "function_call" else json.dumps({"input": it.get("input", "")})
            a.setdefault("tool_calls", []).append({
                "id": it.get("call_id") or it.get("id") or "call_" + uuid.uuid4().hex[:12],
                "type": "function",
                "function": {"name": wire_name(it), "arguments": _history_arguments(args)},
            })
            seen_non_system = True
        elif typ in ("function_call_output", "custom_tool_call_output"):
            flush_assistant()
            out = it.get("output")
            if isinstance(out, list):
                text = []
                for p in out:
                    if not isinstance(p, dict):
                        continue
                    if p.get("type") in ("input_text", "output_text", "text"):
                        text.append(p.get("text") or "")
                    elif p.get("type") == "input_image":
                        url = _image_url(p)
                        if url and not text_only:
                            pending_images.append({"type": "image_url", "image_url": {"url": url}})
                            text.append("[image attached below]")
                        else:
                            text.append("[image omitted: text-only model]")
                content = "\n".join(text)
            elif isinstance(out, dict):
                content = out.get("content") if isinstance(out.get("content"), str) else json.dumps(out)
            else:
                content = "" if out is None else str(out)
            msgs.append({"role": "tool", "tool_call_id": it.get("call_id") or "", "content": content})
            seen_non_system = True
        # other item types (compaction markers, web_search_call, ...) carry nothing a chat model can use
    flush_assistant(); flush_images()
    msgs = repair_tool_pairs(msgs)
    system_parts += namespace_instructions(req.get("tools") or [])
    if system_parts:
        msgs.insert(0, {"role": "system", "content": "\n\n".join(p for p in system_parts if p)})

    out: Dict[str, Any] = {
        "model": model_override or req.get("model"),
        "messages": msgs,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        out["tools"] = tools
        tc = req.get("tool_choice")
        if isinstance(tc, str) and tc in ("auto", "none", "required"):
            out["tool_choice"] = tc
        elif isinstance(tc, dict) and tc.get("name"):
            out["tool_choice"] = {"type": "function", "function": {"name": wire_name(tc)}}
        if req.get("parallel_tool_calls") is not None:
            out["parallel_tool_calls"] = bool(req["parallel_tool_calls"])
    if req.get("max_output_tokens"):
        out["max_tokens"] = req["max_output_tokens"]
    for k in ("temperature", "top_p"):
        if req.get(k) is not None:
            out[k] = req[k]
    effort = (req.get("reasoning") or {}).get("effort")
    if effort:
        out["reasoning_effort"] = effort
    response_format = chat_response_format((req.get("text") or {}).get("format"))
    if response_format:
        out["response_format"] = response_format
    return out, names


def chat_response_format(fmt: Any) -> Optional[Dict[str, Any]]:
    """Responses `text.format` as the chat `response_format`. Plain text needs none; a format that cannot be
    translated is left out rather than guessed."""
    if not isinstance(fmt, dict):
        return None
    if fmt.get("type") == "json_object":
        return {"type": "json_object"}
    if fmt.get("type") == "json_schema" and isinstance(fmt.get("schema"), dict):
        # Chat nests what Responses puts beside the type, and its name allows fewer characters.
        name = re.sub(r"[^A-Za-z0-9_-]", "_", str(fmt.get("name") or "response"))[:64]
        schema: Dict[str, Any] = {"name": name, "schema": fmt["schema"]}
        if fmt.get("strict") is not None:
            schema["strict"] = bool(fmt["strict"])
        if isinstance(fmt.get("description"), str):
            schema["description"] = fmt["description"]
        return {"type": "json_schema", "json_schema": schema}
    return None


class UpstreamError(RuntimeError):
    pass


def lacks_effort(error: str) -> bool:
    """Does an error say that the server or the model has no reasoning effort at all? A refused value is another
    matter: the user has to know, and can pick one that the server takes."""
    if re.search(r"(?i)does not support (?:thinking|reasoning\b(?![ _]?effort))", error):
        return True
    if re.search(r"(?i)value|literal|should be|must be|one of", error):
        return False
    no, name = r"(?:un(?:recognized|supported|known|expected)|extra|not (?:supported|permitted|allowed|support))", r"reasoning[ _]?effort"
    return bool(re.search(r"(?is)%s.{0,80}%s|%s.{0,80}%s" % (no, name, name, no), error))


def refuses_required(error: str) -> bool:
    """Does an error say that the server takes no tool_choice "required"?"""
    return bool(re.search(r"(?i)tool_choice", error) and re.search(r"(?i)required|'none'|\"none\"|literal|one of|named", error)
                and not re.search(r"(?i)context|too long|token", error))


def only_tool_choice(chat: Dict[str, Any]) -> Any:
    """What stands in for "required": the one tool, named, or else "auto"."""
    tools = chat.get("tools") or []
    if len(tools) == 1 and isinstance(tools[0].get("function"), dict) and tools[0]["function"].get("name"):
        return {"type": "function", "function": {"name": tools[0]["function"]["name"]}}
    return "auto"


def _is_json(text: str) -> bool:
    if text.rstrip()[-1:] not in ("}", "]", '"'):  # what arguments end with; saves parsing every partial string
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


# Chat finish reasons, in lower case, that do not mean "done". Every other word counts as done, because servers
# spell a normal end in many ways ("eos_token", "stop_sequence") and send it on every turn.
FINISH_CUT = {None: "upstream_ended", "length": "max_output_tokens", "max_tokens": "max_output_tokens",
              "model_length": "max_output_tokens", "model_context_window_exceeded": "max_output_tokens",
              "content_filter": "content_filter", "safety": "content_filter", "sensitive": "content_filter"}
FINISH_FAILED = ("error", "abort", "aborted", "cancelled", "canceled", "timeout", "parse_error", "network_error",
                 "server_interrupted", "insufficient_system_resource", "malformed_function_call")


class StreamTranslator:
    """Chat Completions stream chunks -> Responses API stream events."""

    def __init__(self, model: str, names: Dict[str, Tuple[Optional[str], str]]):
        self.model = model
        self.names = names
        self.id = "resp_" + uuid.uuid4().hex
        self.created = int(time.time())
        self.seq = itertools.count()
        self.output: List[Dict[str, Any]] = []
        self.open_kind: Optional[str] = None       # "reasoning" | "message"
        self.reasoning: Optional[Dict[str, Any]] = None
        self.message: Optional[Dict[str, Any]] = None
        self.calls: List[Dict[str, Any]] = []          # Responses items, in the order they started
        self.call_ids: Dict[Any, Dict[str, Any]] = {}  # upstream id, and (index, id) -> the call it started
        self.at_index: Dict[Any, Dict[str, Any]] = {}  # upstream index -> the call it is on now
        self.by_delta: set = set()                     # the parts of the reply that deltas have brought
        self.chunks = 0
        self.usage: Optional[Dict[str, Any]] = None
        self.finish: Optional[str] = None

    @staticmethod
    def _public(it: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in it.items() if not k.startswith("_")}

    def _ev(self, typ: str, **kw: Any) -> Dict[str, Any]:
        d = {"type": typ, "sequence_number": next(self.seq)}
        d.update(kw)
        return d

    def _response(self, status: str) -> Dict[str, Any]:
        r = {"id": self.id, "object": "response", "created_at": self.created, "model": self.model,
             "status": status, "output": [self._public(o) for o in self.output] if status != "in_progress" else [],
             "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
        if status != "in_progress":
            r["usage"] = self._usage()
        return r

    def _usage(self) -> Dict[str, Any]:
        u = self.usage or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        rt = int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        return {"input_tokens": pt, "input_tokens_details": {"cached_tokens": cached},
                "output_tokens": ct, "output_tokens_details": {"reasoning_tokens": rt},
                "total_tokens": int(u.get("total_tokens") or pt + ct)}

    def start(self) -> List[Dict[str, Any]]:
        return [self._ev("response.created", response=self._response("in_progress")),
                self._ev("response.in_progress", response=self._response("in_progress"))]

    # -- item lifecycle
    def _close_open(self, status: str = "completed") -> List[Dict[str, Any]]:
        ev: List[Dict[str, Any]] = []
        if self.open_kind == "reasoning" and self.reasoning is not None:
            it = self.reasoning
            idx = self.output.index(it)
            text = it["content"][0]["text"]
            ev.append(self._ev("response.reasoning_text.done", item_id=it["id"], output_index=idx, content_index=0, text=text))
            ev.append(self._ev("response.output_item.done", output_index=idx, item=it))
            self.reasoning = None
        elif self.open_kind == "message" and self.message is not None:
            it = self.message
            idx = self.output.index(it)
            part = it["content"][0]
            it["status"] = status
            ev.append(self._ev("response.output_text.done", item_id=it["id"], output_index=idx, content_index=0, text=part["text"]))
            ev.append(self._ev("response.content_part.done", item_id=it["id"], output_index=idx, content_index=0, part=part))
            ev.append(self._ev("response.output_item.done", output_index=idx, item=it))
            self.message = None
        self.open_kind = None
        return ev

    def _reasoning_delta(self, text: str) -> List[Dict[str, Any]]:
        ev: List[Dict[str, Any]] = []
        if self.open_kind != "reasoning":
            ev += self._close_open()
            self.reasoning = {"type": "reasoning", "id": "rs_" + uuid.uuid4().hex[:16], "summary": [],
                              "content": [{"type": "reasoning_text", "text": ""}]}
            self.output.append(self.reasoning)
            self.open_kind = "reasoning"
            ev.append(self._ev("response.output_item.added", output_index=len(self.output) - 1,
                               item={"type": "reasoning", "id": self.reasoning["id"], "summary": [], "content": []}))
        it = self.reasoning
        it["content"][0]["text"] += text
        ev.append(self._ev("response.reasoning_text.delta", item_id=it["id"], output_index=self.output.index(it),
                           content_index=0, delta=text))
        return ev

    def _text_delta(self, text: str) -> List[Dict[str, Any]]:
        ev: List[Dict[str, Any]] = []
        if self.open_kind != "message":
            ev += self._close_open()
            self.message = {"type": "message", "id": "msg_" + uuid.uuid4().hex[:16], "role": "assistant",
                            "status": "in_progress", "content": [{"type": "output_text", "text": "", "annotations": []}]}
            self.output.append(self.message)
            self.open_kind = "message"
            idx = len(self.output) - 1
            ev.append(self._ev("response.output_item.added", output_index=idx,
                               item={"type": "message", "id": self.message["id"], "role": "assistant",
                                     "status": "in_progress", "content": []}))
            ev.append(self._ev("response.content_part.added", item_id=self.message["id"], output_index=idx,
                               content_index=0, part={"type": "output_text", "text": "", "annotations": []}))
        it = self.message
        it["content"][0]["text"] += text
        ev.append(self._ev("response.output_text.delta", item_id=it["id"], output_index=self.output.index(it),
                           content_index=0, delta=text))
        return ev

    def _name_call(self, it: Dict[str, Any], flat: str) -> None:
        ns, it["name"] = self.names.get(flat, (None, flat))
        it["_flat"] = flat
        it.pop("namespace", None)
        if ns:
            it["namespace"] = ns

    def _tool_delta(self, tc: Dict[str, Any], pos: int = 0) -> List[Dict[str, Any]]:
        """Add one tool-call delta to the call it belongs to.

        Servers mark calls differently: the index or the id can be missing or the same for every call, and some send a
        new id with every delta. So only a function name starts a call, an id counts only if a call started with it,
        and arguments that are complete JSON take no more text.
        """
        ev: List[Dict[str, Any]] = []
        fn = tc.get("function") or {}
        flat, args, call_id = fn.get("name") or "", fn.get("arguments") or "", tc.get("id")
        if not isinstance(args, str):
            args = json.dumps(args)
        index = pos if tc.get("index") is None else tc["index"]
        current = self.at_index.get(index)
        it = self.call_ids.get((index, call_id))
        if it is None and (not flat or tc.get("index") is None or current is not None):
            it = self.call_ids.get(call_id)  # but a name at a free index is a new call, even under a known id
        new_id = bool(call_id) and it is None
        if it is None or (current is not None and it is not current and not flat and _is_json(it["arguments"])):
            it = current
        if it is not None and it["_flat"] and flat:
            if it["_chunk"] == self.chunks and not new_id and it["arguments"] and args.strip() and not (
                    _is_json(it["arguments"]) or args.lstrip().startswith("{")):
                pass  # a gateway joined several deltas of one call: no new call starts with such text
            elif new_id and it["_upstream_id"] or it["_chunk"] == self.chunks:  # one chunk names a call once
                it = None
            elif (not it["arguments"] and flat not in self.names
                  and any(n.startswith(it["_flat"] + flat) for n in self.names)):
                self._name_call(it, it["_flat"] + flat)  # the name itself comes in pieces
            elif flat != it["_flat"]:
                it = None
            else:  # the name again, or another call to the same tool? The next argument text tells.
                it["_named_again"] = _is_json(it["arguments"])
        if it is not None and it.get("_named_again") and args.strip():
            flat, it = it["_flat"], None
        if it is None:
            ev += self._close_open()
            # Outputs are matched by call_id, so it must be unique even when the server's id is not.
            free = bool(call_id) and all(c["call_id"] != call_id for c in self.calls)
            it = {"type": "function_call", "id": "fc_" + uuid.uuid4().hex[:16],
                  "call_id": call_id if free else "call_" + uuid.uuid4().hex[:16],
                  "name": "", "arguments": "", "status": "in_progress", "_upstream_id": call_id}
            self._name_call(it, flat)
            self.calls.append(it)
            if call_id:
                self.call_ids[call_id] = self.call_ids[(index, call_id)] = it
            self.output.append(it)
            ev.append(self._ev("response.output_item.added", output_index=len(self.output) - 1, item=self._public(it)))
        elif flat and not it["_flat"]:
            self._name_call(it, flat)
        self.at_index[index], it["_chunk"] = it, self.chunks
        if args:
            it["arguments"] += args
            ev.append(self._ev("response.function_call_arguments.delta", item_id=it["id"],
                               output_index=self.output.index(it), delta=args))
        return ev

    def feed(self, chunk: Dict[str, Any]) -> List[Dict[str, Any]]:
        ev: List[Dict[str, Any]] = []
        self.chunks += 1
        if chunk.get("error"):
            err = chunk["error"]
            raise UpstreamError(str(err.get("message") or json.dumps(err)) if isinstance(err, dict) else str(err))
        if chunk.get("usage"):
            self.usage = chunk["usage"]
        for ch in chunk.get("choices") or []:
            d = ch.get("delta") or {}
            if d:
                self.by_delta.update(k.replace("_content", "") for k, v in d.items() if v)
            else:
                # The whole reply of a server that did not stream, or a last chunk that repeats what deltas brought.
                d = {k: v for k, v in (ch.get("message") or {}).items() if k.replace("_content", "") not in self.by_delta}
            r = d.get("reasoning_content") or d.get("reasoning")
            if isinstance(r, str) and r:
                ev += self._reasoning_delta(r)
            c = d.get("content")
            if isinstance(c, str) and c:
                ev += self._text_delta(c)
            ref = d.get("refusal")
            if isinstance(ref, str) and ref:
                ev += self._text_delta(ref)
            for pos, tc in enumerate(d.get("tool_calls") or []):
                ev += self._tool_delta(tc, pos)
            reason = ch.get("finish_reason")
            if reason:  # an object in SGLang's native shape: {"type": "stop", "matched": 1}
                self.finish = str(reason.get("type") if isinstance(reason, dict) else reason).lower()
        return ev

    def finish_events(self) -> List[Dict[str, Any]]:
        """Close the response. Raises UpstreamError when the server says the generation failed: Codex runs
        a call as soon as it gets output_item.done, whatever status the item has."""
        if self.finish in FINISH_FAILED:
            raise UpstreamError("generation failed (finish_reason: %s)" % self.finish)
        truncated = self.finish in FINISH_CUT
        ev = self._close_open("incomplete" if truncated else "completed")
        for it in self.calls:
            it["status"] = "incomplete" if truncated else "completed"
            if not it["arguments"] and not truncated:
                it["arguments"] = "{}"
            idx = self.output.index(it)
            ev.append(self._ev("response.function_call_arguments.done", item_id=it["id"], output_index=idx,
                               arguments=it["arguments"]))
            ev.append(self._ev("response.output_item.done", output_index=idx, item=self._public(it)))
        if self.finish is None and not self.output:
            resp = self._response("failed")
            resp["error"] = {"code": "server_error", "message": "upstream stream ended without any output"}
            ev.append(self._ev("response.failed", response=resp))
        elif truncated:
            resp = self._response("incomplete")
            resp["incomplete_details"] = {"reason": FINISH_CUT[self.finish]}
            ev.append(self._ev("response.incomplete", response=resp))
        else:
            ev.append(self._ev("response.completed", response=self._response("completed")))
        return ev


def iter_sse(resp: Any) -> Iterator[Dict[str, Any]]:
    """Yield complete SSE data events, or one non-streamed JSON completion."""
    def decode(raw: str) -> Dict[str, Any]:
        text = raw.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
        try:
            payload = json.loads(text)
        except ValueError as e:
            raise UpstreamError("invalid upstream JSON payload") from e
        if not isinstance(payload, dict):
            raise UpstreamError("expected an upstream JSON object")
        if text != raw and any((ch.get("delta") or ch.get("message") or {}).get("tool_calls")
                               for ch in payload.get("choices") or []):
            # U+FFFD in an answer is harmless. In a tool call it would change the code that runs on the Mac.
            raise UpstreamError("invalid UTF-8 in an upstream tool call")
        return payload

    # Universal newlines cover CR, LF and CRLF, even across transport reads.
    lines = io.TextIOWrapper(resp, encoding="utf-8-sig", errors="surrogateescape", newline=None)
    fields: List[str] = []
    first = True
    try:
        for line in lines:
            line = line.rstrip("\n")
            if first and line.strip():
                if line.lstrip().startswith("{"):
                    yield decode(line + "\n" + lines.read())
                    return
                first = False
            if line.startswith("data:"):
                value = line[5:].strip()
                if value == "[DONE]":
                    break
                payload = None
                if not fields:
                    # Some servers leave out the blank line, so one whole object on a line is an event already.
                    with contextlib.suppress(UpstreamError):
                        payload = decode(value)
                if payload is not None:
                    yield payload
                elif value:
                    fields.append(value)
            elif not line and fields:
                raw = "\n".join(fields)
                fields.clear()
                yield decode(raw)
        if fields:
            raise UpstreamError("unterminated upstream SSE event")
    finally:
        lines.detach()  # The caller owns the HTTP response.


class ShimServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr: Tuple[str, int], upstream: str, *, text_only: bool, replay_reasoning: bool,
                 api_key: Optional[str], model_override: Optional[str], log: Optional[str],
                 timeout: float = 900, allow_origins: Tuple[str, ...] = ()):
        super().__init__(addr, ShimHandler)
        self.allow_origins = allow_origins
        self.no_required = False  # the server refused tool_choice "required" (TensorRT-LLM up to 1.2)
        self.no_effort: set = set()  # models that refused a reasoning effort, so that it is not sent again
        self.timeout = timeout
        self.upstream = upstream.rstrip("/")
        self.text_only = text_only
        self.replay_reasoning = replay_reasoning
        self.api_key = api_key
        self.model_override = model_override
        self.log = log

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Mostly a client that hung up. The default prints a traceback, which can quote unredacted server text.
        exc = sys.exc_info()[1]
        info("shim: %s while answering a client: %s" % (type(exc).__name__, redact(str(exc), self.api_key)))


class ShimHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ShimServer

    def log_message(self, fmt: str, *args: Any) -> None:
        if self.server.log:
            # a log that cannot be written, such as one that sudo left behind, must not cost the reply
            with contextlib.suppress(OSError), open(self.server.log, "a") as f:
                f.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        auth = self.headers.get("Authorization")
        if self.server.api_key:
            h["Authorization"] = "Bearer " + self.server.api_key
        elif auth:
            h["Authorization"] = auth
        return h

    def _redact(self, text: str) -> str:
        return redact(text, self.server.api_key, re.sub(r"(?i)^bearer\s+", "", self.headers.get("Authorization") or ""))

    def _send_json(self, code: int, obj: Any, close: bool = False) -> None:
        """Send a JSON reply. close=True is for a request whose body was not read: its bytes would be taken for the
        next request on this connection."""
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")  # http.server closes the socket on this header
        self.end_headers()
        self.wfile.write(body)
        if close:
            # Closing with unread input resets the connection, and a client that is still sending can lose the reply.
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(1)
                end = time.monotonic() + 5
                while time.monotonic() < end and self.rfile.read1(65536):
                    pass

    def _from_web_page(self) -> bool:
        """Browsers send Origin with every POST. A page on another site must not spend the user's API key."""
        origin = self.headers.get("Origin")
        if origin is None or origin in self.server.allow_origins or "*" in self.server.allow_origins:
            return False
        with contextlib.suppress(ValueError):
            parts = urllib.parse.urlsplit(origin)
            if parts.scheme not in ("", "http", "https"):
                return False  # app://, file://, vscode-webview://, chrome-extension://: no website has these
            host = parts.hostname or ""
            return host not in LOOPBACK and not host.endswith(".localhost")
        return True  # also "null", which any site can send from a sandboxed frame

    def _path(self) -> str:
        return urllib.parse.urlsplit(self.path).path.rstrip("/")

    def do_GET(self) -> None:
        if self._path().endswith("/models"):
            req = urllib.request.Request(self.server.upstream + "/models", headers=self._headers())
            try:
                with open_endpoint(req, timeout=30) as r:
                    return self._send_json(r.status, json.loads(r.read()))
            except urllib.error.HTTPError as e:
                with e:
                    body = self._redact(e.read().decode("utf-8", "replace"))
                return self._send_json(e.code if e.code >= 400 else 502,
                                       {"error": {"message": "upstream /models: HTTP %s: %s" % (e.code, body[:2000])}})
            except Exception as e:  # noqa: BLE001
                return self._send_json(502, {"error": {"message": "upstream /models failed: %s" % self._redact(str(e))}})
        if self._path() in ("", "/health", "/v1"):
            return self._send_json(200, {"ok": True, "shim": __version__, "upstream": self.server.upstream})
        self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:
        if self._from_web_page():
            return self._send_json(403, {"error": {"message": "cu-local shim does not serve web pages from other sites "
                                                              "(cu-local shim --allow-origin ORIGIN allows one)"}}, close=True)
        if not self._path().endswith("/responses"):
            return self._send_json(404, {"error": {"message": "cu-local shim only serves /v1/responses"}}, close=True)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError
        except ValueError:
            return self._send_json(400, {"error": {"message": "expected a positive Content-Length"}}, close=True)
        try:
            req = json.loads(self.rfile.read(length))
            chat, names = translate_request(req, text_only=self.server.text_only,
                                            replay_reasoning=self.server.replay_reasoning,
                                            model_override=self.server.model_override)
        except (ValueError, TypeError, AttributeError, RecursionError) as e:
            return self._send_json(400, {"error": {"message": self._redact("invalid Responses request: %s" % e)}})
        if chat["model"] in self.server.no_effort:
            chat.pop("reasoning_effort", None)
        if getattr(self.server, "no_required", False) and chat.get("tool_choice") == "required":
            chat["tool_choice"] = only_tool_choice(chat)
        while True:
            up = urllib.request.Request(self.server.upstream + "/chat/completions",
                                        data=json.dumps(chat).encode(), headers=self._headers(), method="POST")
            try:
                resp = open_endpoint(up, timeout=self.server.timeout)
                break
            except urllib.error.HTTPError as e:
                with e:
                    body = self._redact(e.read().decode("utf-8", "replace"))
                if e.code in (400, 422) and "reasoning_effort" in chat and lacks_effort(body):
                    # Codex always sends an effort, and Ollama refuses one for a model that cannot think.
                    del chat["reasoning_effort"]
                    self.server.no_effort.add(chat["model"])
                    info("note: going on without a reasoning effort, because the server says: %s" % " ".join(body.split())[:200])
                    continue
                if e.code in (400, 422) and chat.get("tool_choice") == "required" and refuses_required(body):
                    # Some servers take only "none", "auto" or one named function. Forcing the only tool is what
                    # "required" means with one tool; with several, "auto" is the closest they offer.
                    chat["tool_choice"] = only_tool_choice(chat)
                    self.server.no_required = True
                    info("note: going on without tool_choice required, because the server says: %s" % " ".join(body.split())[:200])
                    continue
                self.log_message("upstream HTTP %s", e.code)
                return self._send_json(e.code if e.code >= 400 else 502,
                                       {"error": {"message": "upstream: " + body[:2000], "type": "upstream_error"}})
            except Exception as e:  # noqa: BLE001
                return self._send_json(502, {"error": {"message": "upstream unreachable: %s" % self._redact(str(e))}})
        tr = StreamTranslator(chat.get("model") or "", names)
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            class ClientDisconnected(Exception):
                pass

            def emit(evs: List[Dict[str, Any]]) -> None:
                try:
                    for e in evs:
                        data = ("event: %s\ndata: %s\n\n" % (e["type"], json.dumps(e))).encode()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError) as e:
                    raise ClientDisconnected from e

            try:
                with resp:
                    emit(tr.start())
                    for chunk in iter_sse(resp):
                        evs = tr.feed(chunk)
                        if evs:
                            emit(evs)
                emit(tr.finish_events())
            except ClientDisconnected:
                return
            except Exception as e:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    emit([tr._ev("response.failed", response=dict(tr._response("failed"),
                                                                   error={"code": "server_error", "message": self._redact(str(e))}))])
            with contextlib.suppress(Exception):
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        else:
            try:
                with resp:
                    for chunk in iter_sse(resp):
                        tr.feed(chunk)
                evs = tr.finish_events()
            except Exception as e:
                return self._send_json(502, {"error": {"message": "upstream: " + self._redact(str(e)),
                                                       "type": "upstream_error"}})
            self._send_json(200, evs[-1]["response"])


def start_shim(upstream: str, *, host: str = "127.0.0.1", port: int = 0, text_only: bool = False,
               replay_reasoning: bool = False, api_key: Optional[str] = None,
               model_override: Optional[str] = None, log: Optional[str] = None,
               timeout: float = 900, allow_origins: Tuple[str, ...] = ()) -> ShimServer:
    srv = ShimServer((host, port), upstream, text_only=text_only, replay_reasoning=replay_reasoning,
                     api_key=api_key, model_override=model_override, log=log, timeout=timeout,
                     allow_origins=allow_origins)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# --------------------------------------------------------------------------- endpoint probing

def solid_png(size: int, rgb: Tuple[int, int, int]) -> str:
    """Base64 PNG of one solid colour (for the vision probe)."""
    import base64
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    row = b"\x00" + bytes(rgb) * size
    raw = zlib.compress(row * size)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", raw) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def probe_responses(base_url: str, model: str, api_key: Optional[str] = None,
                    timeout: float = 120, attempts: int = 2, effort: str = "low") -> Dict[str, Any]:
    """Can this endpoint serve Codex natively? Needs /v1/responses AND namespaced tool calls.

    A model can decline to call the tool once, so a negative result is retried.
    """
    res: Dict[str, Any] = {}
    for _ in range(max(1, attempts)):
        res = _probe_responses_once(base_url, model, api_key, timeout, effort)
        if res.get("ok") or str(res.get("reason", "")).startswith(("HTTP", "unreachable", "no answer", "the server redirects")):
            break
    return res


# Room for a thinking model to think before it calls the tool, and above the budget a gateway derives from the
# effort. The answer is one short tool call, so a larger limit costs nothing.
PROBE_MAX_OUTPUT_TOKENS = 4096


def _probe_responses_once(base_url: str, model: str, api_key: Optional[str], timeout: float, effort: str) -> Dict[str, Any]:
    body = {
        "model": model, "stream": False, "max_output_tokens": PROBE_MAX_OUTPUT_TOKENS, "store": False,
        "reasoning": {"effort": effort},  # Codex sends one too, and some servers refuse it for some models
        "input": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Call the ping tool with value 42. Do not answer in text."}]}],
        "tools": [{"type": "namespace", "name": "mcp__probe", "description": "probe tools", "tools": [
            {"type": "function", "name": "ping", "description": "Ping with a number.", "strict": False,
             "parameters": {"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]}}]}],
        "tool_choice": "auto",
    }
    t0 = time.time()
    try:
        code, data = http_json(base_url.rstrip("/") + "/responses", body, timeout=timeout, api_key=api_key)
    except socket.timeout:  # the server took the request; urllib reports a failed connect as URLError
        return {"ok": False, "reason": "no answer in %g s" % timeout}
    except Redirected as e:
        return {"ok": False, "reason": str(e.reason)}  # an answer: this route does not serve Codex
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": "unreachable: %s" % e}
    dt = time.time() - t0
    if code != 200 or not isinstance(data, dict):
        return {"ok": False, "reason": "HTTP %s" % code, "detail": error_text(data, api_key), "seconds": dt}
    calls = [o for o in data.get("output") or [] if isinstance(o, dict) and o.get("type") == "function_call"]
    kept = [c for c in calls if c.get("name") == "ping" and c.get("namespace") == "mcp__probe"]
    flat = [c for c in calls if c.get("name") == "mcp__probe__ping"]
    if kept or flat:
        return {"ok": True, "namespace_kept": bool(kept), "seconds": dt}
    if calls:
        return {"ok": False, "reason": "server dropped the tool namespace", "seconds": dt}
    return {"ok": False, "reason": "no namespaced tool call in native /responses output", "seconds": dt}


def says_red(reply: str) -> bool:
    """Did the model see the vision probe's plain red image, however it words the answer?

    A wrong no is the worse mistake: doctor saves it, and later runs silently send no screenshots.
    """
    # Unparsed thinking can arrive with only its closing tag, because some chat templates open it in the prompt.
    text = re.split(r"[<\[]/think(?:ing)?[>\]]", reply.lower().replace("\u2019", "'"))[-1].replace("_", " ")
    if re.search(r"\b(?:orange|yellow|green|blue|purple|violet|pink|brown|black|white|gr[ae]y)\b", text):
        return False
    for sentence in re.findall(r"[^.!?\n]+[.!?]?", text):
        if re.search(r"\b(?:red|crimson|scarlet)\b", sentence):
            # "not red", "I can't tell if it is red", "maybe red", "red?"
            return not re.search(r"\b(?:not|never|cannot|unable|if|whether|maybe|perhaps|probably|might|may|could"
                                 r"|guess\w*|no (?:red|image|picture))\b|n't\b|\?", sentence)
    return False


def probe_outcome(probe: Dict[str, Any], *, image: bool = False) -> str:
    """What a probe settled: "yes", "no", or nothing yet: "slow" (no answer in time) or "busy" (down, overloaded).

    HTTP 500 is "busy" for /responses, which can be asked again, but "no" for an image: llama-server
    answers every image with 500 when it runs without a vision projector.
    """
    reason = str(probe.get("reason") or "")
    if probe.get("ok"):
        return "yes"
    if reason.startswith("no answer") or reason in ("HTTP 504", "HTTP 524"):  # a gateway gave up waiting
        return "slow"
    if reason.startswith("unreachable"):
        return "busy"
    if not reason.startswith("HTTP "):
        return "no"
    code = int(reason[5:])
    if image:
        return "busy" if code in (408, 425, 429) or code > 501 else "no"
    return "no" if code in (200, 400, 404, 405, 422, 501) else "busy"


def probe_chat(base_url: str, model: str, api_key: Optional[str] = None, image: bool = False,
               timeout: float = 180) -> Dict[str, Any]:
    content: Any = "Call the ping tool with value 42. Do not answer in text."
    if image:
        content = [{"type": "text", "text": "What colour is this image? One word."},
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + solid_png(64, (220, 20, 20))}}]
    body: Dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": content}],
                            "max_tokens": 400, "stream": False}
    if not image:
        body["tools"] = [{"type": "function", "function": {
            "name": "mcp__probe__ping", "description": "Ping with a number.",
            "parameters": {"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]}}}]
    t0 = time.time()
    try:
        code, data = http_json(base_url.rstrip("/") + "/chat/completions", body, timeout=timeout, api_key=api_key)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": "unreachable: %s" % e}
    dt = time.time() - t0
    if code != 200 or not isinstance(data, dict):
        return {"ok": False, "reason": "HTTP %s" % code, "detail": error_text(data, api_key), "seconds": dt}
    msg = ((data.get("choices") or [{}])[0].get("message")) or {}
    if image:
        ans = msg.get("content") or ""
        return {"ok": says_red(ans), "answer": ans.strip()[-60:], "seconds": dt}
    calls = msg.get("tool_calls") or []
    ok = any((c.get("function") or {}).get("name") == "mcp__probe__ping" for c in calls)
    return {"ok": ok, "reason": None if ok else "model did not emit a tool call", "seconds": dt,
            "usage": data.get("usage")}


# --------------------------------------------------------------------------- run

def read_api_key(var: Optional[str]) -> Optional[str]:
    """The key in $var, without the CR or newline that a CRLF .env file leaves on it."""
    key = os.environ.get(var, "").strip() if var else ""
    if re.search(r"[^\x20-\x7e\xa0-\xff]", key):
        # http.client refuses such a header, and its error text quotes the whole key.
        die("the API key in $%s contains a line break or another character that cannot be sent" % var)
    return key or None


class Settings:
    def __init__(self, ns: argparse.Namespace, *, require_endpoint: bool = True):
        cfg = load_user_config()
        self.endpoint = (getattr(ns, "endpoint", None) or os.environ.get("CU_ENDPOINT") or cfg.get("endpoint") or "").rstrip("/")
        endpoint_cfg = cfg if self.endpoint == (cfg.get("endpoint") or "").rstrip("/") else {}
        self.model = getattr(ns, "model", None) or os.environ.get("CU_MODEL") or endpoint_cfg.get("model")
        key_env = getattr(ns, "api_key_env", None)  # '' means no key, also when a name is saved
        self.api_key_env = (endpoint_cfg.get("api_key_env") if key_env is None else key_env) or None
        profile = endpoint_cfg if self.model == endpoint_cfg.get("model") else {}
        self.shim = getattr(ns, "shim", None) or profile.get("shim") or "auto"
        text_only = getattr(ns, "text_only", None)
        self.text_only = bool(profile.get("text_only") if text_only is None else text_only)
        self.is_saved = bool(profile)
        self.context_flag = getattr(ns, "context", None)
        try:
            self.context_saved = int(profile.get("context") or 0) or None
        except (TypeError, ValueError):
            die('"context" in %s is %r, not a number of tokens' % (USER_CONFIG, profile["context"]))
        self.effort = getattr(ns, "effort", None) or cfg.get("effort") or "low"
        self.allow_shell = bool(getattr(ns, "allow_shell", False))
        self.replay_reasoning = bool(getattr(ns, "replay_reasoning", False) or cfg.get("replay_reasoning"))
        self.idle_timeout = int(getattr(ns, "idle_timeout", None) or cfg.get("idle_timeout") or 600)
        if require_endpoint and not self.endpoint:
            die("no endpoint. Pass --endpoint http://host:port/v1 or run: cu-local doctor --endpoint URL --save")
        if self.endpoint and not self.endpoint.endswith("/v1"):
            info("note: endpoint does not end in /v1 (%s); using it as given" % self.endpoint)

    @property
    def api_key(self) -> Optional[str]:
        return read_api_key(self.api_key_env)

    def context_for(self, listed: Optional[int]) -> Optional[int]:
        """--context, else the smaller of what the server lists now and what is saved: it may have been restarted
        with less, and older llama.cpp lists the length the model was trained with."""
        return self.context_flag or min((c for c in (listed, self.context_saved) if c), default=None)


def resolve_model(s: Settings) -> Tuple[str, Optional[int]]:
    models: List[Dict[str, Any]] = []
    with contextlib.suppress(Exception):
        models = list_models(s.endpoint, s.api_key)
    model = s.model
    if not model:
        if not models:
            die("could not list models at %s/models; pass --model" % s.endpoint)
        model = models[0]["id"]
    return model, detect_context(models, model)


def _write_atomic(path: str, text: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=os.path.dirname(path),
                                     delete=False) as f:
        try:
            f.write(text)
            f.close()
            os.replace(f.name, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(f.name)


def prepare_home(s: Settings, model: str, base_url: str, context: int) -> Tuple[str, str]:
    """Write a Codex home for exactly these settings.

    Native homes are keyed by their contents. Each shim run owns a disposable
    directory so its exit cleanup cannot remove another run's state.
    """
    work = os.path.join(STATE, "work")
    homes = os.path.join(STATE, "homes")
    os.makedirs(work, exist_ok=True)
    os.makedirs(homes, exist_ok=True)
    try:
        cua = load_cua_server(find_plugin_manifest())
        base = pick_profile(load_model_cache())
        entry = build_catalog_entry(base, model, context, s.text_only, s.allow_shell)
    except (OSError, ValueError) as e:
        die(str(e))
    catalog_text = json.dumps({"models": [entry]})
    if s.shim_mode == "shim":
        home = tempfile.mkdtemp(prefix="shim-", dir=homes)
    else:
        key_src = catalog_text + "|" + render_codex_config(
            cua, model=model, base_url=base_url, effort=s.effort, catalog_path="", api_key_env=s.api_key_env,
            allow_shell=s.allow_shell, idle_timeout_ms=s.idle_timeout * 1000)
        home = os.path.join(homes, hashlib.sha1(key_src.encode()).hexdigest()[:12])
        os.makedirs(home, mode=0o700, exist_ok=True)
        os.chmod(home, 0o700)
    catalog = os.path.join(home, "catalog.json")
    try:
        _write_atomic(catalog, catalog_text)
        _write_atomic(os.path.join(home, "config.toml"), render_codex_config(
            cua, model=model, base_url=base_url, effort=s.effort, catalog_path=catalog,
            api_key_env=s.api_key_env if s.shim_mode == "native" else None,
            allow_shell=s.allow_shell, idle_timeout_ms=s.idle_timeout * 1000))
    except BaseException:
        if s.shim_mode == "shim":  # the caller never learns the name of this directory
            shutil.rmtree(home, ignore_errors=True)
        raise
    os.utime(home)
    _prune_homes(homes, keep=home)
    return home, work


def _prune_homes(homes: str, keep: str, max_age_days: int = 7) -> None:
    cutoff = time.time() - max_age_days * 86400
    for d in glob.glob(os.path.join(homes, "*")):
        if d == keep or not re.fullmatch(r"[0-9a-f]{12}|shim-[a-zA-Z0-9_-]+", os.path.basename(d)) or os.path.islink(d):
            continue
        try:
            if os.path.getmtime(d) >= cutoff or not os.path.isfile(os.path.join(d, "catalog.json")):
                continue
            with open(os.path.join(d, "config.toml"), "rb") as f:
                if not f.readline(200).startswith(b"# Generated by cu-local "):
                    continue
        except OSError:
            continue
        shutil.rmtree(d, ignore_errors=True)


# A probe that gets no answer costs minutes, so repeat it once an hour and not on every run.
PROBE_RETRY = 3600


def decide_shim(s: Settings, model: str) -> str:
    if s.shim in ("on", "off"):
        return "shim" if s.shim == "on" else "native"
    cfg = load_user_config()
    key = "%s|%s|%s" % (s.endpoint, model, s.effort)  # a server can take one effort and refuse another
    if key in cfg.get("probe", {}):
        return cfg["probe"][key]
    if 0 <= time.time() - cfg.get("probe_slow", {}).get(key, 0) < PROBE_RETRY:
        info("/responses gave no answer when probed within the last hour; using shim mode (--shim off tries it anyway)")
        return "shim"
    info("probing %s/responses (can take a few minutes; --shim on skips it)..." % s.endpoint)
    outcome = probe_outcome(probe_responses(s.endpoint, model, s.api_key, effort=s.effort))
    if outcome == "busy":
        info("native probe temporarily unavailable; using shim for this run")
        return "shim"
    if outcome == "slow":
        with edit_user_config() as cfg:
            cfg.setdefault("probe_slow", {})[key] = int(time.time())
        info("no answer in time; using shim mode for the next hour")
        return "shim"
    mode = "native" if outcome == "yes" else "shim"
    with edit_user_config() as cfg:
        cfg.setdefault("probe", {})[key] = mode
    info("using %s mode" % mode)
    return mode


def cmd_run(ns: argparse.Namespace, extra: List[str]) -> int:
    s = Settings(ns)
    codex = codex_binary()
    if not executable_file(codex):
        die("Codex missing or not executable at %s. Install the ChatGPT desktop app (with Codex) or set CU_CODEX." % codex)
    model, ctx = resolve_model(s)
    context = s.context_for(ctx)
    if not context:
        context = 131072
        info("note: the server does not say how much context it has, so Codex is told %d tokens. Pass --context N "
             "if it has less%s" % (context, ", or save it with: cu-local doctor --context N --save" if s.is_saved else ""))
    elif not s.context_flag and context < (s.context_saved or 0):
        info("note: the server lists %d tokens of context, so the saved %d is not used" % (context, s.context_saved))
    s.shim_mode = decide_shim(s, model)
    with contextlib.ExitStack() as resources:
        base_url = s.endpoint
        if s.shim_mode == "shim":
            shim = start_shim(s.endpoint, text_only=s.text_only, replay_reasoning=s.replay_reasoning,
                              api_key=s.api_key, log=os.path.join(STATE, "shim.log"), timeout=s.idle_timeout)
            resources.enter_context(shim)
            resources.callback(shim.shutdown)
            base_url = "http://127.0.0.1:%d/v1" % shim.server_address[1]
        home, work = prepare_home(s, model, base_url, context)
        if s.shim_mode == "shim":
            resources.callback(shutil.rmtree, home, ignore_errors=True)
        if screen_locked():
            info("warning: the screen is locked, so Computer Use will not see any window until you unlock it")
        env = dict(os.environ, CODEX_HOME=home)
        # Codex would send requests for the shim on 127.0.0.1 to HTTP_PROXY, task and all.
        for name in [n for n in ("NO_PROXY", "no_proxy") if n in env] or ["NO_PROXY", "no_proxy"]:
            hosts = [h.strip() for h in env.get(name, "").split(",") if h.strip()]
            if "*" not in hosts:
                env[name] = ",".join(hosts + [h for h in LOOPBACK if h not in hosts])
        if s.api_key:
            env[s.api_key_env] = s.api_key  # in native mode Codex reads the variable itself
        # "--", because an extra flag that takes several values (-i a.png) would take the task for one more.
        argv = [codex, "exec", "--skip-git-repo-check", "-C", ns.cwd or work] + extra + ([] if "--" in extra else ["--"]) + [ns.task]
        if ns.verbose:
            info("model=%s context=%d mode=%s text_only=%s" % (model, context, s.shim_mode, s.text_only))
        return _run_codex(argv, env)


def _run_codex(argv: List[str], env: Dict[str, str]) -> int:
    stdin = None
    if not os.isatty(0) and argv[-1] != "-":
        # codex exec would read this to the end and add it to the task: in a `while read` loop that is every
        # remaining line, and an open pipe never ends.
        stdin = subprocess.DEVNULL
        with contextlib.suppress(OSError):  # stdin may be closed
            if not stat.S_ISCHR(os.fstat(0).st_mode):  # not /dev/null
                info("note: piped input is not part of the task; `cu-local run -` reads the task from it")
    proc = subprocess.Popen(argv, env=env, stdin=stdin)

    def forward(signum: int, _frame: Any) -> None:
        with contextlib.suppress(ProcessLookupError):
            proc.send_signal(signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, forward)
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        # The terminal already sent SIGINT to Codex (same process group); just wait for it.
        try:
            rc = proc.wait(15)
        except subprocess.TimeoutExpired:
            rc = 130
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return 128 - rc if rc < 0 else rc


def cmd_shim(ns: argparse.Namespace) -> int:
    key = read_api_key(ns.api_key_env)
    srv = start_shim(ns.upstream, host=ns.host, port=ns.port, text_only=ns.text_only,
                     replay_reasoning=ns.replay_reasoning, api_key=key, model_override=ns.model,
                     allow_origins=tuple(ns.allow_origin))
    info("Responses shim on http://%s:%d/v1 -> %s/chat/completions" % (ns.host, srv.server_address[1], ns.upstream))
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


# --------------------------------------------------------------------------- doctor

def _mark(ok: Optional[bool]) -> str:
    sym = {True: "✓", False: "✗", None: "!"}[ok]
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return sym
    return {True: "\033[32m", False: "\033[31m", None: "\033[33m"}[ok] + sym + "\033[0m"


def cmd_doctor(ns: argparse.Namespace) -> int:
    fatal = False

    def row(ok: Optional[bool], what: str, detail: str = "") -> None:
        nonlocal fatal
        print("  %s %-34s %s" % (_mark(ok), what, detail))
        if ok is False:
            fatal = True

    print("cu-local %s doctor\n" % __version__)
    print("Mac")
    if sys.platform == "darwin":
        row(True, "macOS", subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip())
        if screen_locked():
            row(False, "screen unlocked", "the screen is locked: Computer Use can't see any window until you unlock")
    else:
        row(None, "macOS", "not macOS (%s): only endpoint checks are meaningful here" % sys.platform)
    row(sys.version_info >= (3, 9), "python3", sys.version.split()[0])
    codex = codex_binary()
    ready = executable_file(codex)
    row(ready, "Codex in ChatGPT.app", codex if ready else "missing or not executable: %s" % codex)
    try:
        man = find_plugin_manifest()
        load_cua_server(man)
        row(True, "Computer Use plugin", os.path.basename(os.path.dirname(man)))
    except (OSError, ValueError) as e:
        row(False, "Computer Use plugin", str(e))
    try:
        prof = pick_profile(load_model_cache())
        build_catalog_entry(prof, "probe", 32768, False)
        row(True, "Codex model profile", "cloning %s" % prof.get("slug"))
    except (OSError, ValueError) as e:
        row(False, "Codex model profile", str(e))

    settings = Settings(ns, require_endpoint=False)
    endpoint, key = settings.endpoint, settings.api_key
    print("\nEndpoint %s" % (endpoint or "(none)"))
    if not endpoint:
        row(False, "endpoint", "pass --endpoint http://host:port/v1")
        return 1

    def why(probe: Dict[str, Any]) -> str:
        return redact(": ".join(str(probe[k]) for k in ("reason", "detail") if probe.get(k)), key)

    if settings.api_key_env:
        row(True if key else None, "API key", "$%s%s%s" % (
            settings.api_key_env, "" if key else " is not set", "" if ns.api_key_env else " (saved; --api-key-env '' for none)"))
    try:
        models = list_models(endpoint, key)
        row(True, "GET /models", ", ".join(m["id"] for m in models[:4]))
    except Exception as e:  # noqa: BLE001
        problem = redact(str(e), key)
        if not settings.model or not isinstance(e, RuntimeError):
            row(False, "GET /models", problem)
            return 1
        # The server answered, only not with a list. run does without it as long as it knows the model.
        row(None, "GET /models", "%s -> going on with %s" % (problem, settings.model))
        models = []
    if not models and not settings.model:
        row(False, "model", "no model IDs advertised: pass --model")
        return 1
    model = settings.model or models[0]["id"]
    if models and not {model, model + ":latest"} & {m["id"] for m in models}:
        row(None, "model", "%s is not in the /models list%s" % (model, "" if ns.model else ": pass --model to change it"))
    listed = detect_context(models, model)
    ctx = settings.context_for(listed)
    if ctx:
        source = []
        if ctx != listed:
            source = ["--context" if settings.context_flag else "saved"] + (["/models lists %d" % listed] if listed else [])
        row(True if 32768 <= ctx <= (listed or ctx) else None, "context window", "%d tokens%s%s" % (
            ctx, " (%s)" % "; ".join(source) if source else "", "" if ctx >= 32768 else ": cu-local needs >= 32k"))
    else:
        row(None, "context window", "the server does not say, so run assumes 131072: if it has less, pass --context N")
    pr, pc = probe_responses(endpoint, model, key, effort=settings.effort), None
    if probe_outcome(pr) in ("slow", "busy"):
        # Overloaded, still loading the model, or a route that never works? Once chat works, ask again to find out.
        pc = probe_chat(endpoint, model, key)
        if pc.get("ok"):
            pr = probe_responses(endpoint, model, key, timeout=60, attempts=1, effort=settings.effort)
    if pr.get("ok"):
        row(True, "native /responses + tools", "%.1fs" % pr["seconds"])
        mode = "native"
    else:
        row(None, "native /responses + tools", "%s -> will use the built-in shim" % why(pr))
        mode = "shim"
    pc = pc or probe_chat(endpoint, model, key)
    row(pc.get("ok") if mode == "shim" else (pc.get("ok") or None), "chat tool calling",
        "%.1fs" % pc["seconds"] if pc.get("ok") else why(pc))
    if mode == "shim" and not pc.get("ok"):
        print("\nBoth endpoint tool checks failed. Check the server settings and retry.")
        return 1
    pi, checked = probe_chat(endpoint, model, key, image=True), True
    if probe_outcome(pi, image=True) in ("slow", "busy"):
        # The same question: does the server fail on images only, or on everything right now?
        checked = bool(probe_chat(endpoint, model, key).get("ok"))
        if checked:
            pi = probe_chat(endpoint, model, key, image=True, timeout=60)
    problem = why(pi) or "it answered %r" % pi.get("answer")
    if checked:
        text_only = not pi.get("ok")
        row(None if text_only else True, "image input", "no vision (%s): will run --text-only" % problem if text_only else "ok")
    else:
        text_only = settings.text_only  # what is saved for this endpoint and model, if anything
        row(None, "image input", "%s: could not check, %s" % (
            problem, "keeping --text-only" if text_only else "images stay on (--text-only turns them off)"))

    flags = ["--endpoint", endpoint, "--model", model]
    if settings.api_key_env or ns.api_key_env == "":
        flags.extend(["--api-key-env", settings.api_key_env or ""])
    flags.extend(["--shim", "on" if mode == "shim" else "off"])
    # The command has to do what was checked here, also where something else is saved.
    if text_only or settings.text_only:
        flags.append("--text-only" if text_only else "--no-text-only")
    if ctx and (ctx != listed or ctx > (settings.context_saved or ctx)):
        flags.extend(["--context", str(ctx)])
    print('\nRecommended: cu-local run %s "<task>"' % shlex.join(flags))
    if ns.save:
        with edit_user_config() as cfg:
            cfg.update({"endpoint": endpoint, "model": model, "shim": "on" if mode == "shim" else "off",
                        "text_only": text_only})
            for field, value in (("api_key_env", settings.api_key_env), 
                                 # run asks the server every time, so a saved copy of its answer could only go stale
                                 ("context", ctx if ctx != listed else None)):
                if value is None:
                    cfg.pop(field, None)
                else:
                    cfg[field] = value
        print("Saved to %s" % USER_CONFIG)
    print("\n%s" % ("Some checks failed (see ✗ above)." if fatal else "All checks passed." if checked else
                    "Nothing failed, but image input could not be checked. Run doctor again later."))
    return 1 if fatal else 0


# --------------------------------------------------------------------------- bench

BENCH_TASKS = {
    "finder": ("Using ONLY the computer-use tools, use the Finder app: open a Finder window showing the folder "
               "{dir}, create a new folder inside it named made, then rename that folder to renamed. "
               "Confirm from the Finder UI."),
    "calculator": ("Using ONLY the computer-use tools, use the Calculator app to compute 48271 multiplied by 9137 "
                   "by operating its UI. Reply with only the number shown in the Calculator display."),
    "textedit": ("Using ONLY the computer-use tools, use the TextEdit app: create a new document, make it plain "
                 "text, type exactly the line: cu-local bench {token} and save it with the name bench.txt in the "
                 "folder {dir}. Confirm from the TextEdit UI."),
}


def bench_verify(task: str, d: str, last: str, token: str) -> bool:
    if task == "finder":
        return os.path.isdir(os.path.join(d, "renamed")) and not os.path.exists(os.path.join(d, "made"))
    if task == "calculator":
        # Judge the number, not its dressing: invisible marks copied from the display, markdown, quotes, a full stop.
        dressing = " \t\r\n*_`\"'“”‘’"
        answer = re.sub("[\u061c\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]", "", last).strip()
        answer = answer.strip(dressing).removesuffix(".").rstrip(dressing)
        groups = (("441", "052", "127"), ("44", "10", "52", "127"))
        return answer == "441052127" or any(
            answer == sep.join(parts) for parts in groups for sep in (",", ".", " ", "\u00a0", "\u202f", "'", "’")
        )
    if task == "textedit":
        with contextlib.suppress(OSError):
            with open(os.path.join(d, "bench.txt"), errors="replace") as f:
                line = "cu-local bench %s" % token
                return f.read() in (line, line + "\n")
    return False


def _kill_group(p: "subprocess.Popen[Any]") -> None:
    """Stop a task's whole process group. Must not raise: the bench still has results to write."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            p.poll()  # Reap the leader so its zombie cannot keep an empty group visible.
            os.killpg(p.pid, 0)
            time.sleep(0.05)
    except (ProcessLookupError, PermissionError):
        pass  # macOS reports EPERM, not ESRCH, while the last members are exiting or zombies
    finally:  # also when Ctrl-C or a signal cuts the wait short
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(10)


BENCH_APPS = ("Calculator", "TextEdit")


def _running(app: str) -> bool:
    return subprocess.run(["pgrep", "-x", app], capture_output=True).returncode == 0


def _quit_apps(enabled: bool) -> None:
    if not enabled:
        return
    for app in BENCH_APPS:
        subprocess.run(["pkill", "-x", app], capture_output=True)


def cmd_bench(ns: argparse.Namespace, extra: List[str]) -> int:
    # The workers run in their own sessions, so a closed terminal does not reach them: stop them from here.
    stops = [signal.SIGTERM]
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:  # ignored under nohup: keep it that way
        stops.append(signal.SIGHUP)

    launching, stopped_by = False, []

    def on_term(signum: int, _frame: Any) -> None:
        for sig in stops:  # a closing terminal can send SIGHUP twice: a repeat must not cut the cleanup short
            signal.signal(sig, signal.SIG_IGN)
        stopped_by.append(signum)
        if not launching:  # else the loop below stops, once it holds the worker it has to clean up
            raise SystemExit(128 + signum)  # unwinds through the worker cleanup
    for sig in stops:
        signal.signal(sig, on_term)

    def on_int(signum: int, _frame: Any) -> None:
        if launching:  # Ctrl-C while Popen has forked but not returned: stop once the worker is in hand
            stopped_by.append(signum)
            return
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, on_int)
    tasks = [t.strip() for t in ns.tasks.split(",") if t.strip()]
    if ns.repeats < 1 or ns.timeout < 1:
        die("--repeats and --timeout must both be positive")
    if not tasks or len(set(tasks)) != len(tasks):
        die("--tasks must contain at least one task and no duplicates")
    for t in tasks:
        if t not in BENCH_TASKS:
            die("unknown task %s (choose from %s)" % (t, ", ".join(BENCH_TASKS)))
    key = Settings(ns, require_endpoint=False).api_key  # stops here, with the reason, if the settings are malformed
    # A visible folder: hidden paths (~/.cu-local) make Save dialogs needlessly hard.
    parent = os.path.realpath(os.path.expanduser(ns.out))
    os.makedirs(parent, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    root = os.path.join(parent, stamp)
    try:
        os.mkdir(root, 0o700)
    except FileExistsError:
        root = tempfile.mkdtemp(prefix=stamp + "-", dir=parent)
    me = os.path.abspath(sys.argv[0])
    results: List[Dict[str, Any]] = []
    report = os.path.join(root, "results.json")

    def save_report() -> int:
        """Write results.json and return how many runs passed. After every task: a stopped bench keeps what it has,
        and "planned" shows that something is missing."""
        passed = sum(1 for r in results if r["ok"])
        _write_atomic(report, json.dumps({
            "version": __version__, "endpoint_kind": ns.label or "", "passed": passed, "total": len(results),
            "planned": ns.repeats * len(tasks), "results": results}, indent=2))
        return passed

    open_apps = [a for a in BENCH_APPS if _running(a)]
    if open_apps and not ns.quit_apps:
        info("%s already open. The bench works around open windows; pass --quit-apps to quit them "
             "between tasks for cleaner runs (unsaved documents in them would be lost)." % " and ".join(open_apps))
    print("cu-local bench -> %s\n" % root)
    for rep in range(1, ns.repeats + 1):
        for t in tasks:
            if screen_locked():
                info("the screen is locked: Computer Use can't see windows. Stopping the bench (unlock and re-run).")
                results.append({"task": t, "rep": rep, "ok": False, "skipped": "screen locked"})
                break
            token = uuid.uuid4().hex[:8]
            d = os.path.join(root, "%s-%d" % (t, rep))
            os.makedirs(d)
            _quit_apps(ns.quit_apps)
            time.sleep(1.5 if ns.quit_apps else 0)
            prompt = BENCH_TASKS[t].format(dir=d, token=token)
            argv = [sys.executable, me, "run", "--task", prompt]
            for flag in ("endpoint", "model", "shim", "context", "effort", "api_key_env", "idle_timeout"):
                v = getattr(ns, flag, None)
                if v is not None:
                    argv += ["--" + flag.replace("_", "-"), str(v)]
            for flag in ("replay_reasoning", "allow_shell"):
                if getattr(ns, flag, False):
                    argv.append("--" + flag.replace("_", "-"))
            if ns.text_only is not None:
                argv.append("--text-only" if ns.text_only else "--no-text-only")
            argv += ["--", "--json", "-o", os.path.join(d, "last.txt")] + extra
            t0 = time.time()
            with open(os.path.join(d, "events.jsonl"), "w") as out, open(os.path.join(d, "stderr.txt"), "w") as err:
                # Own process group, so a timeout also stops Codex and the Computer Use server.
                launching = True
                p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
                rc = 124
                try:
                    launching = False
                    if stopped_by:
                        raise SystemExit(128 + stopped_by[0])
                    rc = p.wait(timeout=ns.timeout)
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    # Ctrl-C does not reach a detached session: stop it on every exit path.
                    if rc == 124 or p.poll() is None:
                        _kill_group(p)
            secs = time.time() - t0
            last = ""
            with contextlib.suppress(OSError):
                with open(os.path.join(d, "last.txt"), errors="replace") as f:
                    last = f.read()
            ok = rc == 0 and bench_verify(t, d, last, token)
            usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
            calls = shell = 0
            failure = ""
            with open(os.path.join(d, "events.jsonl"), errors="replace") as f:
                for line in f:
                    with contextlib.suppress(ValueError, AttributeError, TypeError):  # not shaped like an event
                        e = json.loads(line)
                        if e.get("type") == "turn.completed":
                            for k in usage:
                                usage[k] += int((e.get("usage") or {}).get(k) or 0)
                        if e.get("type") in ("error", "turn.failed"):
                            failure = str(e.get("message") or (e.get("error") or {}).get("message") or "")
                        it = e.get("item") or {}
                        if e.get("type") == "item.completed" and it.get("type") == "mcp_tool_call":
                            calls += 1
                        if e.get("type") == "item.completed" and it.get("type") == "command_execution":
                            shell += 1
            r = {"task": t, "rep": rep, "ok": ok, "rc": rc, "seconds": round(secs, 1), "tool_calls": calls,
                 "shell_calls": shell, **usage}
            results.append(r)
            save_report()
            print("  %s %-10s #%d  %6.1fs  %3d calls  %8d in  %6d out" % (
                _mark(ok), t, rep, secs, calls, usage["input_tokens"], usage["output_tokens"]))
            if rc not in (0, 124):
                if not failure:  # Codex reports a failed turn as an event, and cu-local its own errors on stderr
                    with open(os.path.join(d, "stderr.txt"), errors="replace") as f:
                        failure = "".join(f.read().strip().splitlines()[-1:])
                print("      exit %d: %s" % (rc, error_text(failure, key)))
        if results and results[-1].get("skipped"):
            break
    _quit_apps(ns.quit_apps)
    passed = save_report()
    if any(r.get("skipped") for r in results):
        print("\nStopped early: the screen is locked. Unlock the Mac and run again.")
        return 2
    print("\n%d/%d passed. Results: %s" % (passed, len(results), report))
    return 0 if passed == len(results) else 1


# --------------------------------------------------------------------------- CLI

def add_endpoint_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--endpoint", help="OpenAI-compatible base URL, e.g. http://gpu-box:8000/v1 (env CU_ENDPOINT)")
    p.add_argument("--model", help="model id (default: first from /v1/models; env CU_MODEL)")
    p.add_argument("--api-key-env", help="name of the env var holding the endpoint's API key ('' for none, even if one is saved)")


def add_run_args(p: argparse.ArgumentParser) -> None:
    add_endpoint_args(p)
    p.add_argument("--shim", choices=["auto", "on", "off"], help="Responses->Chat shim (default auto: probe, then remember the answer)")
    p.add_argument("--text-only", action=argparse.BooleanOptionalAction, default=None,
                   help="model has no vision; never send images (--no-text-only overrides a saved --text-only)")
    p.add_argument("--context", type=int, help="context window to tell Codex (default: what the server says or what is "
                                               "saved, whichever is smaller; else 131072)")
    p.add_argument("--effort", choices=["none", "low", "medium", "high"],
                   help="reasoning effort (default low; none turns thinking off, which is fastest for UI work)")
    p.add_argument("--replay-reasoning", action="store_true", help="shim: send prior reasoning back as reasoning_content")
    p.add_argument("--idle-timeout", type=int, help="seconds to wait for a slow backend between tokens (default 600)")
    p.add_argument("--allow-shell", action="store_true", help="also give the model a shell (off by default)")


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: List[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="cu-local", description="Run Codex Computer Use on your Mac with your own model.")
    ap.add_argument("--version", action="version", version="cu-local " + __version__)
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("run", help="run one computer-use task")
    add_run_args(p)
    p.add_argument("--cwd", help="working directory for Codex (default ~/.cu-local/work)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("task_pos", nargs="?", metavar="TASK", help="what to do, in plain language (- reads it from stdin)")
    p.add_argument("--task", help=argparse.SUPPRESS)

    p = sub.add_parser("doctor", help="check this Mac and an endpoint, recommend settings")
    add_endpoint_args(p)
    p.add_argument("--context", type=int, help="context window of the server, if it does not say (Ollama does not)")
    p.add_argument("--save", action="store_true", help="save the endpoint and recommended settings as defaults")

    p = sub.add_parser("shim", help="serve the Responses->Chat shim standalone")
    p.add_argument("--upstream", required=True, help="Chat Completions base URL, e.g. http://localhost:8080/v1")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8077)
    p.add_argument("--model", help="override the model id sent upstream")
    p.add_argument("--text-only", action="store_true")
    p.add_argument("--replay-reasoning", action="store_true")
    p.add_argument("--api-key-env")
    p.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN",
                   help="also serve browser requests from this origin, e.g. http://gpu-box:3000 (* for any; repeatable)")

    p = sub.add_parser("bench", help="run the reference tasks and verify the results")
    add_run_args(p)
    p.add_argument("--tasks", default="finder,calculator,textedit")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--timeout", type=int, default=600, help="seconds per task")
    p.add_argument("--label", help="free-text label stored in results.json")
    p.add_argument("--out", default="~/cu-local-bench", help="results folder (default ~/cu-local-bench; keep it visible)")
    p.add_argument("--quit-apps", action="store_true",
                   help="quit Calculator and TextEdit before each task (loses unsaved documents in them)")

    ns = ap.parse_args(argv)
    if ns.cmd == "run":
        ns.task = ns.task or ns.task_pos
        if not ns.task:
            die('usage: cu-local run [options] "task"')
        return cmd_run(ns, extra)
    if ns.cmd == "doctor":
        return cmd_doctor(ns)
    if ns.cmd == "shim":
        return cmd_shim(ns)
    if ns.cmd == "bench":
        return cmd_bench(ns, extra)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
