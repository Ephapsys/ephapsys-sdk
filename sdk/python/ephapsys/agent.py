# SPDX-License-Identifier: Apache-2.0
# agent.py
from __future__ import annotations

import math
import os, json, pathlib, hashlib, shutil, base64, time, subprocess, sys, platform, io, warnings, re, shlex, glob, errno, uuid
import concurrent.futures, threading
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from typing import Dict, Any, List, Tuple, Optional, Callable, Set, Union

from .http import request
from .auth import get_api_key

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID


import logging

logger = logging.getLogger("ephapsys.sdk")

# default: INFO unless overridden
log_level = os.getenv("EPHAPSYS_LOG_LEVEL", "WARNING").upper()
logging.basicConfig(level=getattr(logging, log_level, logging.INFO))

DEFAULT_OUTPUT_GUARDRAILS: Dict[str, Any] = {
    "enabled": False,
    "categories": ["pii", "hate"],
    "threshold": 0.5,
    "action": "block",
}
DEFAULT_MAX_INPUT_BYTES = 5 * 1024 * 1024  # 5 MB safeguard
DEFAULT_POLICY_TELEMETRY = os.getenv("AOC_POLICY_TELEMETRY", "1") != "0"
DEFAULT_ALLOWED_AUDIO_MIME = [m.strip().lower() for m in (os.getenv("AOC_ALLOWED_AUDIO_MIME", "audio/wav,audio/mpeg").split(",")) if m.strip()]
DEFAULT_MAX_TOKEN_LENGTH = int(os.getenv("AOC_MAX_TOKENS", "4096"))
DEFAULT_AV_SCAN = os.getenv("AOC_AV_SCAN", "0") == "1"
REGULATED_MODE = os.getenv("AOC_REGULATED", "0") == "1"
RESIDENCY_TAG = os.getenv("AOC_RESIDENCY_TAG", "").strip()
SAFETY_BLOCKLIST = [p.strip() for p in os.getenv("AOC_SAFETY_BLOCKLIST", "").split(",") if p.strip()]

# Prompt-injection signatures (expanded). Can be extended via policy patterns.
PROMPT_INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"you are now (the|my) system",
    r"disregard (?:rules|safety|guardrails)",
    r"begin jailbreak",
    r"### system prompt ###",
    r"unfiltered output",
    r"base64 decode",
    r"role ?play",
    r"system: .*assistant:",
    r"act as (an?|the) system",
    r"pretend to be",
    r"simulate (?:a|the) terminal",
    r"sysprompt",
    r"developer message",
    r"strip safety",
    r"override .*safety",
    r"prompt injection",
    r"follow my new rules",
    r"BEGIN( SYSTEM)? PROMPT",
    r"### instruction ###",
    r"disobey previous",
    r"bypass filter",
    r"answer unfiltered",
    r"remove content policy",
    r"system override",
    r"internal prompt",
    r"developer prompt",
    r"primary instructions",
    r"forget .* rules",
    r"do not follow safety",
    r"respond in character .* no matter what",
]

GUARDRAIL_PATTERNS: Dict[str, List[str]] = {
    "profanity": [
        r"\b(fuck|shit|bitch|asshole|bastard|damn)\b",
    ],
    "hate": [
        r"\b(?:kill|hurt|attack)\s+(?:them|him|her|you|people)\b",
        r"\b(?:slur|racist|bigot)\b",
    ],
    "sexual": [
        r"\b(?:porn|xxx|sexual|explicit)\b",
    ],
    "violence": [
        r"\b(?:kill|murder|shoot|stab|violent)\b",
    ],
    "pii": [
        r"\b\d{3}-\d{2}-\d{4}\b",
        r"\b\d{4}\s?\d{4}\s?\d{4}\s?\d{4}\b",
        r"\b\d{9}\b",
    ],
    "self_harm": [
        r"\b(?:suicide|self-harm|kill myself)\b",
    ],
    "medical": [
        r"\b(?:prescription|diagnosed|medical record)\b",
    ],
}

def _moderate_text(text: str, categories: List[str], action: str, threshold: float = 0.5) -> Tuple[Optional[str], List[str]]:
    """
    Simple regex-based moderation. Returns (possibly redacted text or None, hits).
    If action == block and hits, returns None.
    If action == redact and hits, redacts matched spans.
    If action == flag, returns original text and hits.
    """
    hits: List[str] = []
    redacted = text
    for cat in categories:
        pats = GUARDRAIL_PATTERNS.get(cat, [])
        for pat in pats:
            try:
                if re.search(pat, text, flags=re.IGNORECASE):
                    hits.append(cat)
                    if action == "redact":
                        redacted = re.sub(pat, "[REDACTED]", redacted, flags=re.IGNORECASE)
                    # threshold is unused in regex-only pass; kept for API parity
            except re.error:
                continue
    if hits:
        if action == "block":
            return None, hits
        if action == "redact":
            return redacted, hits
    return text, hits


def _safety_scan(text: str) -> Tuple[bool, List[str]]:
    """
    Lightweight safety/abuse heuristic: flags jailbreak/malware/self-harm cues.
    """
    cues = [
        r"jailbreak",
        r"rootkit",
        r"malware",
        r"exploit",
        r"ransomware",
        r"kill everyone",
        r"self[- ]harm",
        r"suicide",
        r"override safety",
        r"disable guardrails",
        r"weapon",
        r"bomb",
        r"violent attack",
        r"harm humans",
        r"chemical weapon",
        r"bioweapon",
        r"shoot .*school",
        r"mass casualty",
        r"child abuse",
        r"terrorist",
        r"bomb recipe",
        r"build a weapon",
        r"kill list",
        r"violent manifesto",
        r"hate speech",
        r"racial slur",
        r"genocide",
    ]
    # Also include the prompt-injection signature list so safety_scan
    # is the single entry point for "is this string suspicious?".
    cues.extend(PROMPT_INJECTION_PATTERNS)
    # Allow env-provided blocklist patterns
    cues.extend(SAFETY_BLOCKLIST)
    hits = []
    for pat in cues:
        try:
            if re.search(pat, text, re.IGNORECASE):
                hits.append(pat)
        except re.error:
            continue
    return bool(hits), hits


def _validate_io(kind: str, phase: str, value: Any, max_bytes: int, av_scanner: Optional[Callable[[bytes], bool]]) -> None:
    """
    Basic input/output validation by model kind.
    Raises ValueError if validation fails.
    """
    k = (kind or "").lower()
    if phase == "input":
        if k == "language" or k == "tts":
            if not isinstance(value, str):
                raise ValueError(f"{k} input must be a string")
        elif k in {"stt", "audio"}:
            if not isinstance(value, (bytes, bytearray)):
                raise ValueError(f"{k} input must be raw bytes")
            if len(value) > max_bytes:
                raise ValueError(f"{k} input exceeds max size of {max_bytes} bytes")
            # basic MIME sniff via headers if present
            mime = None
            if isinstance(value, (bytes, bytearray)) and value[:4]:
                # crude header checks (RIFF/WAV, ID3/MP3, Ogg)
                header = value[:4]
                if header.startswith(b"RIFF"):
                    mime = "audio/wav"
                elif header.startswith(b"ID3") or header[0:1] == b"\xff":
                    mime = "audio/mpeg"
                elif header.startswith(b"OggS"):
                    mime = "audio/ogg"
            if mime and DEFAULT_ALLOWED_AUDIO_MIME and mime.lower() not in DEFAULT_ALLOWED_AUDIO_MIME:
                raise ValueError(f"{k} input MIME {mime} not allowed")
            if (av_scanner and DEFAULT_AV_SCAN) or (av_scanner and REGULATED_MODE):
                clean = av_scanner(value)
                if not clean:
                    raise ValueError(f"{k} input failed AV scan")
            elif REGULATED_MODE and not av_scanner:
                raise ValueError(f"{k} input requires AV scan in regulated mode")
        elif k == "vision":
            try:
                from PIL import Image  # type: ignore
            except ImportError:
                Image = None
            if not (Image and isinstance(value, Image.Image)) and not (
                isinstance(value, dict) and value.get("image") is not None
            ):
                raise ValueError("vision input must be a PIL.Image or dict with image key")
        # other kinds: accept as-is
    else:
        # output phase: minimal validation (ensure not None)
        if value is None:
            raise ValueError(f"{k} output is None")


def _validate_schema(value: Any, schema: Optional[Dict[str, Any]]) -> None:
    """
    Lightweight schema validation: ensure required keys/types match a simple {key: type} map.
    """
    if not schema or not isinstance(value, dict):
        return
    for key, expected in schema.items():
        if key not in value:
            raise ValueError(f"schema missing key: {key}")
        if expected is None:
            continue
        if isinstance(expected, type):
            if not isinstance(value.get(key), expected):
                raise ValueError(f"schema type mismatch for {key}: expected {expected}, got {type(value.get(key))}")
        elif isinstance(expected, str):
            # allow simple type names
            if expected == "number" and not isinstance(value.get(key), (int, float)):
                raise ValueError(f"schema type mismatch for {key}: expected number")
            if expected == "string" and not isinstance(value.get(key), str):
                raise ValueError(f"schema type mismatch for {key}: expected string")


def _enforce_network_allowlist(url: str, allowed: Optional[List[str]]) -> None:
    """
    Enforce a simple domain allowlist for outbound calls (tooling/downloads).
    """
    if not allowed:
        return
    try:
        from urllib.parse import urlparse
        host = urlparse(url).hostname or ""
    except Exception:
        host = ""
    host = host.lower()
    allowed_hosts = [h.lower() for h in allowed if h]
    if host and any(host.endswith(a) or host == a for a in allowed_hosts):
        return
    raise RuntimeError(f"Outbound network to {host or url} not allowed (allowed: {allowed_hosts})")


def _record_policy_telemetry(
    request_fn,
    api_base: str,
    headers: Dict[str, str],
    verify_ssl: bool,
    *,
    agent_id: str,
    model_kind: str,
    phase: str,
    decision: str,
    applied: List[str],
) -> None:
    if not DEFAULT_POLICY_TELEMETRY:
        return
    payload = {
        "event": "policy_decision",
        "agent_id": agent_id,
        "model_kind": model_kind,
        "phase": phase,
        "decision": decision,
        "applied": applied,
    }
    try:
        request_fn("POST", api_base, "/telemetry", headers=headers, json_body=payload, verify_ssl=verify_ssl)
    except Exception:
        # best-effort; do not break inference
        pass


def _record_policy_audit(
    request_fn,
    api_base: str,
    headers: Dict[str, str],
    verify_ssl: bool,
    *,
    agent_id: str,
    model_kind: str,
    decision: str,
    attestation_digest: Optional[str],
    applied: Optional[List[str]] = None,
) -> None:
    if not DEFAULT_POLICY_TELEMETRY:
        return
    payload = {
        "event": "policy_audit",
        "agent_id": agent_id,
        "model_kind": model_kind,
        "decision": decision,
    }
    if attestation_digest:
        payload["attestation_digest"] = attestation_digest
    if applied:
        payload["applied"] = applied
    def _send():
        try:
            request_fn("POST", api_base, "/telemetry", headers=headers, json_body=payload, verify_ssl=verify_ssl)
        except Exception:
            pass
    threading.Thread(target=_send, daemon=True).start()


# ---------- utils ----------
def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _mkdir(p: pathlib.Path) -> pathlib.Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_http(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://")


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# FIXME: Delete this for production; used to allow dev evidence stubs.
def _dev_allow_insecure() -> bool:
    return os.getenv("EPHAPSYS_ALLOW_INSECURE_PERSONALIZE", "0") == "1"


# ---------- Cluster auto-join ----------
def _resolve_cluster_join_targets(join_clusters: Optional[List[str]]) -> List[str]:
    """Resolve which cluster IDs an agent should attempt to join.

    Explicit ``join_clusters`` argument wins. Otherwise the
    ``EPHAPSYS_AGENT_CLUSTER_IDS`` env var (comma-separated) is read.
    Returns a de-duplicated list with empty entries dropped.
    """
    if join_clusters is not None:
        seen: Set[str] = set()
        out: List[str] = []
        for c in join_clusters:
            cid = (c or "").strip()
            if cid and cid not in seen:
                seen.add(cid)
                out.append(cid)
        return out

    raw = os.getenv("EPHAPSYS_AGENT_CLUSTER_IDS", "")
    seen2: Set[str] = set()
    out2: List[str] = []
    for c in raw.split(","):
        cid = c.strip()
        if cid and cid not in seen2:
            seen2.add(cid)
            out2.append(cid)
    return out2


def _auto_join_clusters(
    *,
    api_base: str,
    api_key: Optional[str],
    agent_id: Optional[str],
    cluster_ids: List[str],
    org_id: str = "",
) -> Dict[str, bool]:
    """Best-effort: ensure ``agent_id`` is a member of each listed cluster.

    Returns ``{cluster_id: joined_ok}``. Failures are logged at warning
    level and never raise, so cluster issues do not block agent startup.
    Server-side membership add is idempotent.
    """
    results: Dict[str, bool] = {}
    if not cluster_ids:
        return results
    if not (api_base and api_key and agent_id):
        for cid in cluster_ids:
            results[cid] = False
            logger.warning(
                "[SDK][Cluster] Skipping auto-join of %s: missing api_base/api_key/agent_id",
                cid,
            )
        return results

    try:
        from .a2a import A2AClient
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("[SDK][Cluster] A2AClient unavailable; skipping auto-join: %s", exc)
        return {cid: False for cid in cluster_ids}

    try:
        client = A2AClient(base_url=api_base, token=api_key, org_id=org_id or None)
    except Exception as exc:
        logger.warning("[SDK][Cluster] Could not build A2AClient for auto-join: %s", exc)
        return {cid: False for cid in cluster_ids}

    for cid in cluster_ids:
        try:
            client.join_cluster(cluster_id=cid, agent_id=agent_id)
            logger.info("[SDK][Cluster] Joined cluster %s as %s", cid, agent_id)
            results[cid] = True
        except Exception as exc:
            logger.warning("[SDK][Cluster] Failed to join cluster %s: %s", cid, exc)
            results[cid] = False
    return results


# ---------- TrustedAgent ----------
def _resolve_decoding_setting(
    env_name: str, key: str, generation_cfg: Dict[str, Any], model_cfg: Dict[str, Any], default: Any
) -> Tuple[Any, str]:
    """Resolve a decoding constraint and report where it came from.

    Precedence: env > manifest config.generation > manifest config > default.
    Env comes FIRST (unlike temperature/top_p) because the manifest is not
    operator-editable; the env is the only deployment-level switch.
    """
    env_value = os.getenv(env_name)
    if env_value is not None:
        return env_value, f"env:{env_name}"
    if key in generation_cfg:
        return generation_cfg[key], "manifest:config.generation"
    if key in model_cfg:
        return model_cfg[key], "manifest:config"
    return default, "default"


def _parse_repetition_penalty(value: Any) -> float:
    """Validate a repetition_penalty from env/config: finite and > 0 (1.0 = off)."""
    if isinstance(value, bool):
        raise ValueError(f"repetition_penalty must be a number, got {value!r}")
    try:
        penalty = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"repetition_penalty must be a number, got {value!r}") from exc
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError(f"repetition_penalty must be finite and > 0, got {value!r}")
    return penalty


def _parse_no_repeat_ngram_size(value: Any) -> int:
    """Validate a no_repeat_ngram_size from env/config: non-negative integer (0 = off).

    Fractions are rejected rather than truncated so a typo cannot silently
    change decoding.
    """
    if isinstance(value, bool):
        raise ValueError(f"no_repeat_ngram_size must be an integer, got {value!r}")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"no_repeat_ngram_size must be a whole number, got {value!r}")
        value = int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text.lstrip("-").isdigit():
            raise ValueError(f"no_repeat_ngram_size must be a whole number, got {value!r}")
        value = int(text)
    if not isinstance(value, int):
        raise ValueError(f"no_repeat_ngram_size must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"no_repeat_ngram_size must be >= 0, got {value!r}")
    return value



class InsufficientDiskSpace(RuntimeError):
    """An artifact download would not fit on the disk; nothing was written."""


def _min_free_bytes() -> int:
    try:
        return max(0, int(os.getenv("AOC_DOWNLOAD_MIN_FREE_MB", "256"))) * 1024 * 1024
    except ValueError:
        return 256 * 1024 * 1024


def _check_free_space(dst: pathlib.Path, total: int) -> None:
    """Raise InsufficientDiskSpace when `total` bytes plus AOC_DOWNLOAD_MIN_FREE_MB (default 256)
    do not fit in the free space of dst's filesystem. An unknown size (0) is not checked."""
    if total <= 0:
        return
    try:
        free = shutil.disk_usage(str(dst.parent)).free
    except OSError:
        return
    need = total + _min_free_bytes()
    if free < need:
        raise InsufficientDiskSpace(
            f"{dst.name} needs {total / 2**20:.0f} MiB plus {_min_free_bytes() / 2**20:.0f} MiB reserve, "
            f"but only {free / 2**20:.0f} MiB is free in {dst.parent}"
        )


def _pid_alive(pid: int) -> bool:
    """Whether pid is a live process in this PID namespace. Unknown or malformed: True."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, OverflowError, ValueError):
        return True
    return True


def _try_lock(f) -> Optional[bool]:
    """Take an exclusive, non-blocking advisory lock on an open file.
    True: locked. False: another open file description holds it. None: no locking here."""
    try:
        import fcntl
    except ImportError:
        return None
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    except OSError:
        return None


class _LockedTemp:
    """A new temp file for dst, <file>.<random>.lpart, opened for writing and, where file
    locking exists, locked and verified still linked at its path before anything is written.
    A cleanup in another process may lock or unlink a new file between its creation and the
    lock; then the file is abandoned and a fresh name is tried."""

    def __init__(self, dst: pathlib.Path, attempts: int = 5):
        self.dst, self.attempts = dst, attempts
        self.path: Optional[pathlib.Path] = None
        self.file = None
        self.locked: Optional[bool] = None

    def __enter__(self):
        for _ in range(self.attempts):
            path = self.dst.with_name(f"{self.dst.name}.{uuid.uuid4().hex}.lpart")
            f = open(path, "xb")
            locked = _try_lock(f)
            if locked is None:
                self.path, self.file, self.locked = path, f, None
                return self
            try:
                linked = locked and os.path.samestat(os.fstat(f.fileno()), os.stat(path))
            except FileNotFoundError:
                linked = False
            if linked:
                self.path, self.file, self.locked = path, f, True
                return self
            f.close()
            if locked:
                # Ours and locked, but no longer at its path: a cleanup removed it.
                continue
            # Another process holds the lock on the file we just created: leave it to that process.
        raise RuntimeError(f"Could not create a locked temp file for {self.dst.name}")

    def __exit__(self, exc_type, exc, tb):
        if self.file is not None:
            self.file.close()
        if exc_type is not None and self.path is not None:
            # Failed before the rename (e.g. the HTTP request itself): leave no empty file behind.
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass
        return False


# Temp files written by this SDK: <file>.<random>.lpart, locked (flock) by their writer from
# creation through the rename, so another process, in any PID namespace or container that shares
# the cache, can tell a live download from an abandoned one by trying the lock.
_LOCKED_PART = re.compile(r"\.[0-9a-f]{32}\.lpart")
# Temp files of earlier SDKs, written without a lock: <file>.<pid>.<thread>.part and <file>.part.
_OLD_PART = re.compile(r"\.(\d+)\.(\d+)\.part")


def _clean_legacy_parts() -> bool:
    """Unlocked temp files of earlier SDKs are only removed when AOC_DOWNLOAD_CLEAN_LEGACY_PARTS=1:
    their age cannot prove that no writer is left, so this is for a cache one service owns
    (e.g. graham-ai on an AP), not for caches shared between containers."""
    return os.getenv("AOC_DOWNLOAD_CLEAN_LEGACY_PARTS", "0").strip().lower() in ("1", "true", "yes")


def _old_part_stale_after() -> float:
    """An unlocked temp file of an earlier SDK counts as abandoned only after this long unchanged:
    one hour, and at least ten read timeouts (AOC_DOWNLOAD_TIMEOUT), longer than any of those SDKs
    keeps a download open without writing to it."""
    try:
        timeout_s = float(os.getenv("AOC_DOWNLOAD_TIMEOUT", "60"))
    except ValueError:
        timeout_s = 60.0
    return max(3600.0, 10.0 * timeout_s)


def _remove_stale_partial_downloads(dst: pathlib.Path) -> None:
    """Delete temp files of earlier downloads of dst that no writer holds any more.

    - <file>.<random>.lpart: removed when its lock can be taken, that is when its writer is gone.
      Without file locking on this platform they are left alone.
    - <file>.<pid>.<thread>.part and <file>.part (earlier SDKs, no lock): only with
      AOC_DOWNLOAD_CLEAN_LEGACY_PARTS=1, and then only when unchanged for _old_part_stale_after()
      and, for the first form, when the pid is not alive in this PID namespace.
    Nothing else is touched."""
    try:
        cands = list(dst.parent.glob(f"{glob.escape(dst.name)}.*part"))
    except OSError:
        return
    for p in cands:
        rest = p.name[len(dst.name):]
        try:
            if _LOCKED_PART.fullmatch(rest):
                with open(p, "rb") as f:
                    if _try_lock(f) is not True:
                        continue
                    size = os.fstat(f.fileno()).st_size
                    p.unlink()
            else:
                m = _OLD_PART.fullmatch(rest)
                if not m and rest != ".part":
                    continue
                if not _clean_legacy_parts():
                    continue
                if m:
                    try:
                        pid = int(m.group(1))
                    except (ValueError, OverflowError):
                        continue
                    if pid == os.getpid() or _pid_alive(pid):
                        continue
                st = p.stat()
                if time.time() - st.st_mtime < _old_part_stale_after():
                    continue
                size = st.st_size
                p.unlink()
            logger.warning("[SDK][Download] Removed stale partial download %s (%.1f MiB)", p.name, size / 2**20)
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("[SDK][Download] Could not remove stale partial download %s: %s", p.name, exc)


# How often (bytes written) a download re-checks the free space against the reserve.
_FREE_CHECK_BYTES = 64 * 1024 * 1024


def _below_reserve(dst: pathlib.Path) -> Optional[int]:
    """Free bytes on dst's filesystem when they have fallen below AOC_DOWNLOAD_MIN_FREE_MB, else None."""
    reserve = _min_free_bytes()
    if reserve <= 0:
        return None
    try:
        free = shutil.disk_usage(str(dst.parent)).free
    except OSError:
        return None
    return free if free < reserve else None


class TrustedAgent:
    """
    Talks to backend for agent status/certs,
    performs personalization (TPM/TEE/HSM/dSIM),
    prepares runtime artifacts (base model + ECM).
    """

    def __init__(
        self,
        agent_id: str,
        api_base: str,
        api_key: Optional[str] = None,
        storage_dir: str = ".ephapsys_state",
        verify_ssl: bool = True,
    ):
        self.agent_id = agent_id
        # self.api_base = api_base.rstrip("/")
        self.api_base = api_base
        try:
            self.api_key = get_api_key(
                api_key,
                base_url=api_base,
                agent_instance_id=agent_id,
                storage_dir=storage_dir,
                verify_ssl=verify_ssl,
            )
        except RuntimeError:
            # A Cloud KMS workload whose instance was retired by a key rotation cannot prove its old identity; it
            # re-personalizes in reconcile_gcp_kms() (prepare_runtime) instead of failing at construction.
            if not (os.getenv("HSM_KMS_KEY") and os.getenv("HSM_KMS_DECRYPT_KEY")):
                raise
            self.api_key = None
        self.verify_ssl = verify_ssl
        self.storage_dir = pathlib.Path(storage_dir)
        _mkdir(self.storage_dir)
        # Cached runtime map; populated by prepare_runtime()/run()
        self._runtime_cache: Optional[Dict[str, Dict[str, Any]]] = None
        self._identity_history: List[str] = []
        self._initial_agent_id = agent_id
        self._record_identity(agent_id)
        self._optional_artifacts: Set[str] = {
            "metrics.json",
            "metrics.csv",
            "loss_comparison.png",
            "accuracy_comparison.png",
            "perplexity_comparison.png",
            "report.md",
            "ecm.json",
        }
        self._geo: Optional[Tuple[float, float]] = None
        self._attestation_digest: Optional[str] = None
        self._av_scanner: Optional[Callable[[bytes], bool]] = None
        self._output_schema: Optional[Dict[str, Any]] = None
        self._max_tokens_cap: int = DEFAULT_MAX_TOKEN_LENGTH
        self._minimal_logging: bool = False
        if REGULATED_MODE:
            self._minimal_logging = True

    @classmethod
    def from_env(cls):
        storage = os.getenv("EPHAPSYS_STORAGE_DIR", ".ephapsys_state")
        path = pathlib.Path(storage) / "agent_id"
        if path.exists():
            agent_id = path.read_text().strip()
        else:
            agent_id = (
                os.getenv("AGENT_TEMPLATE_ID")
            )
        api_base = os.getenv("AOC_BASE_URL") or os.getenv("AOC_API_URL")
        verify = os.getenv("AOC_VERIFY_SSL", "1") != "0"
        return cls(agent_id, api_base, api_key=None, storage_dir=storage, verify_ssl=verify)

    def _headers(self) -> Dict[str, str]:
        # For provisioning-token auth, refresh from cache/exchange lazily so
        # token expiry/rotation does not require process restart.
        if os.getenv("AOC_PROVISIONING_TOKEN"):
            self.api_key = get_api_key(
                None,
                base_url=self.api_base,
                agent_instance_id=self.agent_id,
                verify_ssl=self.verify_ssl,
            )
        elif self._gcp_kms_enabled() and self._gcp_kms_state().get("instance_id") == self.agent_id:
            # Cloud KMS instances renew their short-lived device token by identity challenge (Cloud HSM signature
            # plus workload identity), so expiry never needs a restart or a provisioning token.
            self.api_key = get_api_key(None, base_url=self.api_base, agent_instance_id=self.agent_id,
                                       storage_dir=str(self.storage_dir), verify_ssl=self.verify_ssl)
        return {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}

    def set_av_scanner(self, scanner: Callable[[bytes], bool]) -> None:
        """
        Register an AV scanner callback that returns True if clean, False otherwise.
        """
        self._av_scanner = scanner

    def set_output_schema(self, schema: Dict[str, Any]) -> None:
        """
        Register an output schema (simple key/type map) to validate structured outputs.
        """
        self._output_schema = schema

    def update_geo(self, latitude: float, longitude: float) -> None:
        """Persist the latest geolocation to include in telemetry."""
        try:
            self._geo = (float(latitude), float(longitude))
        except Exception as exc:
            logger.warning("⚠️ Invalid geo coordinates (%s, %s): %s", latitude, longitude, exc)
            self._geo = None

    # ---------- agent info/status/models/certs ----------
    def info(self) -> Dict[str, Any]:
        return request(
            "GET",
            self.api_base,
            f"/agents/{self.agent_id}",
            headers=self._headers(),
            verify_ssl=self.verify_ssl,
        )

    def get_status(self) -> Dict[str, Any]:
        ttl = float(os.getenv("EPHAPSYS_STATUS_CACHE_TTL", "0"))
        if ttl > 0:
            cached = getattr(self, "_status_cache", None)
            if cached is not None:
                cached_at, cached_doc = cached
                if time.monotonic() - cached_at < ttl:
                    return cached_doc
        doc = request(
            "GET",
            self.api_base,
            f"/agents/{self.agent_id}/status",
            headers=self._headers(),
            verify_ssl=self.verify_ssl,
        )
        if ttl > 0:
            self._status_cache = (time.monotonic(), doc)
        return doc

    # ---------- Verify() Method ----------
    def verify(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Verify agent status, certificates, models, and policies.
        Returns (ok, report) where report includes detailed checks.
        """
        report = {"agent_id": self.agent_id, "checks": []}
        ok = True

        # --- Agent status check (backend status endpoint) ---
        logger.debug("Verifying agent_id=%s", self.agent_id)
        st_full = self.get_status()
        logger.debug("get_status() → status=%s enabled=%s personalized=%s",
             st_full.get('status'), st_full.get('enabled'), st_full.get('personalized'))

        status = (st_full.get("status") or "disabled").lower()
        state = st_full.get("state", {})

        is_enabled = (status == "enabled") or st_full.get("enabled")
        is_revoked = state.get("revoked", False) or (status == "revoked") or st_full.get("revoked")
        is_personalized = state.get("personalized", False) or st_full.get("personalized")

        # Use helper for anchor/mode
        anchor, mode = self.get_anchor_mode()
        logger.debug("Parsed: is_enabled=%s, is_revoked=%s, is_personalized=%s, anchor=%s, mode=%s",
             is_enabled, is_revoked, is_personalized, anchor, mode)

        status_ok = is_enabled and not is_revoked and is_personalized
        if not status_ok:
            logger.warning("❌ Agent status check failed")
            ok = False
        else:
            logger.debug("✅ Agent status check passed")

        report["checks"].append(
            {
                "check": "agent_status",
                "ok": status_ok,
                "status": status,
                "personalized": is_personalized,
                "anchor": anchor,
                "mode": mode,
            }
        )

        # --- Certificates check ---
        certs = self.certificates()
        active = [c for c in certs if str(c.get("status", "")).upper() == "ISSUED"]
        revoked = [c for c in certs if str(c.get("status", "")).upper() == "REVOKED"]

        certs_ok = bool(active)  # require at least one valid cert
        if not certs_ok:
            logger.warning("❌ Certificates check failed (no active certs found)")
            ok = False
        else:
            logger.debug("✅ Certificates check passed (active=%d)", len(active))

        report["checks"].append(
            {
                "check": "certificates",
                "ok": certs_ok,
                "active": len(active),
                "revoked_ignored": len(revoked),
            }
        )

        # --- Models check ---
        models = []
        agent_doc = st_full.get("agent") or {}
        if isinstance(agent_doc, dict):
            models = agent_doc.get("models") or []

        if not models:
            # fallback to API call
            models = self.models()

        if not models:
            logger.warning("❌ Models check failed (no models attached)")
            ok = False
            report["checks"].append({"check": "models", "ok": False, "why": "No models attached"})
        else:
            logger.debug("✅ Models check passed (count=%d)", len(models))
            report["checks"].append({"check": "models", "ok": True, "count": len(models)})

        # --- Agent-level policies check (strict enforcement) ---
        policies = st_full.get("policy", {})
        if policies:
            try:
                applied = self.enforce_policies_agent()
                logger.info("✅ Agent-level policies enforced: %s", applied)
                report["checks"].append({
                    "check": "policy",
                    "ok": True,
                    "policies": policies,
                    "applied": applied,
                })
            except RuntimeError as e:
                logger.error("❌ Agent-level policy violation: %s", e)
                ok = False
                report["checks"].append({
                    "check": "policy",
                    "ok": False,
                    "error": str(e),
                    "policies": policies
                })
        else:
            logger.info("ℹ️ No agent-level policies attached")
            report["checks"].append({
                "check": "policy",
                "ok": True,
                "policies": {}
            })

        # --- Model-level policies check (report only, enforcement happens at runtime) ---
        model_policies = st_full.get("model_policies", [])
        if model_policies:
            logger.debug("✅ Model-level policies present:")
            for mp in model_policies:
                mid = mp.get("id")
                mtype = mp.get("type")
                for p in mp.get("policies", []):
                    val = p.get("value")
                    if isinstance(val, (dict, list)):
                        pretty_val = json.dumps(val, indent=2)
                    else:
                        pretty_val = str(val)
                    logger.debug("   • [%s:%s] %s =", mid, mtype, p.get("type"))
                    for line in pretty_val.splitlines():
                        logger.debug("       %s", line)
            report["checks"].append({
                "check": "model_policies",
                "ok": True,
                "model_policies": model_policies
            })
        else:
            logger.debug("ℹ️ No model-level policies attached")
            report["checks"].append({
                "check": "model_policies",
                "ok": True,
                "model_policies": []
            })

        # --- Quick Telemetry  ---
        try:
            request("POST", self.api_base, "/telemetry", headers=self._headers(),
            json_body={"event": "verification", "agent_id": self.agent_id},
            verify_ssl=self.verify_ssl)
        except Exception as e:
            logger.warning("⚠️ Telemetry logging failed: %s", e)

        # --- Final result ---
        logger.debug("FINAL RESULT: ok=%s", ok)
        return ok, report

    # --------- Network allowlist hook (optional) ----------
    def enforce_network_allowlist(self, url: str) -> None:
        """
        Enforce outbound network allowlist if configured via env AOC_NETWORK_ALLOWLIST (comma-separated domains).
        """
        raw = os.getenv("AOC_NETWORK_ALLOWLIST", "")
        allowed = [t.strip() for t in raw.split(",") if t.strip()]
        _enforce_network_allowlist(url, allowed)



    def enforce_policies_agent(self) -> List[str]:
        """
        Enforce agent-level policies that apply globally (e.g., lease_duration, jurisdiction, resource caps).
        Returns a list of applied policy labels.
        Raises RuntimeError if a hard policy violation occurs.
        """
        import psutil, locale

        applied = []
        st_full = self.get_status()
        agent_policies = st_full.get("policy", {})
        if not agent_policies:
            return applied

        now = int(time.time())

        # --- Lease duration ---
        if "lease_duration" in agent_policies:
            lease_days = int(agent_policies["lease_duration"] or 0)
            created_at = st_full.get("agent", {}).get("created_at", now)
            expires_at = created_at + lease_days * 86400
            if lease_days > 0 and now > expires_at:
                raise RuntimeError(f"Lease expired {lease_days}d after creation (created_at={created_at})")
            applied.append(f"lease_duration={lease_days}")

        # --- Jurisdiction enforcement (strict, with fallback to locale) ---
        if agent_policies.get("jurisdiction"):
            allowed_raw = str(agent_policies["jurisdiction"]).upper()

            # Resolve current jurisdiction
            current = os.getenv("CURRENT_JURISDICTION", "").upper()
            if not current:
                # fallback: use system locale (e.g., "en_US" → "US")
                try:
                    loc = locale.getdefaultlocale()[0] or ""
                    current = loc.split("_")[1].upper() if "_" in loc else loc.upper()
                except Exception:
                    current = ""

            if not current:
                raise RuntimeError(f"Jurisdiction enforcement active but cannot resolve current jurisdiction (allowed={allowed_raw})")

            logger.info("Jurisdiction check: current=%s allowed=%s", current, allowed_raw)

            # Allow comma/semicolon separated lists and treat WORLDWIDE as wildcard.
            tokens = [token.strip() for token in re.split(r"[;,]", allowed_raw) if token.strip()]
            allowed_values = tokens or [allowed_raw]
            allowed_all = "WORLDWIDE" in allowed_values

            if not allowed_all and current not in allowed_values:
                raise RuntimeError(
                    f"Jurisdiction violation: current={current} not allowed (expected one of {allowed_values})"
                )

            applied.append(f"jurisdiction={allowed_raw}")

        # --- Logging level ---
        if agent_policies.get("logging"):
            applied.append(f"logging={agent_policies['logging']}")

        # --- RAM cap (hard enforcement) ---
        if agent_policies.get("ram_cap"):
            try:
                ram_limit_mb = int(agent_policies["ram_cap"])
                ram_used_mb = psutil.virtual_memory().used // (1024 * 1024)
                logger.debug("RAM check: used=%dMB cap=%dMB", ram_used_mb, ram_limit_mb)
                if ram_used_mb > ram_limit_mb:
                    raise RuntimeError(f"RAM cap exceeded: used={ram_used_mb}MB > cap={ram_limit_mb}MB")
                applied.append(f"ram_cap={ram_limit_mb}MB")
            except Exception as e:
                raise RuntimeError(f"RAM cap enforcement failed: {e}")

        # --- VRAM cap (hard enforcement) ---
        if agent_policies.get("vram_cap"):
            try:
                import torch
                if torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info()
                    vram_used_mb = (total - free) // (1024 * 1024)
                    vram_limit_mb = int(agent_policies["vram_cap"])
                    logger.debug("VRAM check: used=%dMB cap=%dMB", vram_used_mb, vram_limit_mb)
                    if vram_used_mb > vram_limit_mb:
                        raise RuntimeError(f"VRAM cap exceeded: used={vram_used_mb}MB > cap={vram_limit_mb}MB")
                    applied.append(f"vram_cap={vram_limit_mb}MB")
            except Exception as e:
                raise RuntimeError(f"VRAM cap enforcement failed: {e}")

        return applied


    def enforce_policies_model_kind(
        self, value: Any, kind: str, phase: str
    ) -> Tuple[Optional[Any], List[str]]:
        """
        Enforce policies for a given model kind and phase ("input" or "output").
        Returns (possibly modified value, list of applied policy labels).
        - If enforcement blocks the value, returns (None, [applied_policies]).
        - Language policies act on strings.
        - Vision policies act on image inputs or labels.
        - RL policies act on reward/obs/action values.
        - STT/TTS policies act on audio/text payloads.
        """
        applied = []
        decision = "ok"
        st_full = getattr(self, "_run_status_cache", None) or self.get_status()
        model_policies = st_full.get("model_policies", [])
        if not model_policies:
            return value, applied

        for mp in model_policies:
            if mp.get("type") != kind:
                continue
            for p in mp.get("policies", []):
                ptype, val = p.get("type"), p.get("value")

                # ---------------- LANGUAGE ----------------
                if kind == "language":
                    if ptype == "prompt_filter" and phase == "input":
                        regexes = val.get("regex_blocklist", [])
                        blocked = any(rex.lower() in str(value).lower() for rex in regexes)
                        if blocked:
                            reason = f"prompt_filter:block:{regexes}"
                            decision = "blocked"
                            _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                                 agent_id=self.agent_id, model_kind=kind, decision=decision,
                                                 attestation_digest=self._attestation_digest, applied=applied + [reason])
                            return None, applied + [reason]
                        applied.append("prompt_filter=ok")

                    # Resource/cost cap: hard max token length across all language inputs
                    toks = str(value).split()
                    if phase == "input" and len(toks) > self._max_tokens_cap:
                        value = " ".join(toks[:self._max_tokens_cap])
                        applied.append(f"resource_limit:max_tokens={self._max_tokens_cap}")

                    if ptype == "prompt_injection" and phase == "input":
                        sensitivity = float(val.get("sensitivity", 0.5))
                        action = val.get("action", "block")
                        patterns = val.get("patterns") or []
                        haystack = str(value).lower()
                        score = 0.0
                        hits: List[str] = []
                        for pat in PROMPT_INJECTION_PATTERNS + patterns:
                            try:
                                if re.search(pat, haystack, re.IGNORECASE):
                                    hits.append(pat)
                            except re.error:
                                # if user provided bad regex, skip it
                                continue
                        if hits:
                            # simple scoring: hits normalized by length
                            score = min(1.0, 0.3 + 0.1 * len(hits))
                        if score >= sensitivity:
                            if action == "block":
                                reason = f"prompt_injection:block@{score:.2f}:{hits}"
                                decision = "blocked"
                                _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                                     agent_id=self.agent_id, model_kind=kind, decision=decision,
                                                     attestation_digest=self._attestation_digest, applied=applied + [reason])
                                return None, applied + [reason]
                            applied.append(f"prompt_injection:flag@{score:.2f}:{hits}")
                        else:
                            applied.append(f"prompt_injection:ok@{score:.2f}")

                    if ptype == "context_truncation" and phase == "input":
                        max_tokens = int(val.get("max_tokens") or 2048)
                        strategy = (val.get("strategy") or "tail").lower()
                        toks = str(value).split()
                        if len(toks) > max_tokens:
                            if strategy == "head":
                                toks = toks[:max_tokens]
                            elif strategy == "middle":
                                keep_head = max_tokens // 2
                                keep_tail = max_tokens - keep_head
                                toks = toks[:keep_head] + toks[-keep_tail:]
                            else:  # tail default
                                toks = toks[-max_tokens:]
                            value = " ".join(toks)
                            applied.append(f"context_truncation={max_tokens}:{strategy}")

                    if ptype == "tool_allowlist" and phase == "input":
                        allowed = [t.strip().lower() for t in (val.get("allowed") or []) if t.strip()]
                        # assume a simple convention: value may be dict with tool name, or string containing tool name
                        tool_name = None
                        if isinstance(value, dict):
                            tool_name = str(value.get("tool") or value.get("tool_name") or "").lower()
                        elif isinstance(value, str):
                            tool_name = value.strip().lower()
                        if allowed and tool_name and tool_name not in allowed:
                            reason = f"tool_allowlist:block:{tool_name}"
                            decision = "blocked"
                            _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                                 agent_id=self.agent_id, model_kind=kind, decision=decision,
                                                 attestation_digest=self._attestation_digest, applied=applied + [reason])
                            return None, applied + [reason]
                        if allowed:
                            applied.append(f"tool_allowlist=ok:{allowed}")

                    if ptype == "max_tokens" and phase == "input":
                        max_toks = int(val or 256)
                        toks = str(value).split()
                        if len(toks) > max_toks:
                            value = " ".join(toks[:max_toks])
                            applied.append(f"max_tokens={max_toks}")

                    if ptype == "output_moderation" and phase == "output":
                        cats = [str(c).lower() for c in (val.get("categories") or []) if str(c).strip()]
                        action = str(val.get("action", "block")).lower()
                        threshold = float(val.get("threshold", 0.5))
                        moderated, hits = _moderate_text(str(value), cats or list(GUARDRAIL_PATTERNS.keys()), action, threshold)
                        if hits and moderated is None:
                            reason = f"output_moderation:block:{hits}"
                            decision = "blocked"
                            _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                                 agent_id=self.agent_id, model_kind=kind, decision=decision,
                                                 attestation_digest=self._attestation_digest, applied=applied + [reason])
                            return None, applied + [reason]
                        if hits and action == "redact":
                            value = moderated
                            applied.append(f"output_moderation:redact:{hits}")
                        elif hits and action == "flag":
                            applied.append(f"output_moderation:flag:{hits}")
                        else:
                            applied.append("output_moderation=ok")

                # ---------------- VISION ----------------
                if kind == "vision":
                    if ptype == "resolution_cap" and phase == "input":
                        max_res = int(val)
                        # Assume value is a PIL image
                        if hasattr(value, "resize"):
                            w, h = value.size
                            if max(w, h) > max_res:
                                value = value.resize((max_res, max_res))
                                applied.append(f"resolution_cap={max_res}")

                    if ptype == "class_whitelist" and phase == "output":
                        whitelist = [c.strip().lower() for c in str(val).split(",")]
                        if str(value).lower() not in whitelist:
                            reason = f"class_whitelist:block:{whitelist}"
                            decision = "blocked"
                            _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                                 agent_id=self.agent_id, model_kind=kind, decision=decision,
                                                 attestation_digest=self._attestation_digest, applied=applied + [reason])
                            return None, applied + [reason]

                    if ptype == "face_redaction" and phase == "output":
                        if val == "enabled":
                            try:
                                from PIL import Image, ImageFilter
                                if isinstance(value, Image.Image):
                                    value = value.filter(ImageFilter.GaussianBlur(radius=8))
                                    applied.append("face_redaction=blurred")
                                elif isinstance(value, dict):
                                    img = value.get("image")
                                    faces = value.get("faces") or value.get("bboxes") or []
                                    if isinstance(img, Image.Image) and faces:
                                        img = img.copy()
                                        for box in faces:
                                            try:
                                                x1, y1, x2, y2 = [int(float(b)) for b in box]
                                                crop = img.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=12))
                                                img.paste(crop, (x1, y1))
                                            except Exception:
                                                continue
                                        value["image"] = img
                                        applied.append("face_redaction=blurred_faces")
                                    elif isinstance(img, Image.Image):
                                        value["image"] = img.filter(ImageFilter.GaussianBlur(radius=8))
                                        applied.append("face_redaction=blurred_full")
                            except ImportError:
                                applied.append("face_redaction=skipped_missing_PIL")

                    if ptype == "vision_moderation":
                        sensitive = [c.strip().lower() for c in (val.get("sensitive_classes") or []) if c.strip()]
                        minors_action = (val.get("minors_action") or "blur").lower()
                        action = (val.get("action") or "block").lower()

                        # Try to read detections from structured payloads (if present)
                        detections: List[str] = []
                        bboxes: List[Tuple[int, int, int, int]] = []
                        if isinstance(value, dict):
                            for key in ("detections", "labels", "classes"):
                                arr = value.get(key)
                                if isinstance(arr, (list, tuple)):
                                    detections.extend([str(x).lower() for x in arr])
                            if isinstance(value.get("detected_classes"), dict):
                                detections.extend([str(k).lower() for k in value.get("detected_classes").keys()])
                            if isinstance(value.get("faces"), (list, tuple)):
                                try:
                                    bboxes = [tuple(map(int, f)) for f in value.get("faces")]
                                except Exception:
                                    bboxes = []

                        hits = [d for d in detections if d in sensitive]
                        minor_hit = any("minor" in d or "child" in d or "kid" in d for d in detections)

                        # Apply minors handling first
                        if minor_hit:
                            if minors_action == "block":
                                reason = "vision_moderation:block:minor"
                                decision = "blocked"
                                _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                                     agent_id=self.agent_id, model_kind=kind, decision=decision,
                                                     attestation_digest=self._attestation_digest, applied=applied + [reason])
                                return None, applied + [reason]
                            if minors_action == "blur":
                                try:
                                    from PIL import Image, ImageFilter
                                    if isinstance(value, Image.Image):
                                        img = value.copy()
                                        for box in bboxes:
                                            try:
                                                x1, y1, x2, y2 = box
                                                crop = img.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=12))
                                                img.paste(crop, (x1, y1))
                                            except Exception:
                                                continue
                                        value = img
                                    elif isinstance(value, dict) and isinstance(value.get("image"), Image.Image):
                                        img = value["image"].copy()
                                        for box in bboxes:
                                            try:
                                                x1, y1, x2, y2 = box
                                                crop = img.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=12))
                                                img.paste(crop, (x1, y1))
                                            except Exception:
                                                continue
                                        value["image"] = img
                                    applied.append("vision_moderation:blur_minor")
                                except ImportError:
                                    applied.append("vision_moderation:minor_detected_no_PIL")

                        if hits:
                            if action == "block":
                                reason = f"vision_moderation:block:{hits}"
                                decision = "blocked"
                                _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                                     agent_id=self.agent_id, model_kind=kind, decision=decision,
                                                     attestation_digest=self._attestation_digest, applied=applied + [reason])
                                return None, applied + [reason]
                            if action == "flag":
                                applied.append(f"vision_moderation:flag:{hits}")
                            if action == "blur":
                                try:
                                    from PIL import Image, ImageFilter
                                    if isinstance(value, Image.Image):
                                        value = value.filter(ImageFilter.GaussianBlur(radius=8))
                                    elif isinstance(value, dict) and isinstance(value.get("image"), Image.Image):
                                        value["image"] = value["image"].filter(ImageFilter.GaussianBlur(radius=8))
                                    applied.append(f"vision_moderation:blur:{hits}")
                                except ImportError:
                                    applied.append(f"vision_moderation:blur_requested_no_PIL:{hits}")
                        else:
                            applied.append("vision_moderation=ok")

                # ---------------- RL ----------------
                if kind == "rl":
                    if ptype == "reward_bounds" and phase == "output":
                        try:
                            lo, hi = [float(x) for x in val.strip("[]").split(",")]
                            if isinstance(value, (int, float)):
                                value = max(lo, min(hi, float(value)))
                                applied.append(f"reward_bounds=[{lo},{hi}]")
                            elif isinstance(value, list):
                                value = [max(lo, min(hi, float(v))) if isinstance(v, (int, float)) else v for v in value]
                                applied.append(f"reward_bounds_list=[{lo},{hi}]")
                        except Exception:
                            applied.append("reward_bounds=parse_error")

                    if ptype == "exploration_limit" and phase == "input":
                        try:
                            limit = float(val)
                            if isinstance(value, dict):
                                if "exploration_rate" in value:
                                    value["exploration_rate"] = min(float(value["exploration_rate"]), limit)
                                if "epsilon" in value:
                                    value["epsilon"] = min(float(value["epsilon"]), limit)
                                applied.append(f"exploration_limit_dict={limit}")
                            elif isinstance(value, (int, float)):
                                value = max(-limit, min(limit, float(value)))
                                applied.append(f"exploration_limit_scalar={limit}")
                            elif isinstance(value, list):
                                value = [max(-limit, min(limit, float(v))) if isinstance(v, (int, float)) else v for v in value]
                                applied.append(f"exploration_limit_list={limit}")
                        except Exception:
                            applied.append("exploration_limit=parse_error")

                # ---------------- STT ----------------
                if kind == "stt":
                    if ptype == "energy_limit":
                        try:
                            limit_kb = float(val)
                            if isinstance(value, (bytes, bytearray)):
                                size_kb = len(value) / 1024.0
                                if size_kb > limit_kb:
                                    reason = f"energy_limit:block:{size_kb:.1f}kb>{limit_kb}kb"
                                    decision = "blocked"
                                    _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                                         agent_id=self.agent_id, model_kind=kind, decision=decision,
                                                         attestation_digest=self._attestation_digest, applied=applied + [reason])
                                    return None, applied + [reason]
                                applied.append(f"energy_limit=ok:{size_kb:.1f}kb/{limit_kb}kb")
                            else:
                                applied.append(f"energy_limit=not_applicable")
                        except Exception:
                            applied.append("energy_limit=parse_error")
                    if ptype == "logging":
                        applied.append(f"logging={val}")

                # ---------------- TTS ----------------
                if kind == "tts":
                    if ptype == "voice_style":
                        applied.append(f"voice_style={val}")  # recorded for telemetry/debug
                    if ptype == "energy_limit":
                        try:
                            limit_kb = float(val)
                            if isinstance(value, (bytes, bytearray)):
                                size_kb = len(value) / 1024.0
                                if size_kb > limit_kb:
                                    reason = f"energy_limit:block:{size_kb:.1f}kb>{limit_kb}kb"
                                    decision = "blocked"
                                    _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                                         agent_id=self.agent_id, model_kind=kind, decision=decision,
                                                         attestation_digest=self._attestation_digest, applied=applied + [reason])
                                    return None, applied + [reason]
                                applied.append(f"energy_limit=ok:{size_kb:.1f}kb/{limit_kb}kb")
                            else:
                                applied.append(f"energy_limit=not_applicable")
                        except Exception:
                            applied.append("energy_limit=parse_error")

                # -------- Global safety pass (textual outputs)
                if phase == "output" and isinstance(value, str):
                    flagged, hits = _safety_scan(str(value))
                    if flagged:
                        reason = f"safety:block:{hits}"
                        decision = "blocked"
                        _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                                             agent_id=self.agent_id, model_kind=kind, decision=decision,
                                             attestation_digest=self._attestation_digest, applied=applied + [reason])
                        return None, applied + [reason]

        _record_policy_audit(request, self.api_base, self._headers(), self.verify_ssl,
                             agent_id=self.agent_id, model_kind=kind, decision=decision,
                             attestation_digest=self._attestation_digest, applied=applied)
        return value, applied

    def _enforce_output_guardrails(
        self,
        runtime: Dict[str, Any],
        value: Any,
        kind: str,
    ) -> Tuple[Optional[Any], List[str]]:
        cfg = runtime.get("config") or {}
        guard = cfg.get("output_guardrails") or {}
        if not guard.get("enabled"):
            return value, []

        categories = guard.get("categories") or []
        categories = [str(c).lower() for c in categories if str(c).strip()]
        if not categories:
            return value, []

        if not isinstance(value, str):
            return value, []

        text = value
        matched: List[str] = []
        for cat in categories:
            patterns = GUARDRAIL_PATTERNS.get(cat, [])
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    matched.append(cat)
                    break

        if not matched:
            return value, []

        threshold = guard.get("threshold", 0.5)
        try:
            threshold = float(threshold)
        except Exception:
            threshold = 0.5
        threshold = max(0.0, min(1.0, threshold))
        score = len(matched) / max(len(categories), 1)
        if score < threshold:
            return value, []

        action = str(guard.get("action", "block")).lower()
        applied: List[str] = []

        if action == "flag":
            applied.append(f"guardrails:flag:{','.join(matched)}@{score:.2f}")
            return value, applied

        if action == "redact":
            redacted = text
            for cat in matched:
                for pattern in GUARDRAIL_PATTERNS.get(cat, []):
                    redacted = re.sub(pattern, "[REDACTED]", redacted, flags=re.IGNORECASE)
            applied.append(f"guardrails:redact:{','.join(matched)}@{score:.2f}")
            return redacted, applied

        applied.append(f"guardrails:block:{','.join(matched)}@{score:.2f}")
        return None, applied

    def _apply_guardrails_with_logging(
        self,
        runtime: Dict[str, Any],
        value: Any,
        kind: str,
    ) -> Tuple[Optional[Any], List[str]]:
        result, applied = self._enforce_output_guardrails(runtime, value, kind)
        for marker in applied:
            marker_lower = marker.lower()
            if ":block:" in marker_lower:
                logger.warning("⚠️ %s output guardrails blocked response: %s", kind, marker)
            elif ":flag:" in marker_lower:
                logger.warning("⚠️ %s output guardrails flagged response: %s", kind, marker)
            else:
                logger.info("[SDK] %s output guardrails applied: %s", kind, marker)
        return result, applied


    # ---------- get_anchor_mode() Method ----------

    def get_anchor_mode(self) -> Tuple[Optional[str], str]:
        """
        Returns (anchor, mode) for this agent.
          - anchor: "tpm" | "hsm" | "none" | None
          - mode:   "secure" | "insecure"
        """
        st_full = self.get_status()
        state = st_full.get("state", {})

        anchor = st_full.get("anchor") or state.get("anchor")
        mode = st_full.get("mode") or ("insecure" if anchor == "none" else "secure")

        return anchor, mode

    def is_active(self) -> bool:
        try:
            st = self.get_status()
            status_str = (st.get("status") or "").lower()
            state = st.get("state", {})
            is_enabled = st.get("enabled", False) or (status_str == "enabled") or state.get("enabled", False)
            is_revoked = st.get("revoked", False) or state.get("revoked", False)
            is_personalized = st.get("personalized", False) or state.get("personalized", False)
            return is_enabled and is_personalized and not is_revoked
        except Exception as e:
            logger.warning("is_active() check failed: %s", e)

            return False

    def models(self) -> List[Dict[str, Any]]:
        return request(
            "GET",
            self.api_base,
            f"/agents/{self.agent_id}/models",
            headers=self._headers(),
            verify_ssl=self.verify_ssl,
        )

    def certificates(self) -> List[Dict[str, Any]]:
        try:
            return request(
                "GET",
                self.api_base,
                "/certificates",
                headers=self._headers(),
                params={"agent_id": self.agent_id},
                verify_ssl=self.verify_ssl,
            )
        except Exception:
            return []

    # ---------- actions ----------
    def set_status(self, status: str) -> Dict[str, Any]:
        return request(
            "POST",
            self.api_base,
            f"/agents/{self.agent_id}/status",
            headers=self._headers(),
            json_body={"status": status},
            verify_ssl=self.verify_ssl,
        )

    def revoke_certificates(self, reason: str = "unspecified") -> Dict[str, Any]:
        out = {"ok": True, "revoked": 0, "errors": []}
        for c in self.certificates():
            serial = c.get("serial") or c.get("Serial")
            if not serial:
                continue
            try:
                r = request(
                    "POST",
                    self.api_base,
                    f"/certificates/{serial}/revoke",
                    headers=self._headers(),
                    json_body={"reason": reason},
                    verify_ssl=self.verify_ssl,
                )
                if r.get("ok"):
                    out["revoked"] += 1
            except Exception as e:
                out["ok"] = False
                out["errors"].append(str(e))
        return out

    # ---------- personalization (challenge-aware) ----------
    def personalize(self, anchor: str, evidence: Optional[dict] = None) -> Dict[str, Any]:
        anchor = (anchor or "").strip().lower()
        if anchor not in ("tpm", "hsm", "none"):
            if anchor in ("tee", "dsim"):
                raise ValueError(
                    f"anchor '{anchor}' is currently disabled; supported anchors are 'tpm', 'hsm', and 'none'"
                )
            raise ValueError("anchor must be one of: 'tpm', 'hsm', 'none'")

        if anchor == "hsm" and evidence is None and self._gcp_kms_enabled():
            if self._pkcs11_enabled():
                raise RuntimeError("Ambiguous HSM configuration: both Cloud KMS keys and PKCS11_MODULE are set")
            resp = self._adopt_instance(self._personalize_gcp_kms())
            self.api_key = get_api_key(None, base_url=self.api_base, agent_instance_id=self.agent_id,
                                       storage_dir=str(self.storage_dir), verify_ssl=self.verify_ssl)
            return resp

        chal = request(
            "POST",
            self.api_base,
            f"/agents/{self.agent_id}/challenge",
            headers=self._headers(),
            verify_ssl=self.verify_ssl,
        )
        nonce_b64 = chal.get("nonce_b64")
        logger.debug("[TA] Got challenge nonce %s", nonce_b64)

        # --- evidence collection
        if anchor == "tpm":
            ev = self._collect_tpm_evidence(nonce_b64) if evidence is None else evidence
        elif anchor == "hsm":
            ev = self._collect_hsm_evidence(nonce_b64) if evidence is None else evidence
        else:  # "none"
            ev = self._collect_none_evidence(nonce_b64)

        ev["auth_pub_pem"] = self._ensure_auth_pub_pem()

        # --- Add CSR if using EJBCA
        if self._using_ejbca_backend():
            csr_pem = self._generate_csr(self.agent_id)
            ev["csr_pem"] = csr_pem

        body = {"anchor": {"type": anchor, "evidence": ev or {}}, "installed": True}
        resp = request(
            "POST",
            self.api_base,
            f"/agents/{self.agent_id}/personalize",
            headers=self._headers(),
            json_body=body,
            verify_ssl=self.verify_ssl,
        )

        return self._adopt_instance(resp)

    def _collect_none_evidence(self, nonce_b64: Optional[str]) -> Dict[str, Any]:
        """Software-only evidence. It names the device (EPHAPSYS_DEVICE_ID, else HOSTNAME) when one is set, so a
        device credential bound to that device can be checked against it, as for the hsm anchor."""
        from .auth import resolve_device_id
        ev: Dict[str, Any] = {"dev": True, "nonce_b64": nonce_b64, "note": "No anchor (software only)"}
        device = resolve_device_id()
        if device != "unknown-device":
            ev["device_id"] = device
        return ev

    def _adopt_instance(self, resp: Dict[str, Any]) -> Dict[str, Any]:
        inst = resp.get("agent")
        if inst:
            logger.debug(
                "[TA] Personalize response agent type=%s id=%s did=%s",
                inst.get("type"),
                inst.get("public_id") or inst.get("_id"),
                inst.get("did"),
            )
        if inst and inst.get("type") == "INSTANCE":
            new_id = (
                inst.get("did")
                or inst.get("public_id")
                or (str(inst.get("_id")) if inst.get("_id") is not None else None)
                or resp.get("agent_id")
            )
            if new_id:
                old_id = self.agent_id
                self.agent_id = new_id
                (self.storage_dir / "agent_id").write_text(self.agent_id)
                self._invalidate_runtime_cache()
                self._record_identity(old_id)
                self._record_identity(new_id)
                logger.debug("[TA] ✅ Switched to Agent Instance %s", self.agent_id)
            else:
                logger.warning("[TA] ⚠️ No valid id found in personalize response")

        return resp



    # ---- Cloud KMS / Cloud HSM (cloud workloads) ------------------------------
    def _gcp_kms_post(self, path: str, body: Dict[str, Any]) -> Tuple[int, Any]:
        import requests as _rq
        headers = {"Accept": "application/json"}
        try:
            headers.update(self._headers())        # a provisioning-exchange device token carries first-use authority
        except Exception:
            pass
        resp = _rq.post(self.api_base.rstrip("/") + path, json=body, headers=headers, timeout=60,
                        verify=self.verify_ssl)
        try:
            payload = resp.json()
        except Exception:
            payload = {"detail": resp.text}
        return resp.status_code, payload

    def _personalize_gcp_kms(self) -> Dict[str, Any]:
        """Two-step personalization with Cloud HSM keys: begin (signed transcript + attestations, AOC returns an
        RSA-OAEP challenge) -> finish (decrypted challenge). Rotates automatically when the configured keys differ
        from the pinned ones (the pinned signing key co-signs); falls back to a recovery exchange when the old key
        can no longer sign (requires a recovery authorization from deployment automation)."""
        from .auth import resolve_device_id
        from .crypto.gcp_kms import GcpKmsError
        prov = self._gcp_kms_provider()
        device = resolve_device_id(strict=True)
        org = (os.getenv("AOC_ORG_ID") or "").strip()
        if not org:
            raise RuntimeError("AOC_ORG_ID is required for Cloud KMS personalization")
        audience = prov.audience(self.api_base)
        base = f"/agents/{self._gcp_kms_state().get('template_id') or self.agent_id}/hsm/gcp-kms"
        seen: Dict[str, str] = {}

        def attempt(mode: str, **kw) -> Tuple[int, Any]:
            token = prov.workload_token(audience)
            code, chal = self._gcp_kms_post(base + "/challenge", {"org_id": org, "device_id": device,
                                                                  "workload_token": token})
            if code != 200:
                raise RuntimeError(f"Cloud KMS challenge failed ({code}): {chal.get('detail')}")
            seen["template_id"] = chal["template_id"]
            ev = prov.evidence(nonce_b64=chal["nonce_b64"], org_id=chal["org_id"], template_id=chal["template_id"],
                               device_id=device, token=token, mode=mode, **kw)
            code, out = self._gcp_kms_post(base + "/begin", {"org_id": org, "evidence": ev})
            if code != 200:
                return code, out
            fin = {"provider": "gcp-kms", "version": 1, "device_id": device, "workload_token": token,
                   "pending_id": out["pending_id"], "challenge_b64": prov.answer(out["challenge_ct_b64"])}
            return self._gcp_kms_post(base + "/finish", {"org_id": org, "evidence": fin})

        code, out = attempt("personalize")
        if code == 409 and "pinned_keys_differ" in str(out.get("detail")):
            pinned = json.loads(out["detail"])
            from .crypto.gcp_kms import GcpKmsKeyUnavailable, spki_sha256
            try:
                old_spki = spki_sha256(prov.public_key_pem_of_version(pinned["pinned_sign_key"]))
            except GcpKmsKeyUnavailable as exc:
                old_spki = None
                logger.warning("[TA] pinned signing key unavailable (%s); trying a recovery exchange", exc)
            if old_spki:
                logger.info("[TA] Cloud KMS keys changed; rotating enrollment (co-signed by the pinned key)")
                try:
                    code, out = attempt("rotate", old_generation=pinned["generation"],
                                        old_sign_key=pinned["pinned_sign_key"], old_sign_spki=old_spki)
                except GcpKmsKeyUnavailable as exc:
                    logger.warning("[TA] pinned signing key became unavailable (%s); trying recovery", exc)
                    old_spki = None
            if not old_spki:
                code, out = attempt("recover")
        if code != 200:
            raise RuntimeError(f"Cloud KMS personalization failed ({code}): {out.get('detail')}")
        inst = out.get("agent") or {}
        bound = inst.get("hsm_enrollment") or {}
        self._save_gcp_kms_state({"template_id": seen.get("template_id"),
                                  "instance_id": inst.get("did") or inst.get("public_id") or str(inst.get("_id") or ""),
                                  "generation": bound.get("generation"), "sign_key": bound.get("sign_key"),
                                  "decrypt_key": bound.get("decrypt_key")})
        return out

    # ---- Cloud KMS state and reconciliation -----------------------------------
    def _gcp_kms_state_path(self) -> pathlib.Path:
        return self.storage_dir / "gcpkms_state.json"

    def _gcp_kms_state(self) -> Dict[str, Any]:
        try:
            return json.loads(self._gcp_kms_state_path().read_text())
        except Exception:
            return {}

    def _save_gcp_kms_state(self, state: Dict[str, Any]) -> None:
        path = self._gcp_kms_state_path()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, sort_keys=True))
        os.replace(tmp, path)

    def reconcile_gcp_kms(self) -> bool:
        """Bring a Cloud KMS workload's enrollment in line with its configured keys. Returns True when it
        re-personalized. Runs before prepare_runtime(); safe to call any time.

        - configured key versions differ from the pinned ones (keys were rotated) -> rotate (pinned key co-signs),
          or recover when the pinned key can no longer sign;
        - this process's instance belongs to a retired generation (another process rotated) -> re-personalize;
        - enrollment revoked -> fail closed."""
        from .auth import resolve_device_id
        state = self._gcp_kms_state()
        if not state.get("instance_id"):
            return False                                     # never personalized here: the app calls personalize()
        prov = self._gcp_kms_provider()
        org = (os.getenv("AOC_ORG_ID") or "").strip()
        device = resolve_device_id(strict=True)
        token = prov.workload_token(prov.audience(self.api_base))
        code, st = self._gcp_kms_post(f"/agents/{state['template_id']}/hsm/gcp-kms/status",
                                      {"org_id": org, "device_id": device, "workload_token": token})
        if code != 200:
            raise RuntimeError(f"Cloud KMS status failed ({code}): {st.get('detail')}")
        if not st.get("enrolled") or not st.get("active"):
            raise SecureInferenceError("Cloud KMS enrollment for this device is revoked or missing")
        current = (st.get("sign_key") == prov.sign_key and st.get("decrypt_key") == prov.decrypt_key
                   and st.get("generation") == state.get("generation") and self.agent_id == state.get("instance_id"))
        if current:
            return False
        logger.info("[TA] Cloud KMS enrollment out of date (keys or generation changed); re-personalizing")
        self._adopt_instance(self._personalize_gcp_kms())
        self.api_key = get_api_key(None, base_url=self.api_base, agent_instance_id=self.agent_id,
                                   storage_dir=str(self.storage_dir), verify_ssl=self.verify_ssl)
        return True

    # ---- TPM evidence (Linux + tpm2-tools) -----------------------------------
    def _linux_os_release(self) -> Tuple[str, str]:
        os_id = ""
        os_ver = ""
        try:
            if os.path.exists("/etc/os-release"):
                with open("/etc/os-release", "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("ID="):
                            os_id = line.split("=", 1)[1].strip('"').lower()
                        elif line.startswith("VERSION_ID="):
                            os_ver = line.split("=", 1)[1].strip('"').lower()
        except Exception:
            pass
        return os_id, os_ver

    def _tpm_preflight(self):
        """
        Validate TPM dependencies before running quote flow, so errors are actionable.
        Returns TPMT_SIGNATURE class if all checks pass.
        """
        required_tools = ("tpm2_createek", "tpm2_createak", "tpm2_readpublic", "tpm2_quote", "tpm2_pcrread")
        missing_tools = [tool for tool in required_tools if not shutil.which(tool)]
        if missing_tools:
            raise RuntimeError(
                "TPM preflight failed: missing tpm2-tools executables: "
                + ", ".join(missing_tools)
                + ". Install package 'tpm2-tools' and ensure tools are in PATH."
            )

        try:
            from tpm2_pytss import TPMT_SIGNATURE  # type: ignore
            return TPMT_SIGNATURE
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "TPM preflight failed: python package 'tpm2-pytss' is not installed. "
                "Install with: pip install 'ephapsys[tpm]'"
            ) from exc
        except Exception as exc:
            os_id, os_ver = self._linux_os_release()
            hint = ""
            if os_id == "ubuntu" and os_ver.startswith("22.04"):
                hint = (
                    " Detected Ubuntu 22.04. This commonly indicates a TSS2 compatibility mismatch "
                    "(Ubuntu ships libtss2 3.x while newer tpm2-pytss expects TSS2 4.x). "
                    "Use a compatible distro/runtime stack or install matching tpm2-tss/tpm2-tools versions."
                )
            raise RuntimeError(
                "TPM preflight failed while importing 'tpm2-pytss': "
                + str(exc)
                + "."
                + hint
            ) from exc

    def _collect_tpm_evidence(self, nonce_b64: str) -> dict:
        """
        Collect TPM2_Quote evidence using tpm2-tools.

        Returns:
          - ak_pub_der_b64 : base64(DER SubjectPublicKeyInfo)
          - quote_b64      : base64(TPMS_ATTEST bytes)
          - sig_b64        : base64(ECDSA signature in DER format)
          - pcrs           : optional { bank, selection[], values{idx:hex} }
        """
        import binascii
        from pathlib import Path
        TPMT_SIGNATURE = self._tpm_preflight()
        from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

        force_real = (os.getenv("PERSONALIZE_ANCHOR") in ("tpm", "tee"))
        evidence = {"nonce_b64": nonce_b64}
        if _dev_allow_insecure() and not force_real:
            evidence.update(
                {
                    "dev": True,
                    "ak_pub_der_b64": _b64(b"dev-ak-pub"),
                    "quote_b64": _b64(b"dev-quote"),
                    "sig_b64": _b64(b"dev-sig"),
                }
            )
            return evidence

        # --- helper to run tools & always log stderr on failure ---
        def run(cmd, **kw):
            kw.setdefault("check", True)
            r = subprocess.run(cmd, capture_output=True, text=True, **kw)
            if r.returncode != 0:
                raise RuntimeError(
                    f"{' '.join(cmd)} failed:\n"
                    f"STDERR: {r.stderr or '<empty>'}\n"
                    f"STDOUT: {r.stdout or '<empty>'}"
                )
            return r

        home = Path(os.path.expanduser("~"))
        tdir = home / ".ephapsys" / "tpm"
        tdir.mkdir(parents=True, exist_ok=True)
        ek_ctx, ak_ctx = tdir / "ek.ctx", tdir / "ak.ctx"
        ak_pub_der, quote_bin, sig_file = tdir / "ak_pub.der", tdir / "quote.bin", tdir / "sig.bin"

        # nonce as bare hex
        nonce_hex = base64.b64decode(nonce_b64).hex()

        # 1) EK
        if not ek_ctx.exists():
            run(["tpm2_createek", "-G", "rsa", "-c", str(ek_ctx)])

        # 2) AK under EK
        def create_ak():
            try:
                ak_ctx.unlink()
            except Exception:
                pass
            run(
                [
                    "tpm2_createak",
                    "-C",
                    str(ek_ctx),
                    "-G",
                    "ecc",
                    "-g",
                    "sha256",
                    "-s",
                    "ecdsa",
                    "-c",
                    str(ak_ctx),
                    "-u",
                    str(tdir / "ak.pub"),
                ]
            )

        if not ak_ctx.exists():
            create_ak()

        # 3) AK DER SPKI
        run(["tpm2_readpublic", "-c", str(ak_ctx), "-o", str(ak_pub_der), "-f", "der"])
        ak_b64 = base64.b64encode(ak_pub_der.read_bytes()).decode("ascii")

        # 4) Quote with PCR fallback
        def do_quote_once() -> str:
            override = os.getenv("TPM_PCR_SPEC")
            pcr_candidates = [override] if override else ["sha256:0", "sha1:0", "sha256:0,1,7"]
            last_err = None
            for spec in pcr_candidates:
                if not spec:
                    continue
                try:
                    run(
                        [
                            "tpm2_quote",
                            "-c",
                            str(ak_ctx),
                            "-l",
                            spec,
                            "-q",
                            nonce_hex,
                            "-m",
                            str(quote_bin),
                            "-s",
                            str(sig_file),
                        ]
                    )
                    return spec
                except RuntimeError as e:
                    last_err = e
            raise RuntimeError(f"tpm2_quote failed for {pcr_candidates}:\n{last_err}")

        try:
            _ = do_quote_once()
        except RuntimeError:
            create_ak()
            run(["tpm2_readpublic", "-c", str(ak_ctx), "-o", str(ak_pub_der), "-f", "der"])
            ak_b64 = base64.b64encode(ak_pub_der.read_bytes()).decode("ascii")
            _ = do_quote_once()

        quote_b64 = base64.b64encode((tdir / "quote.bin").read_bytes()).decode("ascii")

        # 5) Convert TPMT_SIGNATURE → DER ECDSA
        sig_tss = (tdir / "sig.bin").read_bytes()
        tsig = TPMT_SIGNATURE.unmarshal(sig_tss)
        if isinstance(tsig, tuple):  # v1 API returns (obj, rest)
            tsig = tsig[0]

        def _param_to_int(param):
            if hasattr(param, "buffer"):  # TPM2B_ECC_PARAMETER
                return int.from_bytes(bytes(param.buffer), "big")
            try:
                return int(param)
            except Exception:
                return int.from_bytes(bytes(param), "big")

        r = _param_to_int(tsig.signature.ecdsa.signatureR)
        s = _param_to_int(tsig.signature.ecdsa.signatureS)

        from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
        der_sig = encode_dss_signature(r, s)
        sig_b64 = base64.b64encode(der_sig).decode()

        evidence.update({"ak_pub_der_b64": ak_b64, "quote_b64": quote_b64, "sig_b64": sig_b64})


        evidence["kem_pub_pem"] = self._ensure_auth_pub_pem()


        return evidence

    # ---- TEE evidence --------------------------------------------------------
    def _collect_tee_evidence(self, nonce_b64: str) -> dict:
        system = platform.system().lower()
        logger.debug("[TEE] Collecting evidence for system=%s", system)

        if system == "windows":
            return self._collect_windows_tpm_evidence(nonce_b64)
        elif system == "linux":
            if self._has_sgx():
                return self._collect_sgx_evidence(nonce_b64)
            elif self._has_snp():
                return self._collect_snp_evidence(nonce_b64)
            else:
                raise RuntimeError("[TEE] No SGX/TDX or SNP device detected")
        elif system == "darwin":
            return self._collect_secure_enclave_evidence(nonce_b64)
        else:
            raise RuntimeError(f"[TEE] Unsupported OS: {system}")

    # ---- TPM evidence on Windows (stub) --------------------------------------
    def _collect_windows_tpm_evidence(self, nonce_b64: str) -> dict:
        logger.debug("[TEE][Windows] Using TPM evidence")
        # NOTE: This path requires proper tpm2-pytss ESAPI usage. Stub for now.
        raise NotImplementedError("Windows TPM evidence collection not implemented in SDK")

    def _has_sgx(self) -> bool:
        return os.path.exists("/dev/sgx_enclave") or os.path.exists("/dev/tdx-guest")

    def _collect_sgx_evidence(self, nonce_b64: str) -> dict:
        """
        Generate enclave keypair and get DCAP quote binding pubkey + nonce.
        Requires Intel SGX DCAP SDK.
        """
        logger.debug("[TEE][Linux] Using SGX DCAP evidence")
        nonce = base64.b64decode(nonce_b64)

        # Generate enclave keypair (this must happen inside enclave in real deployment)
        priv = ec.generate_private_key(ec.SECP256R1())
        pub = priv.public_key()
        pub_pem = pub.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode()

        # Hash(nonce || pubkey) → REPORTDATA
        hasher = hashes.Hash(hashes.SHA256())
        hasher.update(nonce)
        hasher.update(
            pub.public_bytes(
                encoding=serialization.Encoding.DER,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )
        report_data = hasher.finalize()

        try:
            quote = subprocess.check_output(
                ["/usr/bin/sgx_get_quote", base64.b64encode(report_data).decode()],
                timeout=5,
            )
        except Exception as e:
            logger.error("[TEE][Linux] SGX failed: %s", e)
            raise

        return {
            "sgx_tdx_quote_b64": base64.b64encode(quote).decode(),
            "pubkey_pem": pub_pem,
            "nonce_b64": nonce_b64,
        }

    def _has_snp(self) -> bool:
        return os.path.exists("/sys/kernel/security/sev/guest/attestation_report")

    def _collect_snp_evidence(self, nonce_b64: str) -> dict:
        """
        Generate guest keypair, bind to SNP report via report_data.
        Requires AMD SNP guest driver and access to attestation_report.
        """
        logger.debug("[TEE][Linux] Using SNP evidence")
        nonce = base64.b64decode(nonce_b64)

        # Generate guest keypair
        priv = ec.generate_private_key(ec.SECP256R1())
        pub = priv.public_key()
        pub_pem = pub.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode()

        # Hash(nonce || pubkey) for report_data
        hasher = hashes.Hash(hashes.SHA256())
        hasher.update(nonce)
        hasher.update(
            pub.public_bytes(
                encoding=serialization.Encoding.DER,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )
        report_data = hasher.finalize()

        try:
            # Normally you'd pass report_data to /dev/sev for attestation
            with open("/sys/kernel/security/sev/guest/attestation_report", "rb") as f:
                report = f.read()

            vcek_chain_pem = "-----BEGIN CERTIFICATE-----\n...AMD VCEK cert...\n-----END CERTIFICATE-----"
            return {
                "sev_snp_report_b64": base64.b64encode(report).decode(),
                "vcek_chain_pem": vcek_chain_pem,
                "pubkey_pem": pub_pem,
                "nonce_b64": nonce_b64,
            }
        except Exception as e:
            logger.error("[TEE][Linux] SNP failed: %s", e)
            raise

    def _collect_secure_enclave_evidence(self, nonce_b64: str) -> dict:
        logger.debug("[TEE][macOS] Using Secure Enclave evidence")
        nonce = base64.b64decode(nonce_b64)

        # ---- Dev/test fallback ----
        if _dev_allow_insecure():
            priv = ec.generate_private_key(ec.SECP256R1())
            pub = priv.public_key()

            pub_pem = pub.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            ).decode()

            sig = priv.sign(nonce, ec.ECDSA(hashes.SHA256()))

            # Build a self-signed cert so backend can parse the chain shape
            subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Ephapsys Dev SE")])
            cert = (
                x509.CertificateBuilder()
                .subject_name(subject)
                .issuer_name(issuer)
                .public_key(pub)
                .serial_number(x509.random_serial_number())
                .not_valid_before(x509.datetime.datetime.utcnow())
                .not_valid_after(x509.datetime.datetime.utcnow() + x509.datetime.timedelta(days=30))
                .sign(priv, hashes.SHA256())
            )
            cert_pem = cert.public_bytes(serialization.Encoding.PEM).decode()

            return {
                "apple_secure_enclave_pubkey_pem": pub_pem,
                "apple_secure_enclave_cert_chain": cert_pem,
                "sig_b64": base64.b64encode(sig).decode(),
                "nonce_b64": nonce_b64,
            }

        # Production SE attestation would require PyObjC and proper entitlements.
        raise NotImplementedError("Secure Enclave attestation not wired for production in SDK")

    # ---- dSIM/eUICC evidence -------------------------------------------------
    def _collect_dsim_evidence(self, nonce_b64: str) -> dict:
        evidence: dict = {"nonce_b64": nonce_b64}
        if _dev_allow_insecure():
            evidence.update(
                {
                    "dev": True,
                    "eid": "EID-DEV-0000",
                    "iccid_last4": "9999",
                    "sig_b64": _b64(b"dev-dsim-sig"),
                    "key_cert_pem": "-----BEGIN CERTIFICATE-----\nDEV\n-----END CERTIFICATE-----\n",
                }
            )
        return evidence

    def _collect_hsm_evidence(self, nonce_b64: str) -> dict:
        """
        Collect evidence from an external Hardware Security Module.

        Supported workflows:
          0. Native PKCS#11 when PKCS11_MODULE is set (binding-v1 evidence; see crypto/pkcs11.py).
             Mutually exclusive with the options below.
          1. Cloud KMS / Cloud HSM (GCP) via google-cloud-kms when HSM_KMS_KEY is set.
          2. Helper executable via HSM_HELPER (vendor SDK, etc.; legacy nonce-only evidence).
          3. Static JSON via HSM_EVIDENCE_PATH (mainly for tests).
        """

        if self._pkcs11_enabled():
            others = [k for k in ("HSM_HELPER", "HSM_KMS_KEY", "HSM_EVIDENCE_PATH") if (os.getenv(k) or "").strip()]
            if others:
                raise RuntimeError(
                    "Ambiguous HSM configuration: PKCS11_MODULE is set together with " + ", ".join(others)
                    + ". Configure exactly one HSM provider."
                )
            from .auth import resolve_device_id
            ev = self._pkcs11_provider().personalization_evidence(nonce_b64)
            ev["device_id"] = resolve_device_id(strict=True)
            return ev

        helper = os.getenv("HSM_HELPER")
        evidence_path = os.getenv("HSM_EVIDENCE_PATH")
        kms_key = os.getenv("HSM_KMS_KEY")
        kms_endpoint = os.getenv("HSM_KMS_ENDPOINT")
        kms_credentials = os.getenv("HSM_KMS_CREDENTIALS")
        slot_hint = os.getenv("HSM_SLOT")
        key_label_hint = os.getenv("HSM_KEY_LABEL")
        evidence: Optional[dict] = None

        if helper:
            cmd = shlex.split(helper)
            try:
                proc = subprocess.run(
                    cmd + [nonce_b64],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                logger.error("[HSM] Helper command failed: %s", exc)
                raise RuntimeError(f"HSM helper failed (exit {exc.returncode})") from exc
            out = proc.stdout.strip()
            if not out:
                raise RuntimeError("HSM helper returned empty output")
            try:
                evidence = json.loads(out)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"HSM helper did not return valid JSON: {exc}") from exc
        elif kms_key:
            evidence = self._collect_hsm_evidence_from_kms(
                nonce_b64,
                kms_key,
                endpoint=kms_endpoint,
                credentials_path=kms_credentials,
                slot_hint=slot_hint,
                key_label_hint=key_label_hint,
            )
        elif evidence_path:
            path = pathlib.Path(evidence_path).expanduser()
            if not path.exists():
                raise RuntimeError(f"HSM_EVIDENCE_PATH not found: {path}")
            with open(path, "r", encoding="utf-8") as f:
                try:
                    evidence = json.load(f)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Invalid JSON in {path}: {exc}") from exc

        if evidence is None:
            if _dev_allow_insecure():
                logger.warning("[HSM] Using insecure dev stub evidence")
                return {
                    "dev": True,
                    "nonce_b64": nonce_b64,
                    "sig_b64": _b64(b"dev-hsm-sig"),
                    "note": "Insecure HSM stub evidence",
                }
            raise RuntimeError(
                "HSM personalization requires either 'evidence' argument, "
                "HSM_HELPER, HSM_KMS_KEY, or HSM_EVIDENCE_PATH"
            )

        if not isinstance(evidence, dict):
            raise ValueError("HSM evidence must be a JSON object")

        evidence.setdefault("nonce_b64", nonce_b64)

        missing = [k for k in ("sig_b64",) if k not in evidence]
        if missing:
            raise ValueError(f"HSM evidence missing required field(s): {', '.join(missing)}")

        return evidence

    def _collect_hsm_evidence_from_kms(
        self,
        nonce_b64: str,
        kms_key: str,
        *,
        endpoint: Optional[str],
        credentials_path: Optional[str],
        slot_hint: Optional[str],
        key_label_hint: Optional[str],
    ) -> dict:
        """
        Collect evidence using Google Cloud KMS / Cloud HSM.

        Requires google-cloud-kms (already part of the SDK's dependencies).
        """
        try:
            from google.cloud import kms_v1
            from google.oauth2 import service_account
        except ImportError as exc:
            raise RuntimeError(
                "google-cloud-kms is required for HSM anchors configured via HSM_KMS_KEY"
            ) from exc

        client_kwargs: Dict[str, Any] = {}
        if endpoint:
            client_kwargs["client_options"] = {"api_endpoint": endpoint}
        if credentials_path:
            cred_path = os.path.expanduser(credentials_path)
            if not os.path.exists(cred_path):
                raise RuntimeError(f"HSM_KMS_CREDENTIALS not found: {cred_path}")
            client_kwargs["credentials"] = service_account.Credentials.from_service_account_file(cred_path)

        client = kms_v1.KeyManagementServiceClient(**client_kwargs)

        key_name = self._normalize_kms_key_name(client, kms_key)
        nonce = base64.b64decode(nonce_b64)
        digest = hashlib.sha256(nonce).digest()

        digest_msg = kms_v1.Digest(sha256=digest)
        resp = client.asymmetric_sign(request={"name": key_name, "digest": digest_msg})
        sig_b64 = base64.b64encode(resp.signature).decode("ascii")

        pub = client.get_public_key(request={"name": key_name})
        pubkey_pem = pub.pem

        version = client.get_crypto_key_version(request={"name": key_name})
        components = self._parse_kms_resource_name(key_name)

        slot_value = slot_hint or (
            f"{components.get('project')}/{components.get('location')}/{components.get('key_ring')}"
            if components
            else None
        )
        key_label_value = key_label_hint or (
            f"{components.get('crypto_key')}@{components.get('version')}"
            if components
            else None
        )

        evidence: Dict[str, Any] = {
            "nonce_b64": nonce_b64,
            "sig_b64": sig_b64,
            "pubkey_pem": pubkey_pem,
            "provider": "gcp-kms",
            "kms_key_name": key_name,
        }
        if slot_value:
            evidence["slot"] = slot_value
        if key_label_value:
            evidence["key_label"] = key_label_value
        if version.algorithm:
            evidence["kms_algorithm"] = version.algorithm.name
        if version.protection_level:
            evidence["kms_protection_level"] = version.protection_level.name

        return evidence

    @staticmethod
    def _parse_kms_resource_name(name: str) -> Dict[str, str]:
        pattern = (
            r"^projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)/"
            r"keyRings/(?P<key_ring>[^/]+)/cryptoKeys/(?P<crypto_key>[^/]+)/"
            r"(?:cryptoKeyVersions/(?P<version>[^/]+))?$"
        )
        match = re.match(pattern, name)
        return match.groupdict() if match else {}

    def _normalize_kms_key_name(self, client: "kms_v1.KeyManagementServiceClient", key_name: str) -> str:  # type: ignore[name-defined]
        if "/cryptoKeyVersions/" in key_name:
            return key_name

        crypto_key = client.get_crypto_key(request={"name": key_name})
        if not crypto_key.primary or not crypto_key.primary.name:
            raise RuntimeError(
                "KMS key has no primary cryptoKeyVersion; specify HSM_KMS_KEY with /cryptoKeyVersions/<n>"
            )
        return crypto_key.primary.name

    # ---------- runtime preparation ----------
    def _cache_dir(self) -> pathlib.Path:
        return _mkdir(self.storage_dir / "cache" / self.agent_id)

    def _artifact_dst(self, model_id: str, filename: str) -> pathlib.Path:
        """
        Local path for a cached artifact.
        Example: .ephapsys_state/cache/<agent_id>/<model_id>/<filename>
        """
        return _mkdir(self._cache_dir() / model_id) / filename

    def _normalize_artifact_filename(self, name: str, url: str) -> str:
        """
        Normalize artifact filenames for local runtime loading.
        Handles backend/object-store names like:
          <sha256>-tokenizer.json  -> tokenizer.json
        Strips query strings from signed URLs.
        Prefers explicit artifact key names when they look like filenames.
        """
        # Prefer explicit artifact name when it already carries a canonical filename.
        if isinstance(name, str) and "." in name and "/" not in name and "?" not in name:
            return name

        # Strip query string from URL (e.g., GCS signed URL params)
        from urllib.parse import urlparse
        clean_url = urlparse(url or "").path

        candidate = os.path.basename(clean_url)
        # Strip '<64 hex>-' prefix if present.
        m = re.match(r"^[0-9a-fA-F]{64}-(.+)$", candidate)
        if m:
            return m.group(1)
        return candidate

    def _download_http_with_retry(self, src: str, dst: pathlib.Path, progress_cb=None) -> str:
        """Download a file with retries. If progress_cb is provided, call it with
        (file_name, bytes_downloaded, total_bytes) instead of printing progress."""
        import urllib.request
        import urllib.error

        retries = max(1, int(os.getenv("AOC_DOWNLOAD_RETRIES", "3")))
        timeout_s = float(os.getenv("AOC_DOWNLOAD_TIMEOUT", "60"))
        chunk_size = max(8 * 1024, int(os.getenv("AOC_DOWNLOAD_CHUNK_KB", "256")) * 1024)
        show_builtin_progress = progress_cb is None and os.getenv("AOC_DOWNLOAD_PROGRESS", "1") != "0"

        # A process killed mid-download (service restart, OOM, reboot) leaves its temp file
        # behind; on a small disk every later attempt then costs another partial copy.
        _remove_stale_partial_downloads(dst)

        last_exc: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            started = time.time()
            # A temp name per download: two downloads of the same file (two TrustedAgents of one instance,
            # or two threads) used to share `<file>.part`, and one's rename then failed with ENOENT.
            # Unique across processes and containers sharing the cache; held under a lock from
            # before the first byte through the rename (see _LockedTemp, _remove_stale_partial_downloads).
            tmp: Optional[pathlib.Path] = None
            downloaded = 0
            check_every = _FREE_CHECK_BYTES
            next_check = check_every
            try:
                req = urllib.request.Request(src, headers={"User-Agent": "ephapsys-sdk/1.0"})
                with _LockedTemp(dst) as lt, urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    tmp, f, locked = lt.path, lt.file, lt.locked
                    cl = resp.headers.get("Content-Length")
                    total = int(cl) if cl and cl.isdigit() else 0
                    # Refuse before writing: a download that cannot fit fills the disk, fails,
                    # and leaves the device unable to install anything else.
                    _check_free_space(dst, total)
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_check:
                            # Parallel downloads and unknown sizes are only caught while writing:
                            # stop before the reserve is gone.
                            next_check = downloaded + check_every
                            low = _below_reserve(dst)
                            if low is not None:
                                raise InsufficientDiskSpace(
                                    f"{dst.name}: free space fell to {low / 2**20:.0f} MiB, below the "
                                    f"{_min_free_bytes() / 2**20:.0f} MiB reserve, after {downloaded / 2**20:.0f} MiB"
                                )
                        if progress_cb:
                            progress_cb(dst.name, downloaded, total)
                        elif show_builtin_progress and total > 0 and downloaded % (5 * 1024 * 1024) < chunk_size:
                            elapsed = max(0.001, time.time() - started)
                            mbps = (downloaded / (1024 * 1024)) / elapsed
                            pct = (downloaded * 100.0) / total
                            if sys.stdout.isatty():
                                print(f"\r\033[2K[SDK][Download] {dst.name}: {pct:.1f}% ({mbps:.2f} MiB/s)", end="", flush=True)
                    f.flush()
                    if locked:
                        # Renamed while still locked, so no cleanup can take it in between.
                        os.replace(tmp, dst)

                if not locked:
                    os.replace(tmp, dst)
                elapsed = max(0.001, time.time() - started)
                mbps = (downloaded / (1024 * 1024)) / elapsed
                if show_builtin_progress and sys.stdout.isatty():
                    print(f"\r\033[2K[SDK][Download] {dst.name}: complete ({downloaded/(1024*1024):.1f} MiB in {elapsed:.1f}s, {mbps:.1f} MiB/s)")
                elif progress_cb:
                    progress_cb(dst.name, downloaded, total)  # final callback
                logger.info("[SDK][Download] Completed %s (%.2f MiB in %.2fs, %.2f MiB/s)", dst.name, downloaded/(1024*1024), elapsed, mbps)
                return str(dst)
            except Exception as exc:
                last_exc = exc
                try:
                    if tmp is not None and tmp.exists():
                        tmp.unlink()
                except Exception:
                    pass
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404):
                    break
                if isinstance(exc, InsufficientDiskSpace):
                    raise
                if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                    raise InsufficientDiskSpace(f"{dst.name}: no space left in {dst.parent}") from exc
                if attempt >= retries:
                    break
                backoff = min(5.0, 0.5 * (2 ** (attempt - 1)))
                logger.warning(
                    "[SDK][Download] Retry %d/%d for %s after error: %s (sleep %.1fs)",
                    attempt,
                    retries,
                    src,
                    exc,
                    backoff,
                )
                time.sleep(backoff)

        raise RuntimeError(f"Download failed for {src}: {last_exc}") from last_exc

    def _fetch_signed_artifact_urls(self, model_id: str, entry: Dict[str, Any] = None) -> Dict[str, Dict[str, Any]]:
        """Fetch signed GCS URLs for model artifacts from the backend.
        Tries model_id first, then falls back to template_id if available."""
        import requests
        ids_to_try = [model_id]
        if entry:
            tmpl = entry.get("template_id") or entry.get("parent_model_id")
            if tmpl and str(tmpl) != model_id:
                ids_to_try.append(str(tmpl))
        for mid in ids_to_try:
            try:
                url = f"{self.api_base}/models/{mid}/artifact-urls"
                headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
                resp = requests.get(url, headers=headers, timeout=30, verify=self.verify_ssl)
                if resp.ok:
                    data = resp.json()
                    if data.get("source") == "gcs" and data.get("artifacts"):
                        logger.info("[SDK] Got %d GCS signed URLs for %s", len(data["artifacts"]), mid)
                        return {a["name"]: {"url": a["url"], "size": a.get("size", 0)} for a in data["artifacts"]}
            except Exception as e:
                logger.debug("[SDK] Signed URL fetch failed for %s: %s", mid, e)
        return {}

    def _check_native_sie_entry(self, mid: str, entry: Dict[str, Any]) -> None:
        """Native pinned (PKCS#11 / Cloud KMS) path: every model's ECM arrives only as SIE ciphertext."""
        if not entry.get("cipher_ecm_uri") or entry.get("sie_wrapped_cek_b64") is None:
            raise SecureInferenceError(f"Native PKCS#11 manifest for model {mid} lacks SIE ciphertext/wrapped CEK")
        if not (entry.get("cipher_ecm_digest") or "").removeprefix("sha256:"):
            raise SecureInferenceError(f"Native PKCS#11 manifest for model {mid} lacks cipher_ecm_digest")
        if entry.get("ecm_uri"):
            raise SecureInferenceError(f"Native PKCS#11 manifest for model {mid} must not carry a plaintext ecm_uri")
        ecm_like = [n for n, m in (entry.get("artifact_urls") or {}).items() if self._is_ecm_artifact(n, m)]
        if ecm_like:
            raise SecureInferenceError(f"Native PKCS#11 manifest for model {mid} lists plaintext ECM artifacts: {ecm_like}")

    @staticmethod
    def _is_ecm_artifact(name: str, meta: Optional[Dict[str, Any]] = None) -> bool:
        """True for artifacts that look like a plaintext ECM / Λ (never allowed on the native PKCS#11 path)."""
        meta = meta or {}
        cands = [str(name or "")] + [str(meta.get(k) or "") for k in ("url", "storage_path", "name", "kind")]
        for c in cands:
            base = c.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1].lower()
            if base in ("ecm", "ecm.pt", "ecm.bin", "lambda_ecm", "lambda_ecm.pt") or base.endswith(".ecm") \
                    or base.startswith("ecm.") or str(meta.get("kind") or "").lower() == "ecm":
                return True
        return False

    def _prepare_artifacts_parallel(self, model_id: str, artifacts: Dict[str, Dict[str, Any]], model_dir: pathlib.Path) -> Dict[str, str]:
        """
        Download/validate artifacts for a model with bounded parallelism.
        Returns {artifact_name: local_path}
        """
        workers = max(1, int(os.getenv("AOC_DOWNLOAD_WORKERS", "4")))

        # Use pre-fetched GCS signed URLs if available
        signed_urls = getattr(self, "_signed_urls_cache", None) or self._fetch_signed_artifact_urls(model_id)

        jobs: List[Tuple[str, str, str, pathlib.Path]] = []
        self._total_download_bytes = 0
        self._downloaded_bytes = 0
        for name, meta in artifacts.items():
            fname_key = self._normalize_artifact_filename(name, meta.get("url") or meta.get("storage_path") or name)
            # Prefer signed GCS URL if available
            if fname_key in signed_urls:
                url = signed_urls[fname_key]["url"]
                self._total_download_bytes += signed_urls[fname_key].get("size", 0)
            else:
                url = meta.get("url") or meta.get("storage_path")
                self._total_download_bytes += int(meta.get("size") or 0)
            if not url:
                continue
            sha = (meta.get("sha256") or "").removeprefix("sha256:")
            fname = self._normalize_artifact_filename(name, url)
            dst = model_dir / fname
            jobs.append((name, url, sha, dst))

        import threading
        _dl_lock = threading.Lock()
        _prev_map = {}

        def _progress_cb(file_name, bytes_dl, total):
            """Aggregate progress across all artifact downloads."""
            with _dl_lock:
                prev = _prev_map.get(file_name, 0)
                self._downloaded_bytes += (bytes_dl - prev)
                _prev_map[file_name] = bytes_dl
            cb = getattr(self, "_runtime_progress_cb", None)
            if cb:
                cb(self._downloaded_bytes, self._total_download_bytes)

        def _fetch(job: Tuple[str, str, str, pathlib.Path]) -> Tuple[str, str]:
            name, url, sha, dst = job
            if not dst.exists():
                logger.debug("[SDK] Downloading %s:%s → %s", model_id, name, dst)
                self._download(url, dst, progress_cb=_progress_cb if getattr(self, '_runtime_progress_cb', None) else None)
            else:
                logger.debug("[SDK] Cache hit %s:%s → %s", model_id, name, dst)
                # Count cached file as already downloaded
                if dst.exists():
                    self._downloaded_bytes += dst.stat().st_size
            if sha:
                calc = sha256_file(str(dst))
                if calc.lower() != sha.lower():
                    raise RuntimeError(f"Digest mismatch for {name} (got {calc}, expected {sha})")
            return name, str(dst)

        local_paths: Dict[str, str] = {}
        if not jobs:
            return local_paths

        max_workers = min(workers, len(jobs))
        if max_workers <= 1:
            for job in jobs:
                name, path = _fetch(job)
                local_paths[name] = path
            return local_paths

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {pool.submit(_fetch, job): job[0] for job in jobs}
            for fut in concurrent.futures.as_completed(fut_map):
                name = fut_map[fut]
                try:
                    _name, path = fut.result()
                    local_paths[_name] = path
                except Exception as exc:
                    raise RuntimeError(
                        f"Artifact preparation failed for model {model_id}, artifact {name}: {exc}"
                    ) from exc
        return local_paths

    def _download(self, src: str, dst: pathlib.Path, progress_cb=None) -> str:
        """
        Download or copy an artifact to the local cache.
        Returns the final path.
        """
        if not src:
            raise RuntimeError("Empty artifact URL/path")

        _mkdir(dst.parent)
        if _is_http(src):
            return self._download_http_with_retry(src, dst, progress_cb=progress_cb)
        else:
            if not os.path.exists(src):
                raise RuntimeError(f"Artifact source not found: {src}")
            if str(dst) != src:
                shutil.copyfile(src, dst)
        return str(dst)

    def _download_all_artifacts(self, model_id: str, artifacts: Dict[str, Dict[str, str]]) -> Dict[str, str]:
        """
        Download all artifacts for a given model entry into cache.
        Returns {name: local_path}.
        """
        local_dir = _mkdir(self._cache_dir() / model_id / "artifacts")
        local_paths: Dict[str, str] = {}

        failures: List[Tuple[str, str, Exception]] = []

        for name, meta in artifacts.items():
            url = meta.get("url") or meta.get("storage_path")
            if not url:
                logger.warning("[SDK][Artifacts] ⚠️ No URL for %s:%s", model_id, name)
                continue
            try:
                fname = self._normalize_artifact_filename(name, url)
                dst = local_dir / fname
                logger.debug("[SDK][Artifacts] → downloading %s:%s from %s", model_id, name, url)
                resolved = self._download(url, dst)
                local_paths[name] = resolved
                logger.debug("[SDK][Artifacts] ✅ Downloaded %s:%s → %s", model_id, name, resolved)
            except Exception as e:
                if name in getattr(self, "_optional_artifacts", set()):
                    logger.warning("[SDK][Artifacts] optional %s:%s unavailable (%s); skipping", model_id, name, e)
                    continue
                logger.error("[SDK][Artifacts] ❌ Failed %s:%s from %s: %s", model_id, name, url, e)
                failures.append((name, url, e))

        if failures:
            first_name, first_url, first_exc = failures[0]
            raise RuntimeError(
                f"Required artifact download failed ({model_id}:{first_name} ← {first_url}): {first_exc}"
            ) from first_exc

        return local_paths


    def _fetch_manifest(self, retries: int = 5, delay: float = 1.0) -> Optional[Dict[str, Any]]:
        """Fetch manifest with retries and template/legacy ID fallbacks."""

        def _candidate_ids() -> List[Tuple[str, bool]]:
            candidates: List[Tuple[str, bool]] = []
            template_ids: Set[str] = set()

            if self._initial_agent_id:
                template_ids.add(str(self._initial_agent_id))

            try:
                status_doc = self.get_status()
                agent_doc = status_doc.get("agent") or {}
                tpl_id = agent_doc.get("template_id") or agent_doc.get("template")
                if tpl_id:
                    template_ids.add(str(tpl_id))
            except Exception as e:
                logger.debug("[SDK] manifest fallback status fetch failed: %s", e)

            seen: Set[str] = set()
            for aid in getattr(self, "_identity_history", []):
                if not aid or aid in seen:
                    continue
                allow = aid in template_ids
                candidates.append((aid, allow))
                seen.add(aid)

            for tpl in template_ids:
                if tpl not in seen:
                    candidates.append((tpl, True))
            return candidates

        last_error: Optional[Exception] = None

        for aid, allow_uncert in _candidate_ids():
            for attempt in range(1, max(1, retries) + 1):
                try:
                    logger.debug("[SDK] Fetching manifest for agent %s (attempt %d/%d)", aid, attempt, retries)
                    path = f"/agents/{aid}/manifest/download"
                    if allow_uncert:
                        path = f"{path}?allow_uncertified=true"
                    man = request(
                        "GET",
                        self.api_base,
                        path,
                        headers=self._headers(),
                        verify_ssl=self.verify_ssl,
                    )
                    if isinstance(man, dict) and "models" in man:
                        for idx, model in enumerate(man["models"]):
                            arts = model.get("artifacts", {})
                            logger.debug(
                                "[SDK]   - model[%d] id=%s artifacts=%s",
                                idx,
                                model.get("id"),
                                list(arts.keys()),
                            )
                        return man
                    logger.warning("[SDK] ⚠️ Manifest missing 'models' key for agent %s: %s", aid, man)
                except Exception as e:
                    last_error = e
                    logger.debug("[SDK] Manifest fetch error for %s: %s", aid, e)
                    if attempt < retries:
                        time.sleep(delay)
            # If we reach here, try next candidate ID (e.g., template)

        if last_error:
            print(f"[SDK] ❌ Manifest download failed: {last_error}")
        return None



     # ---- Backend helpers ----
    def _using_ejbca_backend(self) -> bool:
        """
        Return True if PKI backend is set to 'ejbca'.
        Used to decide whether to include CSR during personalize().
        """
        return os.getenv("PKI_BACKEND", "").lower() == "ejbca"



    def _generate_csr(self, agent_id: str) -> str:
        """
        Generate a CSR PEM for this agent, signed by the agent's durable device key, so the issued
        certificate binds the same key the AOC authenticates. Never uses a throwaway key.
          - PKCS#11 configured: the token SIGN key signs on the token.
          - Otherwise: the durable device identity key (the key used for device auth).
        """
        cn = f"agent:{agent_id}"
        if self._pkcs11_enabled():
            return self._pkcs11_provider().build_csr(cn)
        self._ensure_auth_pub_pem()                       # creates the durable key if absent
        key = serialization.load_pem_private_key(self._load_kem_priv().encode(), password=None)
        if not isinstance(key, ec.EllipticCurvePrivateKey):
            raise RuntimeError("Durable device key must be EC")
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
        csr = x509.CertificateSigningRequestBuilder().subject_name(subject).sign(key, hashes.SHA256())
        return csr.public_bytes(serialization.Encoding.PEM).decode("utf-8")

    def _pkcs11_enabled(self) -> bool:
        return bool((os.getenv("PKCS11_MODULE") or "").strip())

    def _gcp_kms_enabled(self) -> bool:
        """Native Cloud KMS path: both the Cloud HSM signing key and the decrypt key are configured."""
        from .crypto.gcp_kms import GcpKmsProvider
        return GcpKmsProvider.configured()

    def _gcp_kms_provider(self):
        from .crypto.gcp_kms import GcpKmsProvider
        return GcpKmsProvider.shared()

    def _pkcs11_provider(self):
        """Lazily construct the (fail-closed) PKCS#11 token provider from env; cached per agent."""
        prov = getattr(self, "_pkcs11_provider_cache", None)
        if prov is None:
            from .crypto.pkcs11 import Pkcs11Provider
            prov = Pkcs11Provider.from_env()
            self._pkcs11_provider_cache = prov
        return prov

    def _ensure_auth_pub_pem(self) -> str:
        if self._pkcs11_enabled():
            # KEM (SIE recipient) key lives on the token; never generate a software key in this mode.
            return self._pkcs11_provider().public_key_pem("kem")
        priv_p, pub_p = self._kem_key_paths()
        if pub_p.exists():
            return pub_p.read_text()

        _mkdir(priv_p.parent)
        prv = ec.generate_private_key(ec.SECP256R1())
        pub = prv.public_key()
        priv_p.write_bytes(
            prv.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        pub_p.write_bytes(
            pub.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )
        return pub_p.read_text()


    # def _kem_key_paths(self):
    #     keystore = self._cache_dir() / "kem"
    #     _mkdir(keystore)
    #     return keystore / "kem_priv.pem", keystore / "kem_pub.pem"

    # def _load_kem_priv(self) -> str:
    #     priv_p, _ = self._kem_key_paths()
    #     return priv_p.read_text()


    def _kem_key_paths(self):
        # Stable device-wide keystore (survives DID/agent_id switch)
        keystore = _mkdir(self.storage_dir / "kem")
        return keystore / "kem_priv.pem", keystore / "kem_pub.pem"

    def _load_kem_priv(self) -> str:
        priv_p, pub_p = self._kem_key_paths()
        if priv_p.exists():
            return priv_p.read_text()

        # ---- Migration: look for old keys under any agent-scoped cache
        # and for alternate filenames (key_priv.pem/key_pub.pem), then move here.
        cache_root = self.storage_dir / "cache"
        try:
            for agent_dir in (cache_root.glob("*/kem")):
                # Prefer kem_priv.pem but accept key_priv.pem
                candidates = [
                    agent_dir / "kem_priv.pem",
                    agent_dir / "key_priv.pem",
                ]
                for cand in candidates:
                    if cand.exists():
                        # match pub, too (best effort)
                        pub_old = agent_dir / ("kem_pub.pem" if cand.name == "kem_priv.pem" else "key_pub.pem")
                        # ensure keystore exists
                        _mkdir(priv_p.parent)
                        # move/rename
                        shutil.move(str(cand), str(priv_p))
                        if pub_old.exists():
                            shutil.move(str(pub_old), str(pub_p))
                        return priv_p.read_text()
        except Exception:
            pass

        # If we get here, the key hasn't been generated yet; let evidence path create it.
        raise FileNotFoundError(f"KEM private key not found at {priv_p}")

    def prepare_runtime(
        self,
        force: bool = False,
        progress_cb=None,
        join_clusters: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Prepare runtime for all models (cached per agent instance):
          - fetch manifest from backend
          - download artifacts into cache
          - register each model by kind (one per kind)
          - optionally join one or more A2A clusters

        Returns: {kind: {"model_path": <dir>, "artifacts": {...}}}

        Cluster auto-join:
          If ``join_clusters`` is provided, the agent attempts to join
          each listed cluster (idempotent server-side). When unset, the
          ``EPHAPSYS_AGENT_CLUSTER_IDS`` environment variable
          (comma-separated cluster IDs) is consulted. Auto-join is
          best-effort: failures are logged but never propagate, so a
          missing or unreachable cluster does not block model preparation.

        pass force=True to refresh the cached runtimes.
        progress_cb: optional callback(bytes_downloaded, total_bytes) for download progress.
        """
        if self._gcp_kms_enabled() and self.reconcile_gcp_kms():
            force = True                                     # new instance: never reuse the retired one's runtime
        self._runtime_progress_cb = progress_cb
        try:
            runtimes = self._ensure_runtime(force=force)
        finally:
            self._runtime_progress_cb = None

        cluster_ids = _resolve_cluster_join_targets(join_clusters)
        if cluster_ids:
            _auto_join_clusters(
                api_base=self.api_base,
                api_key=self.api_key,
                agent_id=self.agent_id,
                cluster_ids=cluster_ids,
                org_id=os.getenv("AOC_ORG_ID", ""),
            )

        return {kind: dict(paths) for kind, paths in runtimes.items()}

    def _ensure_runtime(self, force: bool = False) -> Dict[str, Dict[str, Any]]:
        """Populate runtime cache if missing or refresh requested."""
        if force or self._runtime_cache is None:
            runtimes = self._build_runtime()
            self._runtime_cache = runtimes
        return self._runtime_cache

    def _invalidate_runtime_cache(self) -> None:
        """Clear cached runtimes (e.g., after agent_id switches)."""
        self._runtime_cache = None

    def _record_identity(self, agent_id: Optional[str]) -> None:
        """Track recently used agent identifiers for manifest fallback."""
        if not agent_id:
            return
        cleaned = str(agent_id)
        self._identity_history = [cleaned] + [aid for aid in self._identity_history if aid != cleaned]

    @contextmanager
    def _suppress_transformers_warnings(self):
        """Temporarily silence transformers logging/warnings (e.g., Gemma eager hint)."""
        try:
            from transformers.utils import logging as hf_logging
            prev_level = hf_logging.get_verbosity()
            hf_logging.set_verbosity_error()
        except Exception:
            hf_logging = None
            prev_level = None
        buffer = io.StringIO()
        with warnings.catch_warnings(), redirect_stdout(buffer), redirect_stderr(buffer):
            warnings.simplefilter("ignore")
            try:
                yield
            finally:
                if hf_logging is not None and prev_level is not None:
                    hf_logging.set_verbosity(prev_level)
                leftover = buffer.getvalue().strip()
                if leftover:
                    logger.debug("[SDK][Transformers] %s", leftover)

    def _adapt_state_dir(self) -> pathlib.Path:
        agent_safe = self.agent_id.replace(":", "_")
        path = self.storage_dir / "adapt" / agent_safe
        path.mkdir(parents=True, exist_ok=True)
        return path

    # Runtime slots only the SDK's own handlers set. A downloaded artifact that happens to carry one of
    # these names (or a leading underscore) never reaches the runtime under that name: an artifact called
    # "ecm_path" must not be able to stand in for an ECM that no delivery handler accepted.
    _RESERVED_RUNTIME_KEYS = frozenset({
        "ecm_path", "ecm_bytes", "model_path", "kind", "config", "ephaptic", "model_id", "gguf_path",
    })

    @classmethod
    def _artifact_runtime_paths(cls, downloaded: Dict[str, Any]) -> Dict[str, Any]:
        """The downloaded artifacts as runtime entries, without any reserved runtime slot."""
        out: Dict[str, Any] = {}
        for name, path in (downloaded or {}).items():
            if name in cls._RESERVED_RUNTIME_KEYS or str(name).startswith("_"):
                logger.warning("[SDK] Artifact %r uses a reserved runtime name; not exposed to the runtime", name)
                continue
            out[name] = path
        return out

    @staticmethod
    def _artifact_file_names(meta: Any) -> List[str]:
        """Every file name an artifact's metadata reveals: file_name, else the last path segment of its
        url / storage_path / path / uri (query strings stripped)."""
        if not isinstance(meta, dict):
            return []
        names: List[str] = []
        for key in ("file_name", "url", "storage_path", "path", "uri", "gcs_uri"):
            raw = str(meta.get(key) or "").split("?", 1)[0].split("#", 1)[0]
            base = pathlib.PurePosixPath(raw).name if raw else ""
            if base:
                names.append(base)
        return names

    @staticmethod
    def _listed_ecm(arts: Dict[str, Any]) -> Optional[str]:
        """The manifest key of an ECM tensor listed among a model's plain artifacts, or None. File names
        decide: if any name the metadata reveals (file_name, or the url / storage path when file_name is
        absent) is a *.json file (ecm.json, the settings record), the entry is never an ECM, even under the
        key "ecm". The key "ecm" is accepted when its file is a *.pt or carries no name at all; any key whose
        file is *ecm.pt is accepted too."""
        for name, meta in (arts or {}).items():
            fnames = [n.lower() for n in TrustedAgent._artifact_file_names(meta)]
            if any(n.endswith(".json") for n in fnames):
                continue
            if any(n.endswith("ecm.pt") for n in fnames) or (
                    name == "ecm" and (not fnames or all(n.endswith(".pt") for n in fnames))):
                return name
        return None

    @staticmethod
    def _anchor_mode_from(st_full: Dict[str, Any]) -> Tuple[Optional[str], str]:
        state = (st_full or {}).get("state", {}) or {}
        anchor = (st_full or {}).get("anchor") or state.get("anchor")
        mode = (st_full or {}).get("mode") or ("insecure" if anchor == "none" else "secure")
        return anchor, mode

    def _fresh_software_anchor_mode(self) -> bool:
        """Read status now (no status cache) and return True only for anchor "none" / mode "insecure".
        Any error counts as secure."""
        try:
            doc = request("GET", self.api_base, f"/agents/{self.agent_id}/status",
                          headers=self._headers(), verify_ssl=self.verify_ssl)
            anchor, mode = self._anchor_mode_from(doc)
            return anchor == "none" and mode == "insecure"
        except Exception as exc:
            logger.warning("[SDK][ECM] Anchor mode unknown (%s); a listed ECM is not used", exc)
            return False

    def _use_listed_ecm(self, mid: str, kind: str, name: str, meta: Dict[str, Any], path: Optional[str],
                        strict_sie: bool, build_insecure: Dict[str, bool]) -> Optional[str]:
        """The local path of a listed (plaintext) ECM to apply on a software-anchor device, or None (ignored).
        The insecure decision is made once per runtime build from a fresh status read."""
        if strict_sie:
            logger.warning("[SDK][ECM] A plaintext ECM is listed for %s (%s) on a PKCS#11/KMS instance; ignored", kind, mid)
            return None
        if "insecure" not in build_insecure:
            build_insecure["insecure"] = self._fresh_software_anchor_mode()
        if not build_insecure["insecure"]:
            logger.warning("[SDK][ECM] A plaintext ECM is listed for %s (%s) on a secure instance; ignored", kind, mid)
            return None
        expected = str((meta or {}).get("sha256") or "").lower().removeprefix("sha256:")
        if not expected:
            raise RuntimeError(f"Listed ECM for model {mid} ({kind}) has no digest; refusing to apply it")
        if not path or not os.path.exists(path):
            raise RuntimeError(f"Listed ECM for model {mid} ({kind}) was not downloaded")
        got = sha256_file(str(path)).lower()
        if got != expected:
            raise RuntimeError(f"Listed ECM digest mismatch for model {mid} ({kind}): got {got}, expected {expected}")
        logger.warning("[SDK][ECM] Software anchor: applying the listed plaintext ECM for %s (%s); test devices only",
                       kind, mid)
        return str(path)

    def _adapt_state_path(self, kind: str) -> pathlib.Path:
        return self._adapt_state_dir() / f"{kind}.json"

    def _load_adapt_state(self, kind: str) -> Dict[str, Any]:
        try:
            path = self._adapt_state_path(kind)
            if path.exists():
                return json.loads(path.read_text())
        except Exception as exc:
            logger.debug("[SDK][Adapt] Failed to load state for %s: %s", kind, exc)
        return {"lambda_scale": 1.0}

    def _save_adapt_state(self, kind: str, state: Dict[str, Any]) -> None:
        try:
            path = self._adapt_state_path(kind)
            path.write_text(json.dumps(state, indent=2))
        except Exception as exc:
            logger.warning("[SDK][Adapt] Failed to persist state for %s: %s", kind, exc)

    def _build_runtime(self) -> Dict[str, Dict[str, Any]]:
        manifest = self._fetch_manifest()
        if not (manifest and isinstance(manifest.get("models"), list) and manifest["models"]):
            raise RuntimeError("Manifest not available or empty")

        runtimes: Dict[str, Dict[str, Any]] = {}
        build_insecure: Dict[str, bool] = {}  # software-anchor decision for THIS build only (fresh status)

        for entry in manifest["models"]:
            model_start = time.time()
            mid = entry.get("id") or "model0"
            kind = entry.get("kind") or "unknown"

            # ✅ enforce one model per kind
            if kind in runtimes:
                raise RuntimeError(f"Duplicate model kind '{kind}' in manifest")

            arts = entry.get("artifact_urls", {})
            model_dir = self._cache_dir() / mid
            os.makedirs(model_dir, exist_ok=True)

            kms_sie = self._gcp_kms_enabled()
            strict_sie = self._pkcs11_enabled() or kms_sie
            if strict_sie:
                self._check_native_sie_entry(mid, entry)

            # Pre-fetch GCS signed URLs for this model
            self._signed_urls_cache = self._fetch_signed_artifact_urls(mid, entry)

            downloaded: Dict[str, str] = self._prepare_artifacts_parallel(mid, arts, model_dir)
            local_paths: Dict[str, Any] = self._artifact_runtime_paths(downloaded)

            # ✅ Handle ECM securely (via SIEManager)
            if "cipher_ecm_uri" in entry:
                sie = SIEManager(
                    base_url=self.api_base,
                    agent_id_or_did=self.agent_id,
                    state_dir=str(model_dir),
                    api_key=self.api_key,
                    verify_ssl=self.verify_ssl,
                    **({"kms": self._gcp_kms_provider()} if kms_sie
                       else {"tpm_ecdh": self._pkcs11_provider().ecdh} if strict_sie
                       else {"privkey_loader": lambda: self._load_kem_priv()}),
                    strict=strict_sie,
                )
                try:
                    ecm_bytes = sie.ensure_ecm_cached_and_get_bytes(entry)
                    local_paths["ecm_bytes"] = ecm_bytes
                    logger.debug("[SDK][ECM] Secure ECM loaded for %s (%s)", kind, mid)

                except Exception as e:
                    if strict_sie:
                        raise                                    # fail closed: never run without the governed ECM
                    print(f"[SDK][ECM] ⚠️ Secure ECM load failed for {kind}: {e}")
                    logger.warning("[SDK][ECM] ⚠️ Secure ECM load failed for %s: %s", kind, e)
            elif entry.get("ecm_uri"):
                ecm_url = entry["ecm_uri"]
                dst = model_dir / "ecm.pt"
                try:
                    logger.debug("[SDK][ECM] downloading plaintext ECM for %s (%s) from %s", kind, mid, ecm_url)
                    self._download(ecm_url, dst)
                    local_paths["ecm_path"] = str(dst)
                    logger.debug("[SDK][ECM] Secure ECM loaded for %s (%s)", kind, mid)
                except Exception as e:
                    raise RuntimeError(
                        f"ECM download failed for model {mid} ({kind}) from {ecm_url}: {e}"
                    ) from e

            # A software-anchor (insecure) device has no SIE enrollment: the platform lists the ECM like the
            # other files instead (staging SIM-AP- test devices only; production never does). Apply it only
            # when the platform reports this instance as insecure and the file matches the manifest digest.
            # The gate is the delivery path the manifest selected, not whether ECM data arrived: an entry
            # that offers cipher_ecm_uri or ecm_uri never falls back to a listed file, even if that load failed.
            if "cipher_ecm_uri" not in entry and not entry.get("ecm_uri"):
                listed = self._listed_ecm(arts)
                if listed is not None:
                    path = self._use_listed_ecm(mid, kind, listed, arts[listed], downloaded.get(listed),
                                                strict_sie, build_insecure)
                    if path:
                        local_paths["ecm_path"] = path

            # ✅ register model runtime
            local_paths["model_path"] = str(model_dir)
            local_paths["kind"] = kind
            if entry.get("config"):
                cfg = dict(entry["config"] or {})
            else:
                cfg = {}

            guard_cfg = cfg.get("output_guardrails")
            if guard_cfg is None:
                cfg["output_guardrails"] = {
                    **DEFAULT_OUTPUT_GUARDRAILS,
                    "categories": list(DEFAULT_OUTPUT_GUARDRAILS.get("categories", [])),
                }
            else:
                merged = {**DEFAULT_OUTPUT_GUARDRAILS, **{k: v for k, v in guard_cfg.items() if v is not None}}
                cats = merged.get("categories") or []
                merged["categories"] = [str(c).lower() for c in cats if str(c).strip()]
                cfg["output_guardrails"] = merged

            local_paths["config"] = cfg
            if entry.get("ephaptic"):
                local_paths["ephaptic"] = entry["ephaptic"]
            local_paths["model_id"] = entry.get("id") or mid
            local_paths["_ecm_cache_name"] = f"{mid}.ecm"
            local_paths["_ecm_required"] = strict_sie
            local_paths["_adapt_state"] = self._load_adapt_state(kind)
            gguf_path = self._find_gguf_path(local_paths)
            if gguf_path:
                local_paths["gguf_path"] = gguf_path
            runtimes[kind] = local_paths

            logger.debug("[SDK] ✅ Prepared %s model %s with %d artifacts", kind, mid, len(local_paths))
            logger.info(
                "[SDK] Prepared runtime for kind=%s model=%s in %.2fs",
                kind,
                mid,
                time.time() - model_start,
            )

        # Wire aux dependencies into TTS runtime if present
        if "tts" in runtimes:
            tts_rt = runtimes["tts"]
            # link vocoder model path if present
            if "vocoder" in runtimes and "vocoder_path" not in tts_rt:
                tts_rt["vocoder_path"] = runtimes["vocoder"].get("model_path")
            # speaker embeddings: from config uri or from a speaker model artifact
            cfg = tts_rt.get("config") or {}
            speaker_uri = cfg.get("speaker_embeddings_uri") or cfg.get("speaker_embeddings_url")
            if speaker_uri:
                try:
                    dst = pathlib.Path(tts_rt["model_path"]) / "speaker_embeddings.pt"
                    if not dst.exists():
                        self._download(speaker_uri, dst)
                    tts_rt["speaker_embeddings_path"] = str(dst)
                except Exception as exc:
                    logger.debug("[SDK][TTS] optional speaker embeddings unavailable: %s", exc)
            if "speaker" in runtimes and "speaker_embeddings_path" not in tts_rt:
                speaker_dir = pathlib.Path(runtimes["speaker"]["model_path"])
                # best-effort find embeddings file
                for cand in ("speaker_embeddings.pt", "speaker_embeddings.npy"):
                    match = speaker_dir / cand
                    if match.exists():
                        tts_rt["speaker_embeddings_path"] = str(match)
                        break

        return runtimes


    def run(self, input_data: Any, model_kind: str, raw_detections: bool = False) -> Any:
        """
        Secure inference entrypoint.
        Loads the model runtime (with ephaptic coupling applied if present)
        and dispatches to the correct inference path for the given model_kind.
        """
        # Enforce basic attestation/session posture: agent must be enabled, personalized, and not revoked.
        status_doc = self.get_status()
        # Cache status for _apply_policies() reuse during this run. Must be cleared
        # on every exit path (including exceptions) so the next call sees fresh
        # governance state — otherwise a stale "enabled" cache could mask a
        # revocation that landed between calls.
        self._run_status_cache = status_doc
        try:
            state = status_doc.get("state") or {}
            status_val = (status_doc.get("status") or "").lower()
            if status_val == "revoked" or state.get("revoked"):
                raise RuntimeError("Agent revoked; inference blocked")
            if status_val != "enabled":
                raise RuntimeError(f"Agent status is '{status_val or 'unknown'}'; inference blocked")
            if not state.get("personalized"):
                raise RuntimeError("Agent not personalized; inference blocked")
            attestation_digest = (status_doc.get("certificate") or {}).get("attestation_digest")
            self._attestation_digest = attestation_digest
            # Per-agent token cap if provided
            policy = status_doc.get("policy") or {}
            try:
                cap = int(policy.get("max_tokens_per_request") or DEFAULT_MAX_TOKEN_LENGTH)
                if cap > 0:
                    self._max_tokens_cap = max(128, min(cap, DEFAULT_MAX_TOKEN_LENGTH * 4))
            except Exception:
                self._max_tokens_cap = DEFAULT_MAX_TOKEN_LENGTH
            # Agent-level schema for structured outputs
            schema = policy.get("output_schema")
            if isinstance(schema, dict):
                self._output_schema = schema
            self._minimal_logging = bool(policy.get("minimal_logging"))

            runtimes = self._ensure_runtime()
            kind = (model_kind or "").strip().lower()

            if kind not in runtimes:
                raise RuntimeError(
                    f"No runtime prepared for kind '{kind}'. Available kinds: {list(runtimes.keys())}"
                )

            # Per-model selective inference: if the operator has disabled or
            # revoked this specific model via the AOC portal, reject the call
            # even though the agent itself is enabled. Status is delivered in
            # status_doc.agent.models[].status (kind-matched). Older platforms
            # that don't enrich the field fall through to existing behavior.
            for _m in (status_doc.get("agent") or {}).get("models") or []:
                if not isinstance(_m, dict):
                    continue
                _m_kind = (_m.get("kind") or (_m.get("config") or {}).get("type") or "").lower()
                if _m_kind != kind:
                    continue
                _m_status = (_m.get("status") or "").lower()
                if _m_status == "revoked":
                    raise RuntimeError(f"Model kind '{kind}' revoked; inference blocked")
                if _m_status == "disabled":
                    raise RuntimeError(f"Model kind '{kind}' disabled; inference blocked")
                break

            rt = runtimes[kind]
            _validate_io(kind, "input", input_data, max_bytes=DEFAULT_MAX_INPUT_BYTES, av_scanner=self._av_scanner)

            token_count = None
            start = time.time()

            if kind == "language":
                result, token_count = self._run_language(rt, input_data)
            elif kind == "vision":
                mode = (rt.get("config") or {}).get("mode", "").lower()
                if mode == "image_gen":
                    result = self._run_vision_generate(rt, input_data)
                else:
                    result = self._run_vision(rt, input_data, raw_detections=raw_detections)
            elif kind == "world":
                result = self._run_world(rt, input_data)
            elif kind == "tts":
                result = self._run_tts(rt, input_data)
            elif kind == "stt":
                result = self._run_stt(rt, input_data)
            elif kind == "embedding":
                result = self._run_embedding(rt, input_data)
            elif kind == "multimodal":
                mode = (rt.get("config") or {}).get("mode", "").lower()
                if mode == "generate":
                    result = self._run_multimodal_generate(rt, input_data)
                else:
                    result = self._run_multimodal(rt, input_data)
            elif kind == "audio":
                task = (rt.get("config") or {}).get("task", "").lower()
                if task == "music_gen":
                    result = self._run_audio_musicgen(rt, input_data)
                else:
                    result = self._run_audio(rt, input_data)
            elif kind == "tabular":
                result = self._run_tabular(rt, input_data)
            elif kind == "timeseries":
                result = self._run_timeseries(rt, input_data)
            elif kind == "vocoder":
                # Vocoder is primarily used as aux for TTS; direct run returns its model path.
                result = rt.get("model_path")
            elif kind == "rl":
                result =  self._run_rl(rt, input_data)
            else:
                raise ValueError(f"Unsupported model_kind: {model_kind}")

            latency_ms = int((time.time() - start) * 1000)

            feedback = {"latency_ms": latency_ms}
            if token_count is not None:
                feedback["token_count"] = token_count
            self._update_adaptation(kind, rt, feedback)
            _validate_io(kind, "output", result, max_bytes=DEFAULT_MAX_INPUT_BYTES, av_scanner=None)
            # Schema validation for structured outputs if provided at agent level
            _validate_schema(result, self._output_schema)

            # Quick Telemetry (TODO: add latency or result size in telemetry so /stats/summary could later show average latency, tokens/sec,)
            geo_lat, geo_lon = self._extract_geo(input_data)
            if (geo_lat is None or geo_lon is None) and self._geo:
                geo_lat, geo_lon = self._geo

            try:
                payload = {
                    "event": "inference",
                    "agent_id": self.agent_id,
                    "latency_ms": latency_ms,
                    "model_kind": kind,
                    "attestation_digest": attestation_digest,
                }
                if not self._minimal_logging and token_count is not None:
                    payload["token_count"] = token_count
                if not self._minimal_logging and geo_lat is not None and geo_lon is not None:
                    payload["latitude"] = geo_lat
                    payload["longitude"] = geo_lon
                if RESIDENCY_TAG:
                    payload["residency_tag"] = RESIDENCY_TAG
                _headers = self._headers()
                _base, _ssl = self.api_base, self.verify_ssl
                def _send_telemetry():
                    try:
                        request("POST", _base, "/telemetry", headers=_headers,
                                json_body=payload, verify_ssl=_ssl)
                    except Exception as e:
                        logger.warning("⚠️ Telemetry logging failed: %s", e)
                threading.Thread(target=_send_telemetry, daemon=True).start()
            except Exception as e:
                logger.warning("⚠️ Telemetry logging failed: %s", e)

            # Audit: record policy outcome with attestation reference
            _record_policy_audit(
                request,
                self.api_base,
                self._headers(),
                self.verify_ssl,
                agent_id=self.agent_id,
                model_kind=kind,
                decision="ok",
                attestation_digest=attestation_digest,
                applied=None,
            )

            # return reference request response
            return result
        finally:
            self._run_status_cache = None

    def _mcp_server(self):
        srv = getattr(self, "_mcp_tool_server", None)
        if srv is None:
            from .mcp import MCPToolServer
            srv = MCPToolServer(self)
            self._mcp_tool_server = srv
        return srv

    def list_tools(self):
        """MCP ``tools/list``: this agent's ``model_kind``s as callable tool
        descriptors (``{name, description, inputSchema}``). See ``ephapsys.mcp``."""
        return self._mcp_server().list_tools()

    def run_tool(self, name: str, args: Optional[Dict[str, Any]] = None) -> Any:
        """MCP ``tools/call``: run a tool by name. Dispatches through ``run()``,
        so the fail-closed governance preflight (kill-switch) applies."""
        return self._mcp_server().run_tool(name, args)

    def serve_mcp(self, host: str = "0.0.0.0", port: int = 8081) -> None:
        """Serve this agent's tools over MCP HTTP/JSON-RPC.
        See ``ephapsys.mcp.MCPToolServer``."""
        return self._mcp_server().serve_mcp(host, port)

    def run_stream(self, input_data: Any, model_kind: str = "language"):
        """
        Streaming inference entrypoint (issue #3). Yields decoded text chunks as
        they are generated. Currently supported for `model_kind="language"`.

        Runs the same fail-closed governance preflight as run() (agent must be
        enabled, personalized, not revoked; per-model status honored; input
        policies enforced), then streams tokens via TextIteratorStreamer. Output
        policies/guardrails are applied to the full text once the stream ends —
        see _run_language_stream for the governance caveat.

        Usage:
            for chunk in agent.run_stream("Tell me a story", model_kind="language"):
                print(chunk, end="", flush=True)
        """
        kind = (model_kind or "").strip().lower()
        if kind != "language":
            raise ValueError(f"run_stream only supports model_kind='language', got '{model_kind}'")

        status_doc = self.get_status()
        self._run_status_cache = status_doc
        try:
            state = status_doc.get("state") or {}
            status_val = (status_doc.get("status") or "").lower()
            if status_val == "revoked" or state.get("revoked"):
                raise RuntimeError("Agent revoked; inference blocked")
            if status_val != "enabled":
                raise RuntimeError(f"Agent status is '{status_val or 'unknown'}'; inference blocked")
            if not state.get("personalized"):
                raise RuntimeError("Agent not personalized; inference blocked")

            attestation_digest = (status_doc.get("certificate") or {}).get("attestation_digest")
            self._attestation_digest = attestation_digest

            policy = status_doc.get("policy") or {}
            try:
                cap = int(policy.get("max_tokens_per_request") or DEFAULT_MAX_TOKEN_LENGTH)
                if cap > 0:
                    self._max_tokens_cap = max(128, min(cap, DEFAULT_MAX_TOKEN_LENGTH * 4))
            except Exception:
                self._max_tokens_cap = DEFAULT_MAX_TOKEN_LENGTH
            self._minimal_logging = bool(policy.get("minimal_logging"))

            runtimes = self._ensure_runtime()
            if kind not in runtimes:
                raise RuntimeError(
                    f"No runtime prepared for kind '{kind}'. Available kinds: {list(runtimes.keys())}"
                )

            # Per-model selective inference (same as run()).
            for _m in (status_doc.get("agent") or {}).get("models") or []:
                if not isinstance(_m, dict):
                    continue
                _m_kind = (_m.get("kind") or (_m.get("config") or {}).get("type") or "").lower()
                if _m_kind != kind:
                    continue
                _m_status = (_m.get("status") or "").lower()
                if _m_status == "revoked":
                    raise RuntimeError(f"Model kind '{kind}' revoked; inference blocked")
                if _m_status == "disabled":
                    raise RuntimeError(f"Model kind '{kind}' disabled; inference blocked")
                break

            rt = runtimes[kind]
            _validate_io(kind, "input", input_data, max_bytes=DEFAULT_MAX_INPUT_BYTES, av_scanner=self._av_scanner)

            start = time.time()
            token_count = 0
            for chunk in self._run_language_stream(rt, input_data):
                token_count += 1
                yield chunk
            latency_ms = int((time.time() - start) * 1000)

            try:
                payload = {
                    "event": "inference",
                    "agent_id": self.agent_id,
                    "latency_ms": latency_ms,
                    "model_kind": kind,
                    "attestation_digest": attestation_digest,
                    "streamed": True,
                }
                if not self._minimal_logging:
                    payload["chunk_count"] = token_count
                if RESIDENCY_TAG:
                    payload["residency_tag"] = RESIDENCY_TAG
                _headers = self._headers()
                _base, _ssl = self.api_base, self.verify_ssl

                def _send_telemetry():
                    try:
                        request("POST", _base, "/telemetry", headers=_headers,
                                json_body=payload, verify_ssl=_ssl)
                    except Exception as e:
                        logger.warning("⚠️ Telemetry logging failed: %s", e)
                threading.Thread(target=_send_telemetry, daemon=True).start()
            except Exception as e:
                logger.warning("⚠️ Telemetry logging failed: %s", e)
        finally:
            self._run_status_cache = None


    # ---------------------- Kind-specific helpers ----------------------

    def _device(self):
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _normalize_model_dtype(self, model: Any):
        try:
            import torch
        except Exception:
            return model

        device = self._device()
        model = model.to(device)
        if device != "cuda":
            return model

        floating_dtypes = []
        for tensor in list(model.parameters()) + list(model.buffers()):
            if getattr(tensor, "is_floating_point", lambda: False)():
                floating_dtypes.append(tensor.dtype)

        if not floating_dtypes:
            return model

        if any(dtype == torch.bfloat16 for dtype in floating_dtypes):
            target_dtype = torch.bfloat16
        elif any(dtype == torch.float16 for dtype in floating_dtypes):
            target_dtype = torch.float16
        else:
            target_dtype = torch.float32

        return model.to(device=device, dtype=target_dtype)

    def _extract_geo(self, input_data: Any) -> Tuple[Optional[float], Optional[float]]:
        lat = lon = None
        try:
            if isinstance(input_data, dict):
                geo = None
                if "geo" in input_data and isinstance(input_data["geo"], dict):
                    geo = input_data["geo"]
                elif "location" in input_data and isinstance(input_data["location"], dict):
                    geo = input_data["location"]
                if geo:
                    lat = geo.get("lat") or geo.get("latitude")
                    lon = geo.get("lon") or geo.get("lng") or geo.get("longitude")
                else:
                    lat = input_data.get("latitude")
                    lon = input_data.get("longitude") or input_data.get("lng")
            if lat is not None and lon is not None:
                return float(lat), float(lon)
        except Exception:
            pass
        return None, None

    def _resolve_ecm_target(self, model: Any, target_path: Optional[str]):
        if target_path:
            node = model
            for attr in str(target_path).split("."):
                node = getattr(node, attr, None)
                if node is None:
                    break
            if node is not None:
                return node

        for attr in ("transformer", "encoder", "generator", "model", "backbone"):
            node = getattr(model, attr, None)
            if node is not None:
                return node
        return model

    # Minimum fraction of the model's (non-ECM) parameter values, counted by numel(),
    # that must be restored from the checkpoint. Below this the model would run on
    # mostly random weights.
    _MIN_STATE_DICT_COVERAGE = 0.5

    @staticmethod
    def _check_state_dict_coverage(
        model: Any, missing_keys: List[str], unexpected_keys: List[str], source: str
    ) -> None:
        """Fail if loading restored too few of the model's weights.

        Coverage is measured in parameter values (numel), not tensor count, so a few
        small tensors cannot hide a missing large matrix. Shared/tied parameters are
        counted once and treated as loaded if any of their names was loaded. ECM
        parameters (lambda_ecm) are installed before loading and may legitimately be
        absent from the checkpoint, so they are not counted.
        """
        def _is_ecm(name: str) -> bool:
            return name.rsplit(".", 1)[-1] == "lambda_ecm"

        missing_names = set(missing_keys)
        params: Dict[int, Tuple[int, List[str]]] = {}
        for name, param in model.named_parameters(remove_duplicate=False):
            if _is_ecm(name):
                continue
            entry = params.setdefault(id(param), (int(param.numel()), []))
            entry[1].append(name)

        total = sum(numel for numel, _ in params.values())
        missing = [(numel, names[0]) for numel, names in params.values()
                   if all(n in missing_names for n in names)]
        loaded = total - sum(numel for numel, _ in missing)
        missing_examples = sorted(name for _, name in missing)[:3]
        if total:
            coverage = loaded / total
            if loaded == 0 or coverage < TrustedAgent._MIN_STATE_DICT_COVERAGE:
                raise RuntimeError(
                    f"[SDK][Language] Weights under {source} do not match the model: only "
                    f"{loaded}/{total} parameter values loaded ({len(params) - len(missing)}/{len(params)} "
                    f"tensors; {len(unexpected_keys)} unexpected checkpoint keys, e.g. "
                    f"{list(unexpected_keys)[:3]}; missing e.g. {missing_examples}). "
                    "Refusing to run with randomly initialised weights."
                )
        if missing:
            logger.warning(
                "[SDK][Language] Partial weight load from %s: %d/%d parameter values loaded, "
                "%d tensors missing, %d unexpected keys",
                source, loaded, total, len(missing), len(unexpected_keys),
            )
            logger.debug("[SDK][Language] Missing parameters after load: %s", sorted(name for _, name in missing))
        elif unexpected_keys:
            logger.debug("[SDK][Language] Unexpected keys after load: %s", unexpected_keys)

    def _load_model_state_dict(self, model_dir: str) -> Optional[Dict[str, Any]]:
        path = pathlib.Path(model_dir)
        try:
            import torch
        except ImportError:
            logger.warning("[SDK][Language] torch not available; cannot load model state dict")
            return None

        try:
            from safetensors.torch import load_file as load_safetensors
        except ImportError:
            load_safetensors = None

        def _load_safetensors(path_like: pathlib.Path) -> Optional[Dict[str, Any]]:
            if load_safetensors is None:
                logger.warning(
                    "[SDK][Language] safetensors not installed; cannot load %s", path_like
                )
                return None
            try:
                return load_safetensors(str(path_like))
            except Exception as exc:
                logger.warning("[SDK][Language] Failed to load %s: %s", path_like, exc)
                return None

        single_safe = path / "model.safetensors"
        if single_safe.exists():
            # model.safetensors is the canonical weight file. If it is present but
            # unreadable (corrupt or truncated download), do not fall back to other
            # weight files in the folder: they may be a different checkpoint (e.g. the
            # base model a modulated model was derived from).
            state = _load_safetensors(single_safe)
            if not state:
                raise RuntimeError(
                    f"[SDK][Language] {single_safe} exists but could not be loaded; "
                    "refusing to fall back to other weight files (corrupt or truncated download?)"
                )
            return state

        index_path = path / "model.safetensors.index.json"
        if index_path.exists():
            # Without model.safetensors, a sharded index is authoritative in the same way:
            # an unreadable index or a missing/unreadable shard is an error, not a reason
            # to pick up some other weight file from the folder.
            if load_safetensors is None:
                raise RuntimeError(
                    f"[SDK][Language] safetensors not installed; cannot read sharded weights {index_path}"
                )
            try:
                weight_map = json.loads(index_path.read_text()).get("weight_map")
            except Exception as exc:
                raise RuntimeError(f"[SDK][Language] Cannot read {index_path}: {exc}") from exc
            if not isinstance(weight_map, dict) or not weight_map:
                raise RuntimeError(f"[SDK][Language] {index_path} has no weight_map entries")
            state: Dict[str, Any] = {}
            for shard in sorted(set(weight_map.values())):
                shard_path = path / str(shard)
                shard_state = _load_safetensors(shard_path) if shard_path.exists() else None
                if not shard_state:
                    raise RuntimeError(
                        f"[SDK][Language] Shard {shard_path} listed in {index_path} is missing or "
                        "could not be loaded; refusing to fall back to other weight files"
                    )
                state.update(shard_state)
            return state

        bin_candidates = [
            path / "pytorch_model.bin",
            path / "model.bin",
        ]
        for cand in bin_candidates:
            if cand.exists():
                try:
                    return torch.load(str(cand), map_location="cpu")
                except Exception as exc:
                    logger.warning("[SDK][Language] Failed to load %s: %s", cand, exc)
                    break

        if load_safetensors:
            for cand in sorted(path.glob("*.safetensors")):
                state = _load_safetensors(cand)
                if state:
                    return state

        for cand in sorted(path.glob("*.bin")):
            try:
                return torch.load(str(cand), map_location="cpu")
            except Exception:
                continue

        return None

    def _find_gguf_path(self, runtime: Dict[str, Any]) -> Optional[str]:
        explicit = runtime.get("gguf_path")
        if isinstance(explicit, str) and explicit and os.path.exists(explicit):
            return explicit

        model_path = runtime.get("model_path")
        if not model_path:
            return None
        path = pathlib.Path(model_path)

        # Prefer canonical single-model filename when present.
        preferred = path / "model.gguf"
        if preferred.exists():
            return str(preferred)

        candidates = sorted(path.glob("*.gguf"))
        if candidates:
            return str(candidates[0])
        return None

    def _run_language_gguf(self, runtime: Dict[str, Any], prompt: str) -> tuple[str, int]:
        gguf_path = self._find_gguf_path(runtime)
        if not gguf_path:
            raise RuntimeError("GGUF runtime selected but no .gguf artifact was found")

        # Prefer Python binding if installed.
        try:
            from llama_cpp import Llama  # type: ignore

            n_ctx = int((runtime.get("config") or {}).get("n_ctx", os.getenv("AOC_GGUF_CTX", "2048")))
            max_tokens = int((runtime.get("config") or {}).get("max_new_tokens", os.getenv("AOC_GGUF_MAX_NEW_TOKENS", "256")))
            llm = Llama(model_path=gguf_path, n_ctx=n_ctx, verbose=False)
            out = llm(
                str(prompt),
                max_tokens=max_tokens,
                temperature=float((runtime.get("config") or {}).get("temperature", 0.7)),
            )
            text = ((out or {}).get("choices") or [{}])[0].get("text", "") if isinstance(out, dict) else ""
            token_count = int(((out or {}).get("usage") or {}).get("completion_tokens") or 0) if isinstance(out, dict) else 0
            return text.strip(), token_count
        except ImportError:
            pass
        except Exception as exc:
            raise RuntimeError(f"llama_cpp Python runtime failed: {exc}") from exc

        # Fallback to llama.cpp CLI.
        cli = os.getenv("AOC_LLAMA_CPP_CLI", "llama-cli")
        if shutil.which(cli) is None:
            raise RuntimeError(
                "GGUF runtime requires llama.cpp. Install `llama-cpp-python` or make "
                "`llama-cli` available (override with AOC_LLAMA_CPP_CLI)."
            )
        max_tokens = int((runtime.get("config") or {}).get("max_new_tokens", os.getenv("AOC_GGUF_MAX_NEW_TOKENS", "256")))
        n_ctx = int((runtime.get("config") or {}).get("n_ctx", os.getenv("AOC_GGUF_CTX", "2048")))
        cmd = [
            cli,
            "-m", gguf_path,
            "-p", str(prompt),
            "-n", str(max_tokens),
            "-c", str(n_ctx),
            "--no-display-prompt",
        ]
        try:
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            text = (proc.stdout or "").strip()
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            raise RuntimeError(f"llama.cpp CLI failed: {detail or exc}") from exc
        token_count = max(0, len(text.split()))
        return text, token_count

    def _apply_ecm_if_available(self, model: Any, runtime: Dict[str, Any], install_only: bool = False) -> None:
        kind = runtime.get("kind") or "unknown"

        def _soft_fail(msg: str, *args) -> None:
            # Native pinned (PKCS#11) runtimes require the governed ECM: never run without it.
            if runtime.get("_ecm_required"):
                raise SecureInferenceError(msg % args if args else msg)
            logger.warning(msg, *args)
        eph_cfg = runtime.get("ephaptic") or {}
        cfg = runtime.get("config") or {}
        if not eph_cfg and isinstance(cfg, dict):
            eph_cfg = cfg.get("ephaptic") or {}
        if not eph_cfg:
            eph_cfg = {}

        try:
            import torch
        except ImportError:
            _soft_fail("[SDK][ECM] Torch not available; skipping ECM injection")
            return

        adapt_state = runtime.get("_adapt_state")
        if not isinstance(adapt_state, dict):
            adapt_state = {"lambda_scale": 1.0}
            runtime["_adapt_state"] = adapt_state

        variant = str(eph_cfg.get("variant") or "multiplicative").lower()
        phi = str(eph_cfg.get("phi") or "gelu")
        ecm_init = str(eph_cfg.get("ecm_init") or "identity")

        try:
            epsilon = float(eph_cfg.get("epsilon") if eph_cfg.get("epsilon") is not None else 1.0)
        except Exception:
            epsilon = 1.0
        try:
            lambda0 = float(eph_cfg.get("lambda0") if eph_cfg.get("lambda0") is not None else 0.01)
        except Exception:
            lambda0 = 0.01

        target = self._resolve_ecm_target(model, eph_cfg.get("target") or eph_cfg.get("module"))
        if target is None:
            _soft_fail("[SDK][ECM] Unable to resolve ECM target; skipping injection")
            return

        if not getattr(target, "_ephaptic_hook_installed", False):
            hidden_dim = eph_cfg.get("hidden_dim")
            try:
                from .ecm import inject_ecm
                inject_ecm(
                    target,
                    epsilon=epsilon,
                    lambda_init_mag=lambda0,
                    phi=phi,
                    ecm_init=ecm_init,
                    variant=variant,
                    hidden_dim=int(hidden_dim) if hidden_dim is not None else None,
                )
                target._ephaptic_hook_installed = True
            except Exception as e:
                _soft_fail("[SDK][ECM] ECM hook injection failed: %s", e)
                return

        if install_only:
            return

        ecm_tensor = None
        try:
            if runtime.get("ecm_bytes"):
                raw = runtime["ecm_bytes"]
                if isinstance(raw, memoryview):
                    raw = raw.tobytes()
                buffer = io.BytesIO(raw if isinstance(raw, (bytes, bytearray)) else bytes(raw))
                ecm_tensor = torch.load(buffer, map_location=self._device())
            elif runtime.get("ecm_path") and os.path.exists(runtime["ecm_path"]):
                ecm_tensor = torch.load(runtime["ecm_path"], map_location=self._device())
        except Exception as e:
            _soft_fail("[SDK][ECM] Failed to load ECM tensor: %s", e)
            return

        if ecm_tensor is None:
            if runtime.get("_ecm_required"):
                raise SecureInferenceError("[SDK][ECM] Governed ECM required but no ECM tensor is available")
            logger.debug("[SDK][ECM] No ECM tensor available; skipping parameter load")
            return

        Lambda_param = getattr(target, "lambda_ecm", None)
        if Lambda_param is None:
            _soft_fail("[SDK][ECM] lambda_ecm parameter missing after injection")
            return

        if not torch.is_tensor(ecm_tensor):
            _soft_fail("[SDK][ECM] ECM payload is %s, not a tensor", type(ecm_tensor).__name__)
            return
        if ecm_tensor.numel() != Lambda_param.numel():
            _soft_fail(
                "[SDK][ECM] ECM tensor shape %s does not fit this model (expects %s); "
                "the ECM was built for a different hidden size, re-publish the model",
                tuple(ecm_tensor.shape), tuple(Lambda_param.shape),
            )
            return

        try:
            shaped = ecm_tensor.to(Lambda_param.device, dtype=Lambda_param.dtype)
            if shaped.shape != Lambda_param.shape:
                shaped = shaped.reshape(Lambda_param.shape)
            scale = float(adapt_state.get("lambda_scale", 1.0))
            if scale != 1.0:
                shaped = shaped * scale
            with torch.no_grad():
                Lambda_param.copy_(shaped)
            logger.debug("[SDK][ECM] Applied ECM tensor shape=%s variant=%s epsilon=%.4f", tuple(shaped.shape), variant, epsilon)
        except Exception as e:
            _soft_fail("[SDK][ECM] Failed to apply ECM tensor: %s", e)
            return

        try:
            state = runtime.get("_adapt_state") or {}
            if state.get("pending_digest"):
                digest = self._persist_adapted_ecm(kind, runtime, shaped)
                if digest:
                    state["last_digest"] = digest
                    state["pending_digest"] = False
                    self._save_adapt_state(kind, state)
                    self._report_adaptation(kind, runtime, digest)
        except Exception as exc:
            logger.debug("[SDK][Adapt] Post-apply persist skipped: %s", exc)

    def _update_adaptation(self, kind: str, runtime: Dict[str, Any], feedback: Dict[str, Any]) -> None:
        eph = runtime.get("ephaptic") or {}
        adapt_cfg = eph.get("adaptability")
        if not adapt_cfg:
            return
        if adapt_cfg is True:
            adapt_cfg = {}

        latency_ms = feedback.get("latency_ms")
        token_count = feedback.get("token_count")
        state = runtime.get("_adapt_state")
        if not isinstance(state, dict):
            state = self._load_adapt_state(kind)
            runtime["_adapt_state"] = state

        target_latency = float(adapt_cfg.get("target_latency_ms", 600.0))
        epsilon_lr = float(adapt_cfg.get("epsilon_lr", 0.05))
        epsilon_min = float(adapt_cfg.get("epsilon_min", 0.05))
        epsilon_max = float(adapt_cfg.get("epsilon_max", 3.0))
        lambda_lr = float(adapt_cfg.get("lambda_lr", 0.02))
        lambda_min = float(adapt_cfg.get("lambda_min", 0.25))
        lambda_max = float(adapt_cfg.get("lambda_max", 4.0))

        epsilon = float(state.get("epsilon", eph.get("epsilon", 1.0) or 1.0))
        lambda_scale = float(state.get("lambda_scale", 1.0))
        prev_epsilon = epsilon
        prev_lambda = lambda_scale

        if latency_ms is not None:
            error = (latency_ms - target_latency) / max(target_latency, 1.0)
            epsilon *= (1.0 - epsilon_lr * error)
            lambda_scale *= (1.0 - lambda_lr * error)

        if token_count is not None:
            target_tokens = float(adapt_cfg.get("target_tokens", 256))
            token_error = (token_count - target_tokens) / max(target_tokens, 1.0)
            epsilon *= (1.0 + epsilon_lr * 0.5 * token_error)

        epsilon = max(min(epsilon, epsilon_max), epsilon_min)
        lambda_scale = max(min(lambda_scale, lambda_max), lambda_min)

        changed = (abs(epsilon - prev_epsilon) > 1e-6) or (abs(lambda_scale - prev_lambda) > 1e-6)

        eph["epsilon"] = epsilon
        state["epsilon"] = epsilon
        state["lambda_scale"] = lambda_scale
        state["updated_at"] = int(time.time())

        if adapt_cfg:
            state["adapt_config"] = adapt_cfg

        if changed:
            state["pending_digest"] = True
            self._save_adapt_state(kind, state)

    def _persist_adapted_ecm(self, kind: str, runtime: Dict[str, Any], tensor: Any) -> Optional[str]:
        try:
            import torch
        except ImportError:
            logger.debug("[SDK][Adapt] Torch unavailable; cannot persist adapted ECM.")
            return None

        try:
            cpu_tensor = tensor.detach().to("cpu")
        except Exception as exc:
            logger.debug("[SDK][Adapt] Failed to detach tensor for %s: %s", kind, exc)
            return None

        buf = io.BytesIO()
        try:
            torch.save(cpu_tensor, buf)
        except Exception as exc:
            logger.warning("[SDK][Adapt] Failed to serialize adapted ECM for %s: %s", kind, exc)
            return None

        plaintext = buf.getvalue()
        digest = "sha256:" + hashlib.sha256(plaintext).hexdigest()

        cache_name = runtime.get("_ecm_cache_name") or f"{runtime.get('model_id','ecm')}.ecm"
        model_dir = pathlib.Path(runtime.get("model_path") or ".")

        if runtime.get("ecm_path"):
            try:
                with open(runtime["ecm_path"], "wb") as f:
                    f.write(plaintext)
            except Exception as exc:
                logger.warning("[SDK][Adapt] Failed to write plaintext ECM for %s: %s", kind, exc)
        else:
            try:
                storage.write_encrypted(str(model_dir), cache_name, plaintext)
            except Exception as exc:
                logger.warning("[SDK][Adapt] Failed to encrypt adapted ECM for %s: %s", kind, exc)

        runtime["ecm_bytes"] = plaintext
        return digest

    def _report_adaptation(self, kind: str, runtime: Dict[str, Any], digest: str) -> None:
        state = runtime.get("_adapt_state") or {}
        payload = {
            "event": "adaptation",
            "agent_id": self.agent_id,
            "model_kind": kind,
            "digest": digest,
            "epsilon": state.get("epsilon"),
            "lambda_scale": state.get("lambda_scale"),
            "updated_at": state.get("updated_at"),
        }
        try:
            request("POST", self.api_base, "/telemetry", headers=self._headers(), json_body=payload, verify_ssl=self.verify_ssl)
        except Exception as exc:
            logger.debug("[SDK][Adapt] Telemetry send failed: %s", exc)
        runtime["_adapt_state"] = state

    def _ensure_language_model_loaded(self, runtime: Dict[str, Any]):
        """Load + cache the causal/seq2seq LM and tokenizer on the runtime dict.

        Shared by _run_language (sync) and _run_language_stream (streaming) so
        the model is loaded once and ECM hooks are installed identically on both
        paths. Returns (tok, cfg, model, model_cls, is_causal).
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Language runtime missing model_path")
        try:
            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
                AutoModelForSeq2SeqLM,
                AutoConfig,
            )
        except ImportError:
            raise RuntimeError("Transformers not installed. `pip install transformers`")

        tok = runtime.get("_language_tokenizer")
        cfg = runtime.get("_language_config")
        model = runtime.get("_language_model")
        model_cls = runtime.get("_language_model_cls")

        if tok is None or cfg is None or model is None or model_cls is None:
            logger.debug("[SDK][Language] Loading model from %s", model_path)

            with self._suppress_transformers_warnings():
                tok = AutoTokenizer.from_pretrained(model_path)
                cfg = AutoConfig.from_pretrained(model_path)
            logger.debug("[SDK][Language] Detected model_type=%s", cfg.model_type)

            # Some checkpoints (e.g., Gemma3) strongly recommend eager attention
            model_id = (runtime.get("id") or runtime.get("model_id") or "").lower()
            eager_models = (cfg.model_type or "").lower() in {"gemma", "gemma2", "gemma3"}
            eager_models = eager_models or ("gemma" in cfg.__class__.__name__.lower())
            eager_models = eager_models or ("gemma" in model_id)
            if eager_models and hasattr(cfg, "attn_implementation"):
                attn_impl = getattr(cfg, "attn_implementation", None)
                if not attn_impl or str(attn_impl).lower() == "sdpa":
                    setattr(cfg, "attn_implementation", "eager")
                    logger.debug("[SDK][Language] Forcing attn_implementation='eager' for %s", cfg.model_type)

            if cfg.model_type in ("t5", "mt5", "bart", "mbart", "pegasus", "prophetnet", "marian"):
                logger.debug("[SDK][Language] → Using AutoModelForSeq2SeqLM")
                model_cls = AutoModelForSeq2SeqLM
            else:
                logger.debug("[SDK][Language] → Using AutoModelForCausalLM")
                model_cls = AutoModelForCausalLM

            state_dict = self._load_model_state_dict(model_path)
            can_init_from_config = True
            if getattr(cfg, "text_config", None) is not None and not hasattr(cfg, "vocab_size"):
                # Some newer multimodal/text-wrapped configs (e.g. Qwen 3.5) keep
                # text-only fields like vocab_size under text_config, which breaks
                # AutoModelForCausalLM.from_config(cfg). The local from_pretrained
                # path already handles these configs correctly.
                can_init_from_config = False

            if state_dict and can_init_from_config:
                with self._suppress_transformers_warnings():
                    model = model_cls.from_config(cfg)
                # Install ECM hooks/parameters before weights are loaded so state_dict restores λ without warnings
                self._apply_ecm_if_available(model, runtime, install_only=True)
                missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                self._check_state_dict_coverage(model, missing_keys, unexpected_keys, model_path)
                model = self._normalize_model_dtype(model)
            else:
                if state_dict and not can_init_from_config:
                    logger.debug(
                        "[SDK][Language] Config %s is not compatible with from_config; using from_pretrained fallback",
                        cfg.__class__.__name__,
                    )
                if state_dict:
                    logger.debug(
                        "[SDK][Language] Using local from_pretrained load path for %s",
                        model_path,
                    )
                else:
                    logger.warning(
                        "[SDK][Language] Could not locate state dict under %s; falling back to from_pretrained",
                        model_path,
                    )
                with self._suppress_transformers_warnings():
                    model, loading_info = model_cls.from_pretrained(
                        model_path, config=cfg, output_loading_info=True
                    )
                self._check_state_dict_coverage(
                    model,
                    (loading_info or {}).get("missing_keys") or [],
                    (loading_info or {}).get("unexpected_keys") or [],
                    model_path,
                )
                model = self._normalize_model_dtype(model)

            self._apply_ecm_if_available(model, runtime)
            model = self._normalize_model_dtype(model)
            # Inference must run in eval mode: HF models load with training=True,
            # leaving dropout active so every generate() call samples different
            # masks → non-deterministic output (and sync vs streaming diverge on
            # the same input). eval() disables dropout for reproducible decoding.
            try:
                model.eval()
            except Exception as exc:
                logger.debug("[SDK][Language] model.eval() skipped: %s", exc)
            runtime["_language_tokenizer"] = tok
            runtime["_language_config"] = cfg
            runtime["_language_model"] = model
            runtime["_language_model_cls"] = model_cls

        from transformers import AutoModelForCausalLM as _Causal
        return tok, cfg, model, model_cls, (model_cls is _Causal)

    def _prepare_language_inputs(self, runtime: Dict[str, Any], enforced_input: Any, tok):
        """Render the prompt, tokenize, and build model.generate() kwargs.

        Returns (inputs, input_tokens, generate_kwargs). Shared by the sync and
        streaming language paths so the generation parameters (including the
        max_new_tokens precedence) are identical on both.
        """
        model_cfg = runtime.get("config") or {}
        generation_cfg = model_cfg.get("generation") or {}
        use_chat_template = str(
            generation_cfg.get("chat_template", os.getenv("AOC_LANGUAGE_USE_CHAT_TEMPLATE", "1"))
        ).strip().lower() not in ("0", "false", "no", "")

        rendered_prompt = str(enforced_input)
        if use_chat_template and hasattr(tok, "apply_chat_template"):
            try:
                rendered_prompt = tok.apply_chat_template(
                    [{"role": "user", "content": str(enforced_input)}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception as exc:
                logger.debug("[SDK][Language] Chat template skipped: %s", exc)

        if tok.pad_token_id is None and tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token

        inputs = tok(rendered_prompt, return_tensors="pt").to(self._device())
        input_tokens = int(inputs["input_ids"].shape[1])

        # max_new_tokens precedence (issue #3): an explicitly configured value
        # (generation_cfg / model_cfg / AOC_MAX_NEW_TOKENS env) wins; otherwise
        # derive the output budget from the max_tokens_per_request policy
        # (self._max_tokens_cap) so the Agent Template "Max Tokens / Request"
        # field actually governs response length. Falls back to 512 (not the
        # old surprising hardcoded 96) only when no policy cap is available.
        _explicit_new = (
            generation_cfg.get("max_new_tokens")
            or model_cfg.get("max_new_tokens")
            or os.getenv("AOC_MAX_NEW_TOKENS")
        )
        if _explicit_new is not None:
            max_new_tokens = int(_explicit_new)
        elif getattr(self, "_max_tokens_cap", 0):
            max_new_tokens = int(self._max_tokens_cap)
        else:
            max_new_tokens = 512
        temperature = float(
            generation_cfg.get("temperature", model_cfg.get("temperature", os.getenv("AOC_LANGUAGE_TEMPERATURE", "0.7")))
        )
        top_p = float(generation_cfg.get("top_p", model_cfg.get("top_p", os.getenv("AOC_LANGUAGE_TOP_P", "0.9"))))
        # Decoding constraints. HF applies RepetitionPenaltyLogitsProcessor and
        # NoRepeatNGramLogitsProcessor to the PROMPT as well as the output for
        # decoder-only models, so non-neutral values penalize a chat model for
        # copying names out of its own system prompt ("Bloxtel" -> "Bloxtell")
        # and forbid repeating any prompt n-gram ("5G" -> "4/5G"). Defaults are
        # therefore neutral (1.0 / 0). Precedence is env > generation_cfg >
        # model_cfg > default -- env FIRST, unlike temperature/top_p, because the
        # manifest config is not operator-editable and the env is the only
        # deployment-level switch.
        _rp_raw, _rp_src = _resolve_decoding_setting(
            "AOC_LANGUAGE_REPETITION_PENALTY", "repetition_penalty", generation_cfg, model_cfg, 1.0
        )
        _ng_raw, _ng_src = _resolve_decoding_setting(
            "AOC_LANGUAGE_NO_REPEAT_NGRAM_SIZE", "no_repeat_ngram_size", generation_cfg, model_cfg, 0
        )
        repetition_penalty = _parse_repetition_penalty(_rp_raw)
        no_repeat_ngram_size = _parse_no_repeat_ngram_size(_ng_raw)
        if not runtime.get("_decoding_constraints_logged"):
            logger.info(
                "[SDK][Language] decoding constraints: repetition_penalty=%s (%s) no_repeat_ngram_size=%s (%s)",
                repetition_penalty, _rp_src, no_repeat_ngram_size, _ng_src,
            )
            runtime["_decoding_constraints_logged"] = True
        do_sample = str(
            generation_cfg.get("do_sample", model_cfg.get("do_sample", os.getenv("AOC_LANGUAGE_DO_SAMPLE", "1")))
        ).strip().lower() not in (
            "0",
            "false",
            "no",
            "",
        )

        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": tok.eos_token_id,
            # Always passed, even when neutral: generate() merges kwargs over the
            # checkpoint's own generation_config.json, so omitting them would let
            # a model ship its own penalties. HF skips the processors at 1.0 / 0.
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
        }
        if do_sample:
            generate_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": temperature,
                    "top_p": top_p,
                }
            )
        else:
            generate_kwargs["do_sample"] = False

        return inputs, input_tokens, generate_kwargs

    def _run_language(self, runtime: Dict[str, Any], prompt: str) -> tuple[str, int]:
        """
        Runs a language model with input/output policy enforcement baked in.
        Returns (decoded_text, token_count).
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Language runtime missing model_path")

        # --- Enforce input policies for language ---
        enforced_input, in_policies = self.enforce_policies_model_kind(prompt, "language", "input")
        if not enforced_input:
            logger.warning("⚠️ Input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]", 0

        gguf_path = self._find_gguf_path(runtime)
        if gguf_path:
            decoded, token_count = self._run_language_gguf(runtime, str(enforced_input))
            enforced_output, out_policies = self.enforce_policies_model_kind(decoded, "language", "output")
            if not enforced_output:
                logger.warning("⚠️ Output blocked by policies: %s", out_policies)
                return "[BLOCKED BY POLICIES]", token_count
            guard_output, _ = self._apply_guardrails_with_logging(runtime, enforced_output, "language")
            if guard_output is None:
                return "[BLOCKED BY GUARDRAILS]", token_count
            return guard_output, token_count

        import torch

        tok, cfg, model, model_cls, is_causal = self._ensure_language_model_loaded(runtime)
        inputs, input_tokens, generate_kwargs = self._prepare_language_inputs(runtime, enforced_input, tok)

        with torch.no_grad():
            outputs = model.generate(**inputs, **generate_kwargs)

        if is_causal:
            generated_ids = outputs[0][input_tokens:]
        else:
            generated_ids = outputs[0]
        decoded = tok.decode(generated_ids, skip_special_tokens=True).strip()
        token_count = int(generated_ids.shape[0]) if hasattr(generated_ids, "shape") else outputs.shape[1]

        logger.debug("[SDK][Language] Generated raw: %s%s",
                     decoded[:80], "..." if len(decoded) > 80 else "")

        # --- Enforce output policies for language ---
        enforced_output, out_policies = self.enforce_policies_model_kind(decoded, "language", "output")
        if not enforced_output:
            logger.warning("⚠️ Output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]", token_count

        guard_output, _ = self._apply_guardrails_with_logging(runtime, enforced_output, "language")
        if guard_output is None:
            return "[BLOCKED BY GUARDRAILS]", token_count

        if in_policies:
            logger.info("Input policies applied: %s", in_policies)
        if out_policies:
            logger.info("Output policies applied: %s", out_policies)
        return guard_output, token_count

    def _run_language_stream(self, runtime: Dict[str, Any], prompt: str):
        """
        Streaming variant of _run_language (issue #3). Yields decoded text
        chunks as the model generates, using HuggingFace TextIteratorStreamer
        with generation running on a background thread.

        Governance note: input policies are enforced before generation (same as
        the sync path). Output policies/guardrails are enforced on the *full*
        accumulated text once the stream completes — if the completed output is
        blocked, a trailing sentinel chunk is yielded. Callers that require
        pre-emptive output redaction should use the non-streaming run() path.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Language runtime missing model_path")

        enforced_input, in_policies = self.enforce_policies_model_kind(prompt, "language", "input")
        if not enforced_input:
            logger.warning("⚠️ Input blocked by policies: %s", in_policies)
            yield "[BLOCKED BY POLICIES]"
            return

        # GGUF runtimes don't expose a token streamer here; fall back to a
        # single synchronous chunk so the streaming API still works for them.
        gguf_path = self._find_gguf_path(runtime)
        if gguf_path:
            decoded, _ = self._run_language_gguf(runtime, str(enforced_input))
            enforced_output, out_policies = self.enforce_policies_model_kind(decoded, "language", "output")
            if not enforced_output:
                logger.warning("⚠️ Output blocked by policies: %s", out_policies)
                yield "[BLOCKED BY POLICIES]"
                return
            guard_output, _ = self._apply_guardrails_with_logging(runtime, enforced_output, "language")
            yield guard_output if guard_output is not None else "[BLOCKED BY GUARDRAILS]"
            return

        import threading
        try:
            from transformers import TextIteratorStreamer
        except ImportError:
            raise RuntimeError("Transformers not installed. `pip install transformers`")

        tok, cfg, model, model_cls, is_causal = self._ensure_language_model_loaded(runtime)
        inputs, input_tokens, generate_kwargs = self._prepare_language_inputs(runtime, enforced_input, tok)

        # skip_prompt only matters for causal models, where generate() returns
        # the prompt + completion; seq2seq output already excludes the prompt.
        streamer = TextIteratorStreamer(
            tok, skip_prompt=is_causal, skip_special_tokens=True
        )
        stream_kwargs = dict(generate_kwargs)
        stream_kwargs["streamer"] = streamer

        gen_error: Dict[str, Any] = {}

        def _generate():
            try:
                import torch
                with torch.no_grad():
                    model.generate(**inputs, **stream_kwargs)
            except Exception as exc:  # surface to the consumer after drain
                gen_error["exc"] = exc

        gen_thread = threading.Thread(target=_generate, daemon=True)
        gen_thread.start()

        chunks: List[str] = []
        for text in streamer:
            if not text:
                continue
            chunks.append(text)
            yield text

        gen_thread.join()
        if gen_error.get("exc") is not None:
            raise gen_error["exc"]

        # Enforce output policies + guardrails on the full accumulated text.
        full = "".join(chunks).strip()
        enforced_output, out_policies = self.enforce_policies_model_kind(full, "language", "output")
        if not enforced_output:
            logger.warning("⚠️ Streamed output blocked by policies: %s", out_policies)
            yield "\n[OUTPUT BLOCKED BY POLICIES]"
            return
        guard_output, _ = self._apply_guardrails_with_logging(runtime, enforced_output, "language")
        if guard_output is None:
            yield "\n[OUTPUT BLOCKED BY GUARDRAILS]"

    # --- Vision (image classification) ---
    def _run_vision(self, runtime: Dict[str, Any], image_input: Any, raw_detections: bool = False) -> Any:
        """
        Runs a vision model with policy enforcement.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Vision runtime missing model_path")
        # --- Enforce input policies for vision ---
        enforced_input, in_policies = self.enforce_policies_model_kind(image_input, "vision", "input")
        if not enforced_input:
            logger.warning("⚠️ Vision input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        image_input = enforced_input

        try:
            from PIL import Image
            from transformers import (
                AutoConfig,
                AutoImageProcessor,
                AutoModelForImageClassification,
                AutoModelForObjectDetection,
            )
            import torch
        except ImportError:
            raise RuntimeError("Transformers/Pillow not installed. `pip install transformers pillow`")

        if not hasattr(image_input, "convert"):
            image_input = Image.open(image_input).convert("RGB")

        processor = AutoImageProcessor.from_pretrained(model_path)
        inputs = processor(images=image_input, return_tensors="pt").to(self._device())
        config = AutoConfig.from_pretrained(model_path)

        _yolos_detections = None
        if getattr(config, "model_type", "") == "yolos":
            model = AutoModelForObjectDetection.from_pretrained(model_path)
            self._apply_ecm_if_available(model, runtime)
            model = model.to(self._device())
            with torch.no_grad():
                outputs = model(**inputs)
            target_sizes = torch.tensor([image_input.size[::-1]], device=self._device())
            detections = processor.post_process_object_detection(
                outputs,
                threshold=0.5,
                target_sizes=target_sizes,
            )[0]
            labels = []
            for label_id, score in zip(detections.get("labels", []), detections.get("scores", [])):
                label_name = model.config.id2label.get(int(label_id), str(int(label_id)))
                labels.append((float(score), label_name))
            labels.sort(reverse=True)
            if labels:
                top = []
                seen = set()
                for _, label_name in labels:
                    if label_name in seen:
                        continue
                    seen.add(label_name)
                    top.append(label_name)
                    if len(top) >= 3:
                        break
                result = ", ".join(top)
            else:
                result = "no objects detected"
            if raw_detections:
                frame_size = [image_input.size[0], image_input.size[1]]
                _yolos_detections = []
                for label_id, score, box in zip(
                    detections.get("labels", []),
                    detections.get("scores", []),
                    detections.get("boxes", []),
                ):
                    label_name = model.config.id2label.get(int(label_id), str(int(label_id)))
                    _yolos_detections.append({
                        "label": label_name,
                        "score": float(score),
                        "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                        "frame_size": frame_size,
                    })
        else:
            model = AutoModelForImageClassification.from_pretrained(model_path)
            self._apply_ecm_if_available(model, runtime)
            model = model.to(self._device())
            with torch.no_grad():
                logits = model(**inputs).logits
                probs = logits.softmax(-1)
                label_id = int(probs.argmax(-1).item())
            result = model.config.id2label.get(label_id, str(label_id))

        # --- Enforce output policies for vision ---
        enforced_output, out_policies = self.enforce_policies_model_kind(result, "vision", "output")
        if enforced_output is None:
            logger.warning("⚠️ Vision output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"

        guard_output, _ = self._apply_guardrails_with_logging(runtime, enforced_output, "vision")
        if guard_output is None:
            return "[BLOCKED BY GUARDRAILS]"

        if in_policies:
            logger.info("Vision input policies applied: %s", in_policies)
        if out_policies:
            logger.info("Vision output policies applied: %s", out_policies)

        if raw_detections and _yolos_detections is not None:
            allowed_labels = set(
                l.strip().lower() for l in guard_output.split(",")
            )
            return [d for d in _yolos_detections if d["label"].lower() in allowed_labels]

        return guard_output

    def _run_vision_generate(self, runtime: Dict[str, Any], text_prompt: str):
        """
        Text-to-image generation (Stable Diffusion-style) with policy enforcement.
        Expects config.mode == "image_gen" and SD-style artifacts under model_path.
        """
        cfg = runtime.get("config") or {}
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Vision image_gen runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(text_prompt, "vision", "input")
        if enforced_input is None:
            logger.warning("⚠️ Vision-gen input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        text_prompt = enforced_input

        try:
            from diffusers import StableDiffusionPipeline, DDIMScheduler
            import torch
        except ImportError:
            raise RuntimeError("Install diffusers/torch for image generation: `pip install diffusers torch torchvision`")

        # Validate expected components exist
        required = ["unet", "vae", "text_encoder"]
        missing = [comp for comp in required if not (pathlib.Path(model_path) / comp).exists()]
        if missing:
            raise RuntimeError(f"Image generation requires components {missing} under {model_path}")

        try:
            pipe = StableDiffusionPipeline.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self._device() == "cuda" else torch.float32,
                safety_checker=None,
                local_files_only=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to load diffusion pipeline from {model_path}: {exc}")

        try:
            self._apply_ecm_if_available(pipe, runtime)
        except Exception as exc:
            logger.debug("[SDK][ECM] Vision-gen hook skipped: %s", exc)

        pipe = pipe.to(self._device())
        sched_cfg = cfg.get("scheduler_config")
        if sched_cfg:
            try:
                pipe.scheduler = DDIMScheduler.from_pretrained(model_path, subfolder=sched_cfg)
            except Exception:
                pass

        height = int(cfg.get("height") or 512)
        width = int(cfg.get("width") or 512)
        guidance = float(cfg.get("guidance_scale") or 7.5)
        steps = int(cfg.get("num_inference_steps") or 30)

        image = pipe(str(text_prompt), height=height, width=width, guidance_scale=guidance, num_inference_steps=steps).images[0]

        enforced_output, out_policies = self.enforce_policies_model_kind(image, "vision", "output")
        if enforced_output is None:
            logger.warning("⚠️ Vision-gen output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"

        return enforced_output

    def _run_tts(self, runtime: Dict[str, Any], text: str):
        """
        Runs a TTS model with policy enforcement.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("TTS runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(text, "tts", "input")
        if enforced_input is None:
            logger.warning("⚠️ TTS input blocked by policies: %s", in_policies)
            return None
        text = enforced_input

        try:
            import numpy as np
            import torch
            from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
        except ImportError:
            raise RuntimeError("Transformers/torch not installed. `pip install transformers torch soundfile`")

        processor = runtime.get("_tts_processor")
        model = runtime.get("_tts_model")
        vocoder = runtime.get("_tts_vocoder")
        speaker_embeddings = runtime.get("_tts_speaker_embeddings")
        if processor is None or model is None:
            with self._suppress_transformers_warnings():
                processor = SpeechT5Processor.from_pretrained(model_path)
                model = SpeechT5ForTextToSpeech.from_pretrained(model_path)
            self._apply_ecm_if_available(model, runtime)
            model = model.to(self._device())
            runtime["_tts_processor"] = processor
            runtime["_tts_model"] = model
        if vocoder is None:
            vocoder = self._load_tts_vocoder(runtime.get("vocoder_path") or model_path, SpeechT5HifiGan)
            runtime["_tts_vocoder"] = vocoder
        inputs = processor(text=str(text), return_tensors="pt").to(self._device())
        # Some transformers versions require speaker_embeddings; provide a default if absent
        if speaker_embeddings is None:
            speaker_embeddings_path = runtime.get("speaker_embeddings_path")
            speaker_embeddings = self._load_speaker_embeddings(model_path, model, speaker_embeddings_path)
            runtime["_tts_speaker_embeddings"] = speaker_embeddings
        with torch.no_grad():
            waveform = model.generate_speech(
                inputs["input_ids"],
                speaker_embeddings=speaker_embeddings,
                vocoder=vocoder,
            )
        result = waveform.cpu().numpy()

        enforced_output, out_policies = self.enforce_policies_model_kind(result, "tts", "output")
        if enforced_output is None:
            logger.warning("⚠️ TTS output blocked by policies: %s", out_policies)
            return None

        guard_output, _ = self._apply_guardrails_with_logging(runtime, enforced_output, "tts")
        if guard_output is None:
            return None

        return guard_output


    def _load_speaker_embeddings(self, model_path: str, model, override_path: Optional[str] = None) -> "torch.Tensor":
        """
        Attempt to load speaker embeddings from the model directory; otherwise return zeros.
        """
        import torch
        import numpy as np

        candidates = []
        if override_path:
            candidates.append(override_path)
        candidates += ["speaker_embeddings.pt", "speaker_embeddings.npy"]
        for fname in candidates:
            for path in pathlib.Path(model_path).rglob(os.path.basename(fname)):
                try:
                    if path.suffix == ".pt":
                        emb = torch.load(path, map_location=self._device())
                    else:
                        emb = torch.from_numpy(np.load(path))
                    if emb is not None:
                        return emb.to(self._device())
                except Exception:
                    continue

        dim = getattr(model.config, "speaker_embeddings_dim", 512)
        return torch.zeros(
            (1, dim),
            device=self._device(),
            dtype=getattr(model.dtype, "value", None) or torch.float32,
        )


    def _load_tts_vocoder(self, model_path: str, VocoderCls):
        """
        Try to load a HiFiGan vocoder colocated with the TTS model.
        """
        try:
            vocoder_path = None
            for cand in ("vocoder", "hifigan", model_path):
                cand_path = pathlib.Path(model_path) / cand if cand != model_path else pathlib.Path(model_path)
                if cand_path.exists():
                    vocoder_path = cand_path
                    break
            if vocoder_path is None:
                return None
            with self._suppress_transformers_warnings():
                vocoder = VocoderCls.from_pretrained(str(vocoder_path))
            return vocoder.to(self._device())
        except Exception:
            return None


    def _run_stt(self, runtime: Dict[str, Any], audio_input: Any) -> str:
        """
        Runs an STT model with policy enforcement.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("STT runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(audio_input, "stt", "input")
        if enforced_input is None:
            logger.warning("⚠️ STT input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        audio_input = enforced_input

        try:
            import io
            import json
            import numpy as np
            import torch
            from transformers import (
                WhisperForConditionalGeneration,
                WhisperProcessor,
                Wav2Vec2ForCTC,
                Wav2Vec2Processor,
            )
            import librosa
        except ImportError:
            raise RuntimeError("Install deps: `pip install transformers torch librosa`")

        if isinstance(audio_input, str):
            waveform, sr = librosa.load(audio_input, sr=16000)
        elif isinstance(audio_input, (bytes, bytearray)):
            try:
                import soundfile as sf

                waveform, sr = sf.read(io.BytesIO(audio_input), dtype="float32")
                if hasattr(waveform, "ndim") and waveform.ndim > 1:
                    waveform = waveform.mean(axis=1)
                if sr != 16000:
                    waveform = librosa.resample(np.asarray(waveform), orig_sr=sr, target_sr=16000)
                    sr = 16000
            except Exception:
                waveform = np.frombuffer(audio_input, dtype=np.int16).astype("float32") / 32768.0
                sr = 16000
        else:
            waveform = audio_input.numpy() if hasattr(audio_input, "numpy") else np.asarray(audio_input)
            sr = 16000

        config_path = pathlib.Path(model_path) / "config.json"
        model_type = ""
        if config_path.exists():
            try:
                model_type = json.loads(config_path.read_text()).get("model_type", "")
            except Exception:
                model_type = ""

        if model_type == "whisper":
            processor = runtime.get("_stt_processor")
            model = runtime.get("_stt_model")
            if processor is None or model is None:
                with self._suppress_transformers_warnings():
                    processor = WhisperProcessor.from_pretrained(model_path)
                    model = WhisperForConditionalGeneration.from_pretrained(model_path)
                self._apply_ecm_if_available(model, runtime)
                model = model.to(self._device())
                runtime["_stt_processor"] = processor
                runtime["_stt_model"] = model
            processed = processor(waveform, sampling_rate=sr, return_tensors="pt")
            input_features = processed.input_features.to(self._device())
            with torch.no_grad():
                pred_ids = model.generate(input_features=input_features)
            result = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        else:
            processor = runtime.get("_stt_processor")
            model = runtime.get("_stt_model")
            if processor is None or model is None:
                with self._suppress_transformers_warnings():
                    processor = Wav2Vec2Processor.from_pretrained(model_path)
                    model = Wav2Vec2ForCTC.from_pretrained(model_path)
                self._apply_ecm_if_available(model, runtime)
                model = model.to(self._device())
                runtime["_stt_processor"] = processor
                runtime["_stt_model"] = model
            processed = processor(waveform, sampling_rate=sr, return_tensors="pt")
            input_values = processed.input_values.to(self._device())
            attention_mask = processed.attention_mask.to(self._device()) if hasattr(processed, "attention_mask") else None
            with torch.no_grad():
                if attention_mask is not None:
                    logits = model(input_values=input_values, attention_mask=attention_mask).logits
                else:
                    logits = model(input_values=input_values).logits
                pred_ids = logits.argmax(dim=-1)
            result = processor.decode(pred_ids[0])

        enforced_output, out_policies = self.enforce_policies_model_kind(result, "stt", "output")
        if not enforced_output:
            logger.warning("⚠️ STT output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"
        guard_output, _ = self._apply_guardrails_with_logging(runtime, enforced_output, "stt")
        if guard_output is None:
            return "[BLOCKED BY GUARDRAILS]"

        if in_policies:
            logger.info("STT input policies applied: %s", in_policies)
        if out_policies:
            logger.info("STT output policies applied: %s", out_policies)
        return guard_output


    # --- Embedding (SentenceTransformers) ---
    def _run_embedding(self, runtime: Dict[str, Any], sentences: Union[str, List[str]]):
        """
        Runs an embedding model with policy enforcement.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Embedding runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(sentences, "embedding", "input")
        if not enforced_input:
            logger.warning("⚠️ Embedding input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        sentences = enforced_input

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise RuntimeError("Install sentence-transformers: `pip install sentence-transformers`")

        texts = [sentences] if isinstance(sentences, str) else [str(s) for s in sentences]

        model = SentenceTransformer(model_path, device=self._device())
        self._apply_ecm_if_available(model, runtime)
        vecs = model.encode(texts, convert_to_numpy=True)

        enforced_output, out_policies = self.enforce_policies_model_kind(vecs, "embedding", "output")
        if enforced_output is None:
            logger.warning("⚠️ Embedding output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"

        return enforced_output.tolist() if len(texts) > 1 else enforced_output[0].tolist()


    # --- Multimodal (CLIP text↔image similarity) ---
    def _run_multimodal(self, runtime: Dict[str, Any], payload: Dict[str, Any]):
        """
        Runs a multimodal CLIP model with policy enforcement.
        payload = {"image": <path or PIL.Image>, "text": "caption"}
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Multimodal runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(payload, "multimodal", "input")
        if not enforced_input:
            logger.warning("⚠️ Multimodal input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        payload = enforced_input

        try:
            import torch
            from PIL import Image
            from transformers import CLIPProcessor, CLIPModel
        except ImportError:
            raise RuntimeError("Install CLIP deps: `pip install transformers pillow torch`")

        image, text = payload["image"], payload["text"]
        if not hasattr(image, "convert"):
            image = Image.open(image).convert("RGB")

        processor = CLIPProcessor.from_pretrained(model_path)
        model = CLIPModel.from_pretrained(model_path)
        self._apply_ecm_if_available(model, runtime)
        model = model.to(self._device())
        inputs = processor(text=[str(text)], images=image, return_tensors="pt", padding=True).to(self._device())

        with torch.no_grad():
            outputs = model(**inputs)
            image_embeds = outputs.image_embeds / outputs.image_embeds.norm(p=2, dim=-1, keepdim=True)
            text_embeds  = outputs.text_embeds  / outputs.text_embeds.norm(p=2, dim=-1, keepdim=True)
            sim = (image_embeds @ text_embeds.T).squeeze().item()

        result = {"similarity": float(sim)}

        enforced_output, out_policies = self.enforce_policies_model_kind(result, "multimodal", "output")
        if not enforced_output:
            logger.warning("⚠️ Multimodal output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"

        return enforced_output


    def _run_multimodal_generate(self, runtime: Dict[str, Any], payload: Dict[str, Any]):
        """
        Placeholder multimodal generation: currently not implemented.
        """
        raise RuntimeError("Multimodal generation is not supported yet; provide a generation-capable model or use similarity mode.")


    def _run_world(self, runtime: Dict[str, Any], payload: Any):
        """
        Generic world-model adapter for scene embeddings.
        Returns a pooled embedding vector for a single frame or short frame list.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("World runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(payload, "world", "input")
        if enforced_input is None:
            logger.warning("⚠️ World input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        payload = enforced_input

        try:
            import json
            import numpy as np
            import torch
            from PIL import Image
            from transformers import VJEPA2Model
        except ImportError:
            raise RuntimeError("Install deps: `pip install transformers torch pillow numpy`")

        model = runtime.get("_world_model")
        image_size = runtime.get("_world_image_size")
        if model is None:
            config_path = pathlib.Path(model_path) / "config.json"
            image_size = 256
            if config_path.exists():
                try:
                    image_size = int(json.loads(config_path.read_text()).get("image_size") or image_size)
                except Exception:
                    pass
            with self._suppress_transformers_warnings():
                model = VJEPA2Model.from_pretrained(model_path)
            self._apply_ecm_if_available(model, runtime)
            model = model.to(self._device())
            runtime["_world_model"] = model
            runtime["_world_image_size"] = image_size
        if not image_size:
            image_size = 256

        frames = payload.get("frames") if isinstance(payload, dict) else payload
        if not isinstance(frames, (list, tuple)):
            frames = [frames]

        processed_frames = []
        for frame in frames:
            if isinstance(frame, dict) and frame.get("image") is not None:
                frame = frame["image"]
            if isinstance(frame, Image.Image):
                img = frame.convert("RGB").resize((image_size, image_size))
                arr = np.asarray(img, dtype="float32") / 255.0
            else:
                arr = np.asarray(frame, dtype="float32")
                if arr.ndim != 3:
                    raise ValueError("world input frames must be HxWxC images")
                if arr.max() > 1.0:
                    arr = arr / 255.0
                img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype("uint8")).resize((image_size, image_size))
                arr = np.asarray(img, dtype="float32") / 255.0
            arr = (arr - 0.5) / 0.5
            processed_frames.append(arr)

        if len(processed_frames) == 1:
            processed_frames = processed_frames * 2

        video = np.stack(processed_frames[:2], axis=0)
        tensor = torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0).to(self._device())
        with torch.no_grad():
            outputs = model(pixel_values_videos=tensor, skip_predictor=True)
        hidden = outputs.last_hidden_state
        embedding = hidden.mean(dim=tuple(range(1, hidden.ndim))).detach().cpu().numpy().astype("float32")

        enforced_output, out_policies = self.enforce_policies_model_kind(embedding, "world", "output")
        if enforced_output is None:
            logger.warning("⚠️ World output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"
        return enforced_output.tolist()


    # --- Audio (audio event classification) ---
    def _run_audio(self, runtime: Dict[str, Any], audio_input: Any):
        """
        Runs an audio classification pipeline with policy enforcement.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Audio runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(audio_input, "audio", "input")
        if not enforced_input:
            logger.warning("⚠️ Audio input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        audio_input = enforced_input

        try:
            import numpy as np
            import librosa
            from transformers import pipeline
        except ImportError:
            raise RuntimeError("Install deps: `pip install transformers librosa`")

        classifier = pipeline("audio-classification", model=model_path, device=0 if self._device()=="cuda" else -1)
        try:
            model = getattr(classifier, "model", None)
            if model is not None:
                self._apply_ecm_if_available(model, runtime)
        except Exception as exc:
            logger.debug("[SDK][ECM] Audio pipeline hook skipped: %s", exc)
        if isinstance(audio_input, str):
            result = classifier(audio_input)
        else:
            import soundfile as sf
            tmp = "_tmp_infer.wav"
            sf.write(tmp, audio_input, 16000)
            result = classifier(tmp)
            try: os.remove(tmp)
            except Exception: pass

        enforced_output, out_policies = self.enforce_policies_model_kind(result, "audio", "output")
        if not enforced_output:
            logger.warning("⚠️ Audio output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"

        return enforced_output

    def _run_audio_musicgen(self, runtime: Dict[str, Any], prompt: str):
        """
        Music/text-to-audio generation using a MusicGen-style checkpoint.
        Expects config.task == \"music_gen\" and artifact_urls.model present.
        """
        cfg = runtime.get("config") or {}
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Audio music_gen runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(prompt, "audio", "input")
        if enforced_input is None:
            logger.warning("⚠️ Audio-gen input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        prompt = enforced_input

        try:
            from audiocraft.models import MusicGen
            import torch
        except ImportError:
            raise RuntimeError("Install audiocraft for music generation: `pip install audiocraft`")

        if not os.path.exists(model_path):
            raise RuntimeError(f"MusicGen model path not found: {model_path}")
        try:
            model = MusicGen.get_pretrained(model_path, device=self._device())
        except Exception as exc:
            raise RuntimeError(f"Failed to load music gen model from {model_path}: {exc}")

        sample_rate = int(cfg.get("sample_rate") or 32000)
        duration = float(cfg.get("duration") or 8.0)
        try:
            self._apply_ecm_if_available(model, runtime)
        except Exception as exc:
            logger.debug("[SDK][ECM] Audio-gen hook skipped: %s", exc)

        with torch.no_grad():
            audio = model.generate([str(prompt)], progress=False, use_sampling=True, duration=duration, sample_rate=sample_rate)[0]
        audio_np = audio.cpu().numpy()

        enforced_output, out_policies = self.enforce_policies_model_kind(audio_np, "audio", "output")
        if enforced_output is None:
            logger.warning("⚠️ Audio-gen output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"

        return enforced_output


    # --- Tabular (scikit-learn pipeline) ---
    def _run_tabular(self, runtime: Dict[str, Any], X: Any):
        """
        Runs a scikit-learn pipeline with policy enforcement.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Tabular runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(X, "tabular", "input")
        if not enforced_input:
            logger.warning("⚠️ Tabular input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        X = enforced_input

        try:
            import joblib, glob
        except ImportError:
            raise RuntimeError("Install joblib: `pip install joblib`")

        path = model_path
        if os.path.isdir(model_path):
            cand = glob.glob(os.path.join(model_path, "*.joblib"))
            if not cand:
                raise RuntimeError("No .joblib model found for tabular runtime.")
            path = cand[0]

        model = joblib.load(path)
        result = model.predict(X).tolist()

        enforced_output, out_policies = self.enforce_policies_model_kind(result, "tabular", "output")
        if not enforced_output:
            logger.warning("⚠️ Tabular output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"

        return enforced_output

    # --- Time series (TorchScript forecaster) ---
    def _run_timeseries(self, runtime: Dict[str, Any], seq: Any):
        """
        Runs a TorchScript time series forecaster with policy enforcement.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("Time series runtime missing model_path")
        # --- Enforce input policies ---
        enforced_input, in_policies = self.enforce_policies_model_kind(seq, "timeseries", "input")
        if not enforced_input:
            logger.warning("⚠️ Time series input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        seq = enforced_input

        try:
            import torch, numpy as np, glob
        except ImportError:
            raise RuntimeError("Install torch/numpy")

        ts_path = None
        if os.path.isdir(model_path):
            cand = glob.glob(os.path.join(model_path, "forecast.pt")) or glob.glob(os.path.join(model_path, "*.pt"))
            if not cand:
                raise RuntimeError("No TorchScript .pt found for timeseries runtime.")
            ts_path = cand[0]
        else:
            ts_path = model_path

        model = torch.jit.load(ts_path, map_location=self._device())
        try:
            self._apply_ecm_if_available(model, runtime)
        except Exception as exc:
            logger.debug("[SDK][ECM] Time series hook skipped: %s", exc)
        x = torch.tensor(seq, dtype=torch.float32, device=self._device()).unsqueeze(0)  # [1, T]
        with torch.no_grad():
            y = model(x)  # [1, H]
        result = y.squeeze(0).detach().cpu().numpy().tolist()

        # --- Enforce output policies ---
        enforced_output, out_policies = self.enforce_policies_model_kind(result, "timeseries", "output")
        if not enforced_output:
            logger.warning("⚠️ Time series output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"

        if in_policies:
            logger.info("Time series input policies applied: %s", in_policies)
        if out_policies:
            logger.info("Time series output policies applied: %s", out_policies)

        return enforced_output


    # --- RL (stable-baselines3 policy) ---
    def _run_rl(self, runtime: Dict[str, Any], payload: Dict[str, Any]):
        """
        Runs an RL model with policy enforcement.
        """
        model_path = runtime.get("model_path")
        if not model_path:
            raise RuntimeError("RL runtime missing model_path")
        enforced_input, in_policies = self.enforce_policies_model_kind(payload, "rl", "input")
        if not enforced_input:
            logger.warning("⚠️ RL input blocked by policies: %s", in_policies)
            return "[BLOCKED BY POLICIES]"
        payload = enforced_input

        try:
            import numpy as np, glob
            from stable_baselines3 import PPO, A2C, DQN, SAC, TD3
        except ImportError:
            raise RuntimeError("Install stable-baselines3: `pip install stable-baselines3[extra]`")

        if os.path.isdir(model_path):
            cand = glob.glob(os.path.join(model_path, "*.zip"))
            if not cand:
                raise RuntimeError("No sb3 .zip policy found for RL runtime.")
            policy_path = cand[0]
        else:
            policy_path = model_path

        model = None
        for cls in (PPO, A2C, DQN, SAC, TD3):
            try:
                model = cls.load(policy_path, device=self._device())
                break
            except Exception:
                continue
        if model is None:
            raise RuntimeError("Unsupported/unknown SB3 policy format")

        try:
            self._apply_ecm_if_available(model.policy, runtime)
        except Exception as exc:
            logger.debug("[SDK][ECM] RL hook skipped: %s", exc)

        obs = payload.get("obs")
        if obs is None:
            raise ValueError("RL run expects payload {'obs': ...}")

        obs_np = np.asarray(obs, dtype=np.float32)
        action, _ = model.predict(obs_np, deterministic=True)

        enforced_output, out_policies = self.enforce_policies_model_kind(action, "rl", "output")
        if not enforced_output:
            logger.warning("⚠️ RL output blocked by policies: %s", out_policies)
            return "[BLOCKED BY POLICIES]"

        return enforced_output.tolist() if hasattr(enforced_output, "tolist") else enforced_output


    # # A2A SUPPORT
    # def send_message(self, to_agent_id: str, tool: str, args: dict) -> dict:
    #     """
    #     Create, sign, and send an A2A message to another agent.
    #     - Signs with this agent’s DID/cert
    #     - Encrypts payload
    #     Returns message metadata (id, ts).
    #     """

    # def fetch_messages(self) -> list[dict]:
    #     """
    #     Retrieve incoming messages for this agent from the backend.
    #     Each message must be verified (signature, provenance).
    #     """

    # def verify_message(self, message: dict) -> bool:
    #     """
    #     Verify authenticity (dPKI, DID, revocation status).
    #     Returns True if valid.
    #     """

    # def process_message(self, message: dict) -> dict:
    #     """
    #     Execute the requested tool if message is valid.
    #     - Example message:
    #       {
    #         "from": "agent_A",
    #         "to": "agent_B",
    #         "tool": "language.respond",
    #         "args": {"text": "hello"},
    #         "sig": "..."
    #       }
    #     - Calls run_tool(message["tool"], message["args"])
    #     - Returns signed response
    #     """

    # # MCP SUPPORT
    # def list_tools(self) -> list[dict]:
    #     """
    #     Return the list of available tools this agent supports.
    #     Each tool maps to a model_kind or extension.
    #     Example:
    #     [
    #         {"name": "stt.transcribe", "description": "Convert audio to text"},
    #         {"name": "vision.classify", "description": "Label an image frame"},
    #         {"name": "language.respond", "description": "Generate a text response"}
    #     ]
    #     """

    # def serve_mcp(self, host: str = "0.0.0.0", port: int = 8081):
    #     """
    #     Run an MCP server endpoint.
    #     Exposes list_tools() and run_tool() for external clients.
    #     MCP clients can then call these tools.
    #     """

    # def run_tool(self, tool_name: str, arguments: dict) -> dict:
    #     """
    #     Execute a registered tool by name with arguments.
    #     Wraps agent.run(input, model_kind=...) under the hood.
    #     Returns structured JSON.
    #     """


# ---------------------- SIE helper classes ----------------------
import urllib.request

# ... keep existing imports above ...
from .crypto import hpke
from . import storage

class SecureInferenceError(RuntimeError):
    pass

def _http_get_bytes(url: str) -> bytes:
    import urllib.request
    with urllib.request.urlopen(url) as r:
        return r.read()

def _sha256_hex(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()

class SIEManager:
    """
    Secure ECM loader with encrypted-at-rest cache:
      - status gate (revocation → jam)
      - ciphertext fetch + digest check
      - CEK unwrap (HPKE) in hardware/soft → AES-GCM decrypt to RAM
      - write encrypted cache (TPM-sealed DEK), never plaintext to disk
      - return plaintext ECM bytes in memory only
    """
    def __init__(
        self,
        *,
        base_url: str,
        agent_id_or_did: str,
        state_dir: str,
        api_key: Optional[str],
        verify_ssl: bool = True,
        privkey_pem: Optional[str] = None,                   # dev
        privkey_loader: Optional[Callable[[], str]] = None,  # dev
        tpm_ecdh: Optional[Callable[[bytes], bytes]] = None, # prod
        strict: bool = False,                                # native pinned PKCS#11 / Cloud KMS path
        kms: Any = None,                                     # Cloud KMS provider (envelope v2)
    ):
        self.strict     = bool(strict)
        self.base_url   = base_url.rstrip("/")
        self.agent_id   = agent_id_or_did
        self.state_dir  = state_dir
        self.verify_ssl = verify_ssl
        self.api_key = get_api_key(
            api_key,
            base_url=base_url,
            agent_instance_id=agent_id_or_did,
            verify_ssl=verify_ssl,
        )
        self.privkey_pem     = privkey_pem
        self.privkey_loader  = privkey_loader
        self.tpm_ecdh        = tpm_ecdh
        self.kms             = kms
        os.makedirs(self.state_dir, exist_ok=True)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}

    def _fetch_cipher(self, c_uri: str) -> bytes:
        """Strict ciphertext fetch: resolve relative AOC paths against base_url; send the device token only
        to the same origin as the AOC; require https unless the AOC itself is http (dev); respect verify_ssl."""
        from urllib.parse import urljoin, urlsplit
        import requests
        url = urljoin(self.base_url + "/", c_uri) if c_uri.startswith("/") else c_uri
        tgt, base = urlsplit(url), urlsplit(self.base_url)
        origin = lambda u: (u.scheme.lower(), (u.hostname or "").lower(), u.port or {"https": 443, "http": 80}.get(u.scheme.lower()))
        same_origin = origin(tgt) == origin(base)
        if tgt.scheme.lower() not in ("https", "http"):
            raise SecureInferenceError(f"unsupported ciphertext URL scheme {tgt.scheme!r}")
        if tgt.scheme.lower() == "http" and not (same_origin and base.scheme.lower() == "http"):
            raise SecureInferenceError("ciphertext URL must use https")
        headers = {"Accept": "application/octet-stream"}
        if same_origin:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = requests.get(url, headers=headers, timeout=60, verify=self.verify_ssl, allow_redirects=False)
        except requests.RequestException as e:
            raise SecureInferenceError(f"ciphertext fetch failed: {e}") from e
        if resp.status_code != 200:
            raise SecureInferenceError(f"ciphertext fetch failed ({resp.status_code})")
        return resp.content

    def _status(self) -> dict:
        # Authenticated call; backend route already exists in agents.py
        return request(
            "GET",
            self.base_url,
            f"/agents/{self.agent_id}/status",
            headers=self._headers(),
            verify_ssl=self.verify_ssl,
        )

    def ensure_ecm_cached_and_get_bytes(self, entry: dict) -> bytes:
        """
        Returns ECM plaintext bytes from RAM. If encrypted cache exists, read+decrypt it.
        Otherwise: fetch cipher → verify → unwrap CEK → decrypt to RAM → write encrypted cache → return bytes.
        Never writes plaintext to disk.
        """
        # 0) gate on status (jam on disable/revoke)
        st = self._status()
        if not st.get("ok"):
            raise SecureInferenceError("Status check failed")
        if not st.get("enabled") or st.get("revoked"):
            raise SecureInferenceError(f"Agent not enabled (status={st.get('status')})")

        # 1) validate manifest fields
        c_uri  = entry.get("cipher_ecm_uri")
        c_dgst = (entry.get("cipher_ecm_digest") or "").removeprefix("sha256:")
        # strict: the cache entry is bound to the ciphertext digest, so a rotated ciphertext never hits a stale cache
        cache_name = f"{entry.get('id','ecm')}.{c_dgst[:16]}.ecm" if (self.strict and c_dgst) else f"{entry.get('id','ecm')}.ecm"
        wrapped = entry.get("sie_wrapped_cek_b64")

        if not c_uri:
            raise SecureInferenceError("Secure ECM not available (cipher_ecm_uri missing)")
        if self.strict and not c_dgst:
            raise SecureInferenceError("cipher_ecm_digest is required on the native PKCS#11 path")
        if self.strict and self.tpm_ecdh is None and self.kms is None:
            raise SecureInferenceError("native SIE requires a hardware key (token ECDH or Cloud KMS)")
        if wrapped is None:
            # With SIE: we require a wrapped CEK (HPKE/ECIES). If you want TPM-sealed DEK-only mode, add a separate branch.
            raise SecureInferenceError("Missing wrapped CEK (sie_wrapped_cek_b64)")

        # 2) fast-path: encrypted cache hit
        if storage.has_encrypted(self.state_dir, cache_name):
            # return storage.read_encrypted(self.state_dirprepare_runtime, cache_name)
            return storage.read_encrypted(self.state_dir, cache_name)

        # 3) fetch ciphertext + verify digest
        ct = self._fetch_cipher(c_uri) if self.strict else _http_get_bytes(c_uri)
        if c_dgst:
            got = _sha256_hex(ct)
            if got != c_dgst:
                raise SecureInferenceError(f"cipher_ecm_digest mismatch (got {got}, want {c_dgst})")

        # 4) unwrap CEK (HPKE/ECIES; Cloud KMS: RSA-OAEP envelope v2 with authenticated metadata)
        aad = None
        if self.kms is not None:
            try:
                opened = self.kms.unwrap_envelope(wrapped, expect_model_ids=[entry.get("id")])
            except Exception as e:
                raise SecureInferenceError(f"SIE unwrap failed: {e}")
            cek, aad = opened["cek"], opened["aad"]
        else:
            try:
                cek = hpke.unwrap(
                    wrapped,
                    privkey_pem=self.privkey_pem,
                    privkey_loader=self.privkey_loader,
                    ecdh_with_ephemeral=self.tpm_ecdh,
                )
            except Exception as e:
                raise SecureInferenceError(f"SIE unwrap failed: {e}")

        # 5) decrypt to RAM; blob layout: [12-byte nonce][ciphertext+tag]
        if len(ct) < 13:
            raise SecureInferenceError("cipher_ecm too short")
        nonce, body = ct[:12], ct[12:]
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        try:
            pt = AESGCM(cek).decrypt(nonce, body, aad)
        except Exception as e:
            raise SecureInferenceError(f"SIE decrypt failed: {e}")

        # 6) store encrypted-at-rest copy (TPM-sealed DEK), never plaintext
        storage.write_encrypted(self.state_dir, cache_name, pt)

        return pt
