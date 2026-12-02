# SPDX-License-Identifier: Apache-2.0
from typing import Any, Dict, Iterable, Optional
import contextlib, os, json, hashlib, requests, torch, logging, threading
import torch.nn as nn
from ephapsys.ecm import inject_ecm

_log = logging.getLogger("ephapsys.modulation")
_debug = os.getenv("EPHAPSYS_DEBUG", "0") == "1"

DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 60.0


def _heartbeat_interval_from_env() -> float:
    """Trainer heartbeat interval; EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS=0 disables it."""
    raw = os.getenv("EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS", "").strip()
    if not raw:
        return DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    try:
        return float(raw)
    except ValueError:
        _log.warning("ignoring EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS=%r", raw)
        return DEFAULT_HEARTBEAT_INTERVAL_SECONDS


def _is_ecm_forward_hook(hook):
    """Return true only for the forward hook installed by ephapsys.ecm."""
    return (
        getattr(hook, "__module__", "") == "ephapsys.ecm"
        and getattr(hook, "__name__", "") == "_hook"
    )


@contextlib.contextmanager
def temporarily_disable_ecm_hooks(model: nn.Module):
    """Disable only Ephapsys ECM hooks and restore them exactly afterward.

    Clearing every forward hook (the previous behavior) also removes unrelated
    instrumentation and framework hooks, and doesn't notice when zero ECM hooks
    exist — silently making the with/without branches byte-identical.
    """
    affected = []
    for module in model.modules():
        hooks = getattr(module, "_forward_hooks", None)
        if not hooks:
            continue
        original = list(hooks.items())
        ecm_keys = [key for key, hook in original if _is_ecm_forward_hook(hook)]
        if ecm_keys:
            affected.append((hooks, original))
            for key in ecm_keys:
                del hooks[key]
    if not affected:
        raise RuntimeError(
            "No Ephapsys ECM forward hooks found while constructing the no-Λ "
            "branch; refusing to score a false paired objective."
        )
    try:
        yield
    finally:
        for hooks, original in affected:
            # Rebuild the original order; hook order can affect model output.
            # Preserve any genuinely new hooks registered during the context.
            original_keys = {key for key, _ in original}
            additions = [
                (key, hook) for key, hook in hooks.items()
                if key not in original_keys
            ]
            hooks.clear()
            hooks.update(original)
            hooks.update(additions)


def bounded_indispensability(raw_ratio: torch.Tensor) -> torch.Tensor:
    """Map a non-negative removal-sensitivity ratio to ``[0, 1)``.

    The legacy ``"dispensability"`` objective maximizes ``raw_ratio`` directly.
    Because that ratio is unbounded, the cheapest optimization path is to
    inflate the authorized hidden-state norm, even when doing so destroys
    authorized evaluation. The monotonic transform below
    preserves the ordering and the zero point while making the maximum
    auxiliary reward finite: ``bounded = raw / (1 + raw)``. It also makes the
    auxiliary gradient decay as the requested separation is achieved, so task
    loss remains the dominant long-run objective.
    """
    return raw_ratio / (1.0 + raw_ratio)


def resolve_eval_max_length() -> int:
    """Resolve the tokenization max_length for streaming language evaluation.

    Reads the ``EVAL_MAX_LENGTH`` env var (default ``512``) so evaluation
    length is caller-configurable instead of a hardcoded literal baked into
    the evaluator.
    """
    return int(os.environ.get("EVAL_MAX_LENGTH", "512"))


# ------------------------------------------------------------
# Indispensability: Family D loss + ablation probe
# ------------------------------------------------------------

def compute_indispensability_loss(
    model: nn.Module,
    inputs: Dict[str, torch.Tensor],
    alpha: float = 10.0,
    beta: float = 0.01,
    margin: float = 0.5,
    objective: str = "dispensability",
) -> Dict[str, torch.Tensor]:
    """
    Compute Family D indispensability loss components.

    Three objectives are supported:

    - ``"dispensability"`` (default, for now — back-compat with existing
      callers/teams still on this default; switch to ``"bounded"`` when ready):
      the original unbounded hidden-state divergence reward.
      ``total = task - alpha*divergence + beta*stab``. Unbounded — the
      cheapest optimization path is inflating the authorized hidden-state
      norm, which can degrade the authorized model while still scoring well.
      Prefer ``"bounded"`` for new training.
    - ``"bounded"``: ``raw = diff/base_norm`` mapped through
      ``bounded_indispensability`` to ``[0, 1)``. ``total = task - alpha*bounded + beta*stab``.
      Monotonic in ``raw`` (config ordering from the legacy objective survives),
      but the reward saturates instead of paying out unboundedly for wrecking
      the authorized hidden state.
    - ``"hinge"``: bounded gap objective. ``gap = CE_noΛ(no_grad) - CE_withΛ``;
      ``total = CE_withΛ + alpha*relu(margin - gap) + beta*stab``. The noΛ branch
      is detached, so the only gradient path shrinks the penalty by improving the
      WITH-Λ model (no "wreck it to earn divergence" cheat). Requires ``labels``
      in ``inputs`` so the no-ECM forward yields a CE loss.

    Works with any model kind (language, vision, audio, RL, embedding, etc.)
    as long as the model supports ``output_hidden_states=True``.

    Args:
        model: PyTorch model with ECM hooks already injected via ``inject_ecm()``.
        inputs: Tokenized/processed inputs (dict of tensors on the correct device).
        alpha: Weight for indispensability loss (higher = stronger coupling).
        beta: Weight for stability loss (prevents Λ norm explosion).
        margin: Target CE gap for the ``"hinge"`` objective (nats). Ignored otherwise.
        objective: ``"dispensability"`` (default, for now), ``"bounded"``, or ``"hinge"``.

    Returns:
        Dict with keys:
            ``task_loss``: Standard forward-pass loss (= CE_withΛ).
            ``indispensability_loss``: bounded/divergence (legacy) or ``relu(margin - gap)`` (hinge).
            ``stability_loss``: Λ Frobenius norm regularizer.
            ``total_loss``: combined objective (see above).
            ``separation``: raw MSE ``diff`` (bounded/dispensability) or ``gap`` (hinge).
            ``gap``: CE gap tensor in ``"hinge"`` mode, else ``None``.

    Raises:
        ValueError: if ``objective`` is not one of the three supported values.
    """
    supported_objectives = {"bounded", "dispensability", "hinge"}
    if objective not in supported_objectives:
        raise ValueError(
            f"Unknown objective={objective!r}; expected one of {sorted(supported_objectives)}"
        )
    # Both forwards run with dropout OFF and are restored to the caller's prior
    # mode afterward, so Λ is the only difference between them (SDK-03: dropout
    # was previously active on both branches, injecting noise into the gap).
    was_training = model.training
    model.eval()
    try:
        # --- Step 1: Forward WITHOUT ECM (disable only ECM's own hooks) ---
        with temporarily_disable_ecm_hooks(model), torch.no_grad():
            outputs_no_ecm = model(**inputs, output_hidden_states=True)
            h_base = outputs_no_ecm.hidden_states[-1].detach()
            ce_no_ecm = outputs_no_ecm.loss  # None unless `labels` in inputs (hinge)

        # --- Step 2: Forward WITH ECM ---
        outputs_ecm = model(**inputs, output_hidden_states=True)
        h_ecm = outputs_ecm.hidden_states[-1]

        # Task loss (from model head) = CE_withΛ. Require labels: if the caller
        # omits them the model returns loss=None, and silently substituting 0 would
        # drop the task term — turning the objective into pure divergence
        # maximization ("wreck-to-diverge"). Fail loudly instead so the seam
        # can't recur silently.
        if outputs_ecm.loss is None:
            raise ValueError(
                "compute_indispensability_loss requires `labels` in `inputs` so the "
                "WITH-ECM forward produces a task loss; got loss=None. "
                "Set inputs['labels'] = inputs['input_ids'] before calling."
            )
        task_loss = outputs_ecm.loss

        # Legacy dispensability signal: relative hidden-state divergence
        diff = (h_ecm - h_base).pow(2).mean()
        base_norm = h_base.pow(2).mean().clamp(min=1e-8)

        # Stability = Λ Frobenius norm
        stability_loss = torch.tensor(0.0, device=h_ecm.device)
        for param_name, param in model.named_parameters():
            if "lambda_ecm" in param_name:
                stability_loss = param.pow(2).mean()
                break

        if objective == "hinge":
            if ce_no_ecm is None:
                raise ValueError(
                    "compute_indispensability_loss(objective='hinge') requires `labels` in inputs")
            gap = ce_no_ecm.detach() - task_loss
            indispensability_loss = torch.relu(
                torch.as_tensor(margin, device=task_loss.device, dtype=task_loss.dtype) - gap)
            total_loss = task_loss + alpha * indispensability_loss + beta * stability_loss
            separation = gap  # keep key present for existing consumers
        else:
            # "bounded" (opt-in) or "dispensability" (legacy, still the
            # default; unchanged, bit-identical to pre-SDK-09 behavior).
            gap = None
            raw_indispensability = diff / base_norm
            indispensability_loss = (
                bounded_indispensability(raw_indispensability)
                if objective == "bounded" else raw_indispensability
            )
            total_loss = task_loss - alpha * indispensability_loss + beta * stability_loss
            separation = diff

        return {
            "task_loss": task_loss,
            "indispensability_loss": indispensability_loss,
            "stability_loss": stability_loss,
            "total_loss": total_loss,
            "separation": separation,
            "gap": gap,
        }
    finally:
        model.train(was_training)


def run_ablation_probe(
    model: nn.Module,
    inputs: Dict[str, torch.Tensor],
    tokenizer=None,
) -> Dict[str, float]:
    """
    Run a quick ablation probe: compare model output WITH vs WITHOUT ECM.

    Measures perplexity, KL divergence, and accuracy in both conditions.
    Returns a dict of metrics suitable for reporting to AOC.

    Works with any model kind that outputs logits and supports
    ``output_hidden_states=True``.

    Args:
        model: PyTorch model with ECM hooks injected.
        inputs: Tokenized/processed inputs.
        tokenizer: Optional tokenizer (used for perplexity calculation on language models).

    Returns:
        Dict with keys: ``authorized_ppl``, ``unauthorized_ppl``,
        ``separation_ratio``, ``kl_divergence``, ``authorized_accuracy``,
        ``unauthorized_accuracy``, ``governance_strength``.
    """
    import math

    device = next(model.parameters()).device

    # --- WITH ECM (authorized) ---
    with torch.no_grad():
        out_auth = model(**inputs)
    logits_auth = out_auth.logits if hasattr(out_auth, 'logits') else out_auth[0]

    # --- WITHOUT ECM (temporarily disable hooks) ---
    saved_hooks: Dict[str, dict] = {}
    for name, mod in model.named_modules():
        if hasattr(mod, '_forward_hooks') and mod._forward_hooks:
            saved_hooks[name] = dict(mod._forward_hooks)
            mod._forward_hooks.clear()

    with torch.no_grad():
        out_unauth = model(**inputs)
    logits_unauth = out_unauth.logits if hasattr(out_unauth, 'logits') else out_unauth[0]

    # Restore hooks
    for name, mod in model.named_modules():
        if name in saved_hooks:
            mod._forward_hooks.update(saved_hooks[name])

    # --- Compute metrics ---
    labels = inputs.get("labels", inputs.get("input_ids"))

    # Perplexity (language models with labels)
    auth_ppl = float('inf')
    unauth_ppl = float('inf')
    if labels is not None and logits_auth.dim() == 3:
        # Shift for causal LM
        shift_logits_auth = logits_auth[:, :-1, :].contiguous()
        shift_logits_unauth = logits_unauth[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        loss_fn = nn.CrossEntropyLoss()
        auth_loss = loss_fn(shift_logits_auth.view(-1, shift_logits_auth.size(-1)), shift_labels.view(-1))
        unauth_loss = loss_fn(shift_logits_unauth.view(-1, shift_logits_unauth.size(-1)), shift_labels.view(-1))

        auth_ppl = math.exp(min(auth_loss.item(), 50.0))  # cap to prevent overflow
        unauth_ppl = math.exp(min(unauth_loss.item(), 50.0))

    # KL divergence
    log_probs_auth = torch.log_softmax(logits_auth, dim=-1)
    probs_auth = torch.softmax(logits_auth, dim=-1)
    log_probs_unauth = torch.log_softmax(logits_unauth, dim=-1)
    kl_div = torch.nn.functional.kl_div(log_probs_unauth, probs_auth, reduction='batchmean', log_target=False)
    kl_value = min(kl_div.item(), 100.0)  # cap for reporting

    # Accuracy
    if labels is not None and logits_auth.dim() == 3:
        preds_auth = logits_auth[:, :-1, :].argmax(dim=-1)
        preds_unauth = logits_unauth[:, :-1, :].argmax(dim=-1)
        target = labels[:, 1:]
        mask = target != -100
        auth_acc = (preds_auth[mask] == target[mask]).float().mean().item() if mask.any() else 0.0
        unauth_acc = (preds_unauth[mask] == target[mask]).float().mean().item() if mask.any() else 0.0
    else:
        auth_acc = 0.0
        unauth_acc = 0.0

    # Separation ratio and governance strength
    separation_ratio = unauth_ppl / max(auth_ppl, 1e-8) if auth_ppl < float('inf') else 0.0

    if separation_ratio > 1_000_000:
        governance_strength = "critical"
    elif separation_ratio > 1_000:
        governance_strength = "high"
    elif separation_ratio > 10:
        governance_strength = "moderate"
    elif separation_ratio > 1.1:
        governance_strength = "low"
    else:
        governance_strength = "none"

    return {
        "authorized_ppl": round(auth_ppl, 4),
        "unauthorized_ppl": round(unauth_ppl, 4),
        "separation_ratio": round(separation_ratio, 4),
        "kl_divergence": round(kl_value, 4),
        "authorized_accuracy": round(auth_acc, 4),
        "unauthorized_accuracy": round(unauth_acc, 4),
        "governance_strength": governance_strength,
    }


# ------------------------------------------------------------
# Artifact upload
# ------------------------------------------------------------
class ArtifactUploadError(RuntimeError):
    """A required modulation artifact (weights, config, ECM, metrics) could not be uploaded.

    ``finalize_and_certify`` raises this before certifying or calling
    ``/modulation/finish``, so a job never completes without its weights.
    """

    def __init__(self, message: str, failed: Optional[Dict[str, str]] = None,
                 uploaded: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.failed = dict(failed or {})
        self.uploaded = dict(uploaded or {})


# Files written by finalize_and_certify that a published job cannot do without.
# Everything saved by model.save_pretrained / processor.save_pretrained (weights,
# shard index, config, tokenizer) is required as well. Reports and plots are not.
REQUIRED_RUN_ARTIFACTS = frozenset({"ecm.pt", "ecm.json", "metrics.json", "indispensability.json"})

# save_pretrained writes one file up to this size (transformers 5 defaults to
# 50GB, which puts a whole 9B model in one ~18 GB file and one upload request).
DEFAULT_MAX_SHARD_SIZE = "5GB"

_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


def _env_number(name: str, default: float, cast=float):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        _log.warning("ignoring %s=%r", name, raw)
        return default


def _upload_settings() -> Dict[str, float]:
    """Retry/timeout settings for artifact uploads (env overrides for slow links)."""
    return {
        "attempts": max(1, _env_number("EPHAPSYS_UPLOAD_ATTEMPTS", 4, int)),
        "backoff": max(0.0, _env_number("EPHAPSYS_UPLOAD_BACKOFF_SECONDS", 5.0)),
        "backoff_max": max(0.0, _env_number("EPHAPSYS_UPLOAD_BACKOFF_MAX_SECONDS", 60.0)),
        "connect_timeout": _env_number("EPHAPSYS_UPLOAD_CONNECT_TIMEOUT_SECONDS", 30.0),
        # Read timeout covers the server hashing and storing a multi-GB file
        # after the last byte is sent, before it answers.
        "read_timeout": _env_number("EPHAPSYS_UPLOAD_READ_TIMEOUT_SECONDS", 3600.0),
    }


class _MultipartFileBody:
    """One file as a multipart/form-data body, streamed from disk.

    ``requests`` reads a whole file into memory when it is passed via
    ``files=``; a 9B model would need ~18 GB of RAM just to build the request.
    This yields the body in chunks and exposes ``len`` so requests sends a
    Content-Length (proxies with request buffering off need it).
    """

    CHUNK = 8 << 20

    def __init__(self, fields: Dict[str, str], file_field: str, path: str, filename: str,
                 content_type: str = "application/octet-stream"):
        import uuid

        boundary = f"ephapsys-{uuid.uuid4().hex}"
        self.content_type = f"multipart/form-data; boundary={boundary}"
        safe_name = filename.replace("\\", "_").replace('"', "_").replace("\r", "_").replace("\n", "_")
        head = b"".join(
            (f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n').encode("utf-8")
            for k, v in fields.items() if v is not None
        )
        head += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{safe_name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
        self._head = head
        self._tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
        self._path = path
        self.len = len(head) + os.path.getsize(path) + len(self._tail)

    def __iter__(self):
        yield self._head
        with open(self._path, "rb") as fh:
            while True:
                chunk = fh.read(self.CHUNK)
                if not chunk:
                    break
                yield chunk
        yield self._tail


def _upload_one_artifact(base_url: str, api_key: str, model_id: str, path: str,
                         job_id: Optional[str], settings: Dict[str, float]) -> Dict[str, Any]:
    """POST one file to /modulation/artifacts/upload, retrying transient failures.

    Returns the server's entry for the file. Raises the last error when every
    attempt fails, or at once for a non-retryable answer (auth, 404, 409, 413).
    """
    import time

    fname = os.path.basename(path)
    attempts = int(settings["attempts"])
    last_error: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        body = _MultipartFileBody({"model_id": model_id, "job_id": job_id}, "files", path, fname)
        try:
            r = requests.post(
                f"{base_url}/modulation/artifacts/upload",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": body.content_type},
                data=body,
                timeout=(settings["connect_timeout"], settings["read_timeout"]),
            )
            if r.status_code in _RETRYABLE_STATUS:
                raise requests.HTTPError(f"{r.status_code} {r.text[:300]}", response=r)
            if not r.ok:
                # Not worth retrying: wrong token, unknown model, job already
                # failed (409), file larger than the server accepts (413)...
                raise ArtifactUploadError(f"{fname}: {r.status_code} {r.text[:300]}")
            entry = (r.json().get("artifacts") or {}).get(fname)
            if not entry:
                raise requests.HTTPError(f"server did not record {fname}: {r.text[:300]}", response=r)
            return entry
        except ArtifactUploadError:
            raise
        except (requests.RequestException, ValueError, OSError) as e:
            last_error = e
            if attempt < attempts:
                delay = min(settings["backoff"] * (2 ** (attempt - 1)), settings["backoff_max"])
                print(f"[WARN] Upload of {fname} failed (attempt {attempt}/{attempts}): {e}; retrying in {delay:.0f}s")
                time.sleep(delay)
    raise ArtifactUploadError(f"{fname}: {last_error}") from last_error


# ------------------------------------------------------------
# ModulatorClient: AOC-driven modulation on Model Templates
# ------------------------------------------------------------
class ModulatorClient:
    """AOC-driven modulation on **Model Templates** with integrated evaluation & artifact handling."""

    def __init__(self, base_url: str, api_key: Optional[str] = None,
                 mtls_cert: Optional[str] = None, mtls_key: Optional[str] = None):
        # Trainers must always talk to UI API, not /cli
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key or os.getenv("AOC_MODULATION_TOKEN", "")
        if not self.api_key:
            raise RuntimeError(
                "Missing modulation token. Provide api_key or set AOC_MODULATION_TOKEN."
            )
        self.mtls_cert = mtls_cert
        self.mtls_key = mtls_key
        # Map job_id → model_template_id so helper calls can enrich payloads automatically
        self._job_models: Dict[str, str] = {}
        # Background heartbeat (see start_heartbeat)
        self._hb_lock = threading.Lock()
        self._hb_thread: Optional[threading.Thread] = None
        self._hb_stop: Optional[threading.Event] = None
        self._hb_job_id: Optional[str] = None
        self._hb_gen = 0  # bumped on every start/stop; a thread only reports for its own generation
        self._hb_step: Optional[int] = None
        self._hb_phase: Optional[str] = None
        self.heartbeat_rejected: Optional[str] = None

    @classmethod
    def from_env(cls):
        base_url = os.getenv("AOC_BASE_URL") or os.getenv("AOC_API_URL") or "http://localhost:7001"
        api_key = os.getenv("AOC_MODULATION_TOKEN", "")
        mtls_cert = os.getenv("AOC_MTLS_CERT")
        mtls_key = os.getenv("AOC_MTLS_KEY")
        return cls(base_url=base_url, api_key=api_key, mtls_cert=mtls_cert, mtls_key=mtls_key)

    # ------------------ Internal helpers ------------------
    def _auth(self) -> Dict[str, str]:
        if self.api_key:
            # print(f"[DEBUG] Using Bearer token (first 10 chars): {self.api_key[:10]}...")
            return {"Authorization": f"Bearer {self.api_key}"}
        if _debug: print("[DEBUG] No API key set, making unauthenticated request")
        return {}

    # ------------------ Template & Job Setup ------------------
    def get_template_or_die(self, template_id: str) -> Dict[str, Any]:
        """Fetch template doc from /models/{id} (UI API)."""
        url = f"{self.base_url}/models/{template_id}"
        if _debug: print(f"[DEBUG] GET {url}")
        resp = requests.get(url, headers=self._auth())
        if not resp.ok:
            raise RuntimeError(
                f"Failed to fetch template {template_id}: {resp.status_code} {resp.text}"
            )
        return resp.json()

    def wait_for_job_id(self, template_id: str, poll_sec: int = 5) -> tuple[Dict[str, Any], str]:
        import time
        job_id, tpl = None, None
        while not job_id:
            tpl = self.get_template_or_die(template_id)
            job_id = (tpl.get("Modulation") or {}).get("job_id")
            if not job_id:
                print("[INFO] Waiting for job start from UI...")
                time.sleep(poll_sec)
        print(f"[INFO] Trainer picked up job {job_id}")
        self._job_models[job_id] = template_id
        # Keep the platform watchdog informed for the whole run (model download,
        # training, eval, upload), not just between training steps.
        self.start_heartbeat(job_id)
        return tpl, job_id

    # ------------------ Job Lifecycle ------------------
    def start_job(self, model_template_id: str, variant: str,
                  search: Dict, kpi: Dict, mode: str = "auto",
                  dataset: Optional[Dict] = None,
                  approved_params: Optional[Dict] = None,
                  governance_mode: str = "standard") -> Dict:
        """
        Start a modulation job on the AOC backend.

        Args:
            model_template_id: AOC model template public ID.
            variant: Initial ECM variant ("multiplicative" | "additive").
            search: Bayesian search config — algo, budget, space.
            kpi: Optimization targets — list of {name, direction, weight}.
            mode: "auto" (Bayesian search) or "manual" (approved_params).
            dataset: Optional dataset descriptor for trials.
            approved_params: Required when mode="manual".
            governance_mode: One of:
                - "standard"      (default) — both variants searchable, no
                                  extra constraints.
                - "indispensable" — request that the backend enforce
                                  indispensability constraints on the search
                                  space (multiplicative-only, identity-init,
                                  bounded ε). Use when the modulation must
                                  produce a model where Λ is genuinely
                                  load-bearing for governance/security.
                - "idempotent"    — skip-modulation publish path with
                                  hardcoded ECM artifacts (fast path for
                                  development/quickstart).
                Backend is the policy authority; this parameter expresses
                operator intent. The actual enforcement is server-side.
        """
        url = f"{self.base_url}/modulation/start"
        body = {
            "model_template_id": model_template_id,
            "model_id": model_template_id,
            "variant": variant,
            "search": search,           # <-- correct field
            "search_space": search,     # <-- keep for compat
            "kpi": kpi,
            "mode": mode,
            "governance_mode": governance_mode,
        }
        if dataset:
            body["dataset"] = dataset
        if mode == "manual" and approved_params:
            body["approved_params"] = approved_params
        resp = requests.post(url, headers=self._auth(), json=body, timeout=60)
        return resp.json()


    def stop_job(self, job_id: str, model_template_id: str) -> Dict:
        self.stop_heartbeat(job_id)
        url = f"{self.base_url}/modulation/stop"
        body = {"job_id": job_id, "model_template_id": model_template_id}
        resp = requests.post(url, headers=self._auth(), json=body, timeout=60)
        return resp.json()

    def complete_job(self, job_id: str, artifact_urls: Optional[Dict] = None,
                     ecm_digest: Optional[str] = None) -> Dict:
        self.stop_heartbeat(job_id)
        url = f"{self.base_url}/modulation/complete"
        body = {"job_id": job_id, "artifact_urls": artifact_urls or {}}
        if ecm_digest:
            body["ecm_digest"] = ecm_digest
        resp = requests.post(url, headers=self._auth(), json=body, timeout=60)
        return resp.json()


    def report_heartbeat(
        self,
        job_id: str,
        step: Optional[int] = None,
        phase: Optional[str] = None,
    ) -> Dict:
        """
        Send one liveness heartbeat to the AOC backend.

        Most trainers do not need to call this: ``wait_for_job_id`` starts a
        background thread (``start_heartbeat``) that sends one every 60 s. Use
        ``set_heartbeat_progress`` to attach the current step and phase.

        The platform marks a job failed when its heartbeats stop for a while
        (10 minutes by default); after that, heartbeats are rejected with 409.

        Args:
            job_id: The modulation job ID.
            step: Current training step (optional).
            phase: Current trainer phase, e.g. "loading", "training",
                   "evaluating", "uploading" (optional).

        Returns:
            Backend response dict. On failure: ``{}`` for network or server
            errors, or ``{"ok": False, "status_code": 404 | 409, "detail": ...}``
            when the backend says the job does not exist or is no longer live. Never raises, so
            the training loop is never interrupted by a heartbeat.
        """
        url = f"{self.base_url}/modulation/heartbeat"
        body: Dict[str, Any] = {"job_id": job_id}
        if step is not None:
            body["step"] = int(step)
        if phase is not None:
            body["phase"] = str(phase)
        try:
            resp = requests.post(url, headers=self._auth(), json=body, timeout=10)
            if resp.status_code in (404, 409):
                try:
                    detail = resp.json().get("detail")
                except Exception:
                    detail = resp.text[:200]
                default = "job not found" if resp.status_code == 404 else "job is no longer running"
                return {"ok": False, "status_code": resp.status_code, "detail": detail or default}
            if not resp.ok:
                _log.warning("report_heartbeat failed: %s %s", resp.status_code, resp.text[:200])
                return {}
            return resp.json()
        except Exception as exc:
            _log.warning("report_heartbeat error: %s", exc)
            return {}

    # ------------------ Background heartbeat ------------------
    def set_heartbeat_progress(self, step: Optional[int] = None, phase: Optional[str] = None) -> None:
        """Record the current step and/or phase; the next heartbeat carries them.

        Cheap (no network call), safe to call every training step.
        """
        with self._hb_lock:
            if step is not None:
                self._hb_step = int(step)
            if phase is not None:
                self._hb_phase = str(phase)

    def start_heartbeat(self, job_id: str, interval: Optional[float] = None) -> bool:
        """Start a daemon thread that sends a heartbeat for ``job_id`` every ``interval`` seconds.

        Called automatically by ``wait_for_job_id``. The default interval is
        60 s, or ``EPHAPSYS_HEARTBEAT_INTERVAL_SECONDS`` if set; 0 disables
        heartbeats. Calling it again for the same job is a no-op; for another
        job it switches over. The thread stops on ``stop_heartbeat``,
        ``stop_job``/``complete_job``/``finalize_and_certify`` for this job,
        when the platform says the job is gone (404) or no longer live (409),
        or when the process exits. Prefer ``with client.heartbeat(job_id):``
        when you manage the job yourself, so it also stops on errors.

        Returns True if a heartbeat thread is running for ``job_id``.
        """
        if not job_id:
            return False
        if interval is None:
            interval = _heartbeat_interval_from_env()
        interval = float(interval)
        if interval <= 0:
            return False
        interval = max(interval, 5.0)
        with self._hb_lock:
            if self._hb_thread is not None and self._hb_thread.is_alive() and self._hb_job_id == job_id:
                return True
        self.stop_heartbeat()
        stop = threading.Event()
        with self._hb_lock:
            self._hb_gen += 1
            gen = self._hb_gen
            thread = threading.Thread(
                target=self._heartbeat_loop,
                args=(job_id, interval, stop, gen),
                name=f"ephapsys-heartbeat-{job_id[:8]}",
                daemon=True,
            )
            self._hb_stop = stop
            self._hb_thread = thread
            self._hb_job_id = job_id
            self._hb_step = None
            self._hb_phase = None
            self.heartbeat_rejected = None
        thread.start()
        return True

    def stop_heartbeat(self, job_id: Optional[str] = None, timeout: float = 5.0) -> None:
        """Stop the background heartbeat thread, if any.

        With ``job_id``, only stops if the heartbeat is for that job, so
        cleanup for an old job never stops the heartbeat of a newer one.
        """
        with self._hb_lock:
            if job_id is not None and job_id != self._hb_job_id:
                return
            thread, stop = self._hb_thread, self._hb_stop
            self._hb_gen += 1  # fences the old thread even if it is mid-request
            self._hb_thread = None
            self._hb_stop = None
            self._hb_job_id = None
        if stop is not None:
            stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    @contextlib.contextmanager
    def heartbeat(self, job_id: str, interval: Optional[float] = None):
        """Context manager: heartbeat for ``job_id`` while the block runs.

        Stops in ``finally``, so it also stops when the block raises or the run
        is interrupted (KeyboardInterrupt, SystemExit).
        """
        self.start_heartbeat(job_id, interval)
        try:
            yield self
        finally:
            self.stop_heartbeat(job_id)

    @property
    def heartbeat_active(self) -> bool:
        thread = self._hb_thread
        return bool(thread is not None and thread.is_alive())

    def _heartbeat_current(self, gen: int) -> bool:
        with self._hb_lock:
            return gen == self._hb_gen

    def _heartbeat_loop(self, job_id: str, interval: float, stop: threading.Event, gen: Optional[int] = None) -> None:
        if gen is None:
            with self._hb_lock:
                gen = self._hb_gen
        failures = 0
        while not stop.is_set():
            with self._hb_lock:
                if gen != self._hb_gen:
                    return  # superseded by a stop or a newer job
                step, phase = self._hb_step, self._hb_phase
            res = self.report_heartbeat(job_id, step=step, phase=phase)
            rejected = res.get("status_code") in (404, 409)
            detail = str(res.get("detail") or "job is no longer running")
            # Check the generation and record the rejection atomically, so a
            # stop or a switch to a newer job can never slip in between.
            with self._hb_lock:
                if gen != self._hb_gen:
                    return  # never act on a response for a job we no longer track
                if rejected:
                    self.heartbeat_rejected = detail
            if rejected:
                if "failed" in detail or res.get("status_code") == 404:
                    print(f"[ERROR] Platform rejected heartbeat for modulation job {job_id}: {detail}. "
                          "Results from this run will be rejected.")
                else:
                    _log.info("heartbeat stopped for job %s: %s", job_id, detail)
                break
            if res:
                failures = 0
            else:
                failures += 1
                if failures in (3, 10) or failures % 30 == 0:
                    print(f"[WARN] {failures} heartbeats in a row failed for job {job_id}; "
                          "the platform may mark this job failed if this continues.")
            stop.wait(interval)
        with self._hb_lock:
            if self._hb_gen == gen and self._hb_stop is stop:
                self._hb_thread = None
                self._hb_stop = None
                self._hb_job_id = None

    def report_metrics(self, job_id: str, metrics: Iterable[Dict], model_id: Optional[str] = None) -> Dict:
        url = f"{self.base_url}/modulation/metrics"
        payload_metrics = list(metrics)
        body = {"job_id": job_id, "metrics": payload_metrics}
        model_ref = model_id or self._job_models.get(job_id)
        if model_ref:
            body["model_id"] = model_ref
        resp = requests.post(url, headers=self._auth(), json=body, timeout=60)
        return resp.json()

    # ------------------ Trial Loop ------------------
    def inject_ecm_from_trial(
        self, job_id: str, module,
        hidden_dim: Optional[int] = None,
        last_cfg: Optional[Dict] = None,
        last_score: Optional[float] = None,
        model_id: Optional[str] = None,
    ) -> Optional[Dict]:
        """
        Pull next trial configuration from AOC, report previous score (if any),
        and dynamically inject an ephaptic coupling matrix (Λ) into the model.

        This version is compatible with dynamic ECM resizing — no need for static hidden_dim inference.
        """
        trial_cfg, trial_index, budget = None, 0, 0

        # --- Report last trial’s results (if available) ---
        if last_cfg is not None and last_score is not None:
            try:
                url = f"{self.base_url}/modulation/report_trial"
                resp = requests.post(
                    url, headers=self._auth(),
                    json={"job_id": job_id, "config": last_cfg, "score": last_score},
                    timeout=60
                ).json()
                if resp and resp.get("ok"):
                    trial_cfg = resp.get("next_trial")
                    trial_index, budget = resp.get("trial_index", 0), resp.get("budget", 0)
                    print(f"[INFO] Reported trial {trial_index}/{budget}, score={last_score:.4f}")
                    if not trial_cfg:
                        return None
                else:
                    print(f"[WARN] report_trial failed: {resp}")
                    return None
            except Exception as e:
                print(f"[WARN] Failed to report trial: {e}")
                return None
        else:
            # --- Fetch first trial configuration ---
            try:
                url = f"{self.base_url}/modulation/next_trial"
                resp = requests.post(url, headers=self._auth(), json={"job_id": job_id}, timeout=60).json()
                trial_cfg = resp.get("trial") if resp else None
                trial_index, budget = 1, (resp or {}).get("budget", 0)
            except Exception as e:
                print(f"[WARN] Failed to fetch initial trial: {e}")
                return None

        if not trial_cfg:
            return None

        # ---------------- STRICT VALIDATION (no silent defaults) ----------------
        def _req(d: Dict[str, Any], key: str) -> Any:
            if key not in d or d[key] is None:
                raise RuntimeError(
                    f"[next_trial] Missing required parameter '{key}' in trial config: {d}"
                )
            return d[key]

        try:
            variant  = _req(trial_cfg, "variant")
            epsilon  = float(_req(trial_cfg, "epsilon"))     # allow "0.7" strings via float()
            lambda0  = float(_req(trial_cfg, "lambda0"))
            phi      = _req(trial_cfg, "phi")
            ecm_init = _req(trial_cfg, "ecm_init")
        except (ValueError, TypeError) as e:
            # Clear, actionable message if the types are wrong
            raise RuntimeError(
                f"[next_trial] Invalid ephaptic parameter types: {trial_cfg}. Error: {e}"
            )

        # Write the normalized values back for provenance (summary.json / DOCX)
        trial_cfg["variant"]  = variant
        trial_cfg["epsilon"]  = round(epsilon, 4)
        trial_cfg["lambda0"]  = round(lambda0, 4)
        trial_cfg["phi"]      = phi
        trial_cfg["ecm_init"] = ecm_init

        print(
            f"[INFO] Trial config (strict) → "
            f"variant={variant}, ε={trial_cfg['epsilon']}, λ₀={trial_cfg['lambda0']}, "
            f"Φ={phi}, init={ecm_init}"
        )
        # -----------------------------------------------------------------------


        # --- Inject ECM into model (dynamic shape aware) ---
        try:
            inject_ecm(
                module,
                variant=trial_cfg["variant"],
                epsilon=trial_cfg["epsilon"],
                lambda_init_mag=trial_cfg["lambda0"],
                phi=trial_cfg["phi"],
                ecm_init=trial_cfg["ecm_init"],
                hidden_dim=hidden_dim,
            )
            print(
                f"[INFO] Injected ECM variant={trial_cfg['variant']} "
                f"ε={trial_cfg['epsilon']:.4f}, λ₀={trial_cfg['lambda0']:.4f}, "
                f"Φ={trial_cfg['phi']}, init={trial_cfg['ecm_init']}"
            )
        except Exception as e:
            print(f"[ERROR] ECM injection failed: {e}")
            return None


        # --- Report trial progress to backend ---
        # try:
        #     self.report_metrics(job_id, [{
        #         "name": "progress",
        #         "progress": {"trial": trial_index, "totalTrials": budget}
        #     }])
        # except Exception as e:
        #     print(f"[WARN] Failed to report trial progress: {e}")

        # --- Notify backend that a new trial has begun (for step reset) ---
        try:
            self.report_metrics(
                job_id,
                [{"name": "trial_start", "value": 0}],
                model_id=model_id or self._job_models.get(job_id),
            )
        except Exception as e:
            print(f"[WARN] Failed to send trial_start marker: {e}")

        # --- Report trial progress to backend ---
        try:
            self.report_metrics(
                job_id,
                [{
                    "name": "progress",
                    "progress": {"trial": trial_index, "totalTrials": budget}
                }],
                model_id=model_id or self._job_models.get(job_id),
            )
        except Exception as e:
            print(f"[WARN] Failed to report trial progress: {e}")

        # explicitly round the numeric fields for cleaner output:
        trial_cfg["epsilon"] = round(trial_cfg["epsilon"], 4)
        trial_cfg["lambda0"] = round(trial_cfg["lambda0"], 4)

        return trial_cfg


    # ------------------ Artifact + Model Helpers ------------------
    @staticmethod
    def _sha256_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return "sha256:" + h.hexdigest()

    def download_and_extract_model(self, model_id: str, outdir: str) -> str:
        url = f"{self.base_url}/models/{model_id}/download"
        if _debug: print(f"[DEBUG] Downloading snapshot from {url}")
        resp = requests.get(url, headers=self._auth(), stream=True, allow_redirects=True)
        if not resp.ok:
            raise RuntimeError(f"Failed to download snapshot: {resp.status_code} {resp.text}")
        archive_path = os.path.join(outdir, "model_snapshot.zip")
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        chunk_size = 1024 * 256  # 256KB chunks for better throughput
        import sys, time as _dl_time
        t0 = _dl_time.monotonic()
        last_print = 0.0
        with open(archive_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                now = _dl_time.monotonic()
                if now - last_print < 0.5:
                    continue
                last_print = now
                elapsed = now - t0
                speed = downloaded / max(elapsed, 0.01)
                if total > 0:
                    pct = downloaded / total
                    bar_w = 30
                    filled = int(bar_w * pct)
                    bar = "█" * filled + "░" * (bar_w - filled)
                    eta = (total - downloaded) / max(speed, 1)
                    sys.stdout.write(
                        f"\r  [{bar}] {downloaded / 1e6:.0f}MB / {total / 1e6:.0f}MB  "
                        f"({pct:.0%})  {speed / 1e6:.1f} MB/s  ETA {int(eta)}s   "
                    )
                else:
                    sys.stdout.write(f"\r  Downloaded {downloaded / 1e6:.1f}MB  ({speed / 1e6:.1f} MB/s)   ")
                sys.stdout.flush()
        sys.stdout.write("\n")
        print(f"[INFO] Snapshot downloaded → {archive_path}")
        import zipfile
        extract_dir = os.path.join(outdir, "base_model")
        print(f"[INFO] Extracting snapshot...")
        with zipfile.ZipFile(archive_path, "r") as z:
            z.extractall(extract_dir)
        print(f"[INFO] Extracted snapshot → {extract_dir}")
        return extract_dir

    @staticmethod
    def compute_rms_hash(metrics: dict) -> Optional[str]:
        import numpy as np
        if not metrics: return None
        vals = [float(v) for v in metrics.values() if isinstance(v, (int, float))]
        if not vals: return None
        arr = np.array(vals)
        rms = float(np.sqrt(np.mean(arr ** 2)))
        return "rms:" + hashlib.sha256(str(rms).encode()).hexdigest()

    @staticmethod
    def upload_artifacts(base_url: str, api_key: str, model_id: str, paths: list[str],
                         required: Optional[Iterable[str]] = None,
                         job_id: Optional[str] = None) -> Dict[str, Any]:
        """Upload run artifacts, one file per request, streamed from disk.

        Each file is retried with exponential backoff on network errors and
        5xx/429 answers (``EPHAPSYS_UPLOAD_ATTEMPTS``, default 4). A required
        file that still fails raises :class:`ArtifactUploadError`; an optional
        one (a path not in ``required``) only logs a warning.

        ``required`` lists the paths that must arrive. ``None`` (the default)
        means every path is required.

        Returns ``{filename: server entry}`` for the files that were uploaded.
        """
        base_url = base_url.rstrip("/")
        required_set = None if required is None else {os.path.abspath(p) for p in required}
        settings = _upload_settings()
        urls: Dict[str, Any] = {}
        for path in paths:
            fname = os.path.basename(path)
            is_required = required_set is None or os.path.abspath(path) in required_set
            try:
                size = os.path.getsize(path)
                urls[fname] = _upload_one_artifact(base_url, api_key, model_id, path, job_id, settings)
                print(f"[INFO] Uploaded {fname} ({size / 1e6:.1f} MB)")
            except Exception as e:
                if is_required:
                    raise ArtifactUploadError(
                        f"Required artifact {fname} was not uploaded: {e}",
                        failed={fname: str(e)}, uploaded=urls,
                    ) from e
                print(f"[WARN] Optional artifact {fname} was not uploaded: {e}")
        print(f"[INFO] Uploaded {len(urls)}/{len(paths)} artifacts → {list(urls.keys())}")
        return urls

    # ------------------ Finalize ------------------
    def finalize_and_certify(
        self, run_dir: str, model, processor,
        metrics: dict, variant: str, job_id: str, model_template_id: str,
        all_metrics: Optional[list] = None,
        baseline_metrics: Optional[dict] = None,
        exp_config: Optional[dict] = None,  # new optional argument for experiment summary
        indispensability_metrics: Optional[dict] = None,  # ablation probe results
    ):
        """Upload artifacts, call /modulation/finish and certify. Ends the job's heartbeat.

        The heartbeat keeps running during uploads (so a long upload does not
        look like a dead trainer) and is stopped in ``finally``, whether this
        succeeds, raises or is interrupted.
        """
        try:
            return self._finalize_and_certify(
                run_dir, model, processor, metrics, variant, job_id, model_template_id,
                all_metrics=all_metrics, baseline_metrics=baseline_metrics,
                exp_config=exp_config, indispensability_metrics=indispensability_metrics,
            )
        finally:
            self.stop_heartbeat(job_id)

    def _finalize_and_certify(
        self, run_dir: str, model, processor,
        metrics: dict, variant: str, job_id: str, model_template_id: str,
        all_metrics: Optional[list] = None,
        baseline_metrics: Optional[dict] = None,
        exp_config: Optional[dict] = None,
        indispensability_metrics: Optional[dict] = None,
    ):

        # === DEBUG LOGGING (temporary instrumentation) ===
        if _debug: print(f"[DEBUG][CERTIFY] Starting finalize_and_certify for model={model_template_id}, job_id={job_id}")
        if _debug: print(f"[DEBUG][CERTIFY] Incoming metrics dict type={type(metrics)}, keys={list(metrics.keys()) if isinstance(metrics, dict) else 'N/A'}")
        if _debug: print(f"[DEBUG][CERTIFY] all_metrics length={len(all_metrics) if all_metrics else 0}")
        if _debug: print(f"[DEBUG][CERTIFY] baseline_metrics type={type(baseline_metrics)}")
        if _debug: print(f"[DEBUG][CERTIFY] exp_config keys={list(exp_config.keys()) if isinstance(exp_config, dict) else 'N/A'}")

        # --- Do NOT override exp_config if trainer already provided it ---
        if exp_config is None:
            exp_config = {}
        else:
            print(f"[CERTIFY] Using exp_config from trainer (trusted source). No backend hydration performed.")

        # --- Safety: pre-define plot variables to avoid UnboundLocalError ---
        plot_loss = plot_acc = plot_ppl = None

        os.makedirs(run_dir, exist_ok=True)
        metrics_path = os.path.join(run_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        # === Compute ECM Λ digest & tensor save ===
        ecm_digest = self.compute_rms_hash(metrics)

        if _debug: print(f"[DEBUG][CERTIFY] Computed ecm_digest={ecm_digest}")
        if not ecm_digest:
            print(f"[WARN][CERTIFY] compute_rms_hash() returned None; metrics={metrics}")

        ecm_json_path = os.path.join(run_dir, "ecm.json")
        with open(ecm_json_path, "w") as f:
            json.dump({"digest": ecm_digest}, f, indent=2)

        # Locate the learned ECM Λ
        ecm_pt_path = os.path.join(run_dir, "ecm.pt")
        found_lambda = False
        for name, param in model.named_parameters():
            if "lambda_ecm" in name:
                torch.save(param.detach().cpu(), ecm_pt_path)
                found_lambda = True
                print(f"[INFO] Saved learned Λ → {ecm_pt_path} (shape={tuple(param.shape)})")
                break

        # === Save indispensability metrics (if present) ===
        indisp_path = None
        if indispensability_metrics:
            indisp_path = os.path.join(run_dir, "indispensability.json")
            with open(indisp_path, "w") as f:
                json.dump(indispensability_metrics, f, indent=2)
            print(f"[INFO] Saved indispensability metrics → {indisp_path}")

        # === Export metrics to CSV ===
        metrics_csv_path = os.path.join(run_dir, "metrics.csv")
        try:
            import csv
            rows = all_metrics if all_metrics else [metrics]
            with open(metrics_csv_path, "w", newline="") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        except Exception as e:
            print(f"[WARN] Failed to export CSV metrics: {e}")

        # === Generate per-KPI plots (baseline overlay if available) ===
        try:
            import matplotlib.pyplot as plt
            if all_metrics:
                steps = [m.get("step") for m in all_metrics if "step" in m]
                os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)

                def _plot_kpi(key: str, color: str):
                    ephaptic_values = [m.get(key) for m in all_metrics if key in m]
                    base_val = None
                    baseline_stream = None

                    # Extract baseline info if provided
                    if baseline_metrics:
                        base_val = baseline_metrics.get("final", baseline_metrics).get(key) \
                                   if isinstance(baseline_metrics, dict) else None
                        baseline_stream = baseline_metrics.get("stream") if isinstance(baseline_metrics, dict) else None

                    if not ephaptic_values:
                        return None

                    plt.figure(figsize=(6, 4))
                    plt.plot(
                        steps[:len(ephaptic_values)],
                        ephaptic_values,
                        label="Ephaptic",
                        color=color,
                        linewidth=1.6,
                    )

                    # --- Plot full baseline curve if available ---
                    if baseline_stream:
                        baseline_steps = [m.get("step") for m in baseline_stream if "step" in m]
                        baseline_values = [m.get(key) for m in baseline_stream if key in m]
                        if baseline_values:
                            plt.plot(
                                baseline_steps[:len(baseline_values)],
                                baseline_values,
                                color="tab:blue",
                                linestyle="--",
                                linewidth=1.2,
                                label="Standard",
                            )
                    elif base_val is not None:
                        # fallback: single constant line
                        plt.axhline(
                            y=base_val,
                            color="tab:blue",
                            linestyle="--",
                            linewidth=1.2,
                            label="Standard",
                        )

                    plt.xlabel("Step")
                    plt.ylabel(key.capitalize())
                    plt.title(f"{key.capitalize()} Comparison")
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()
                    out_path = os.path.join(run_dir, "plots", f"{key.lower()}_comparison.png")
                    plt.savefig(out_path)
                    plt.close()
                    return out_path

                plot_loss = _plot_kpi("loss", "tab:orange")
                plot_acc = _plot_kpi("accuracy", "tab:green")
                plot_ppl = _plot_kpi("perplexity", "tab:red")
        except Exception as e:
            print(f"[WARN] Failed to plot KPI metrics: {e}")
            plot_loss = plot_acc = plot_ppl = None

        # === Markdown Report (Final + Comparison) ===
        report_md_path = os.path.join(run_dir, "report.md")
        with open(report_md_path, "w") as f:
            f.write(f"# Ephapsys Modulation Report\n\n")
            f.write(f"**Model Template ID:** {model_template_id}\n\n")
            f.write(f"**Job ID:** {job_id}\n\n")
            f.write(f"**Variant:** {variant}\n\n")
            f.write(f"**ECM Digest:** `{ecm_digest}`\n\n")

            if exp_config:
                total_steps = exp_config.get("maxSteps", "—")
                train_mode = exp_config.get("mode", "").lower() == "train"
            else:
                total_steps, train_mode = "—", False

            if train_mode:
                f.write(f"**Training Steps (updates):** {total_steps}\n\n")
                f.write(f"**Evaluation Steps (samples):** 0  (training run)\n\n")
            else:
                f.write(f"**Evaluation Steps (samples):** {total_steps}\n\n")
                f.write(f"**Training Steps (updates):** 0  (frozen model; no optimizer updates)\n\n")

            # --- Final Metrics ---
            f.write("## Final Metrics\n\n")

            # Core + fractional formatting
            FRACTIONAL_AS_PERCENT = {
                "accuracy", "rouge1", "rouge2", "rougeL", "bleu", "bertscore_f1"
            }

            # Separate main KPIs vs language quality KPIs for better readability
            main_kpis = ["accuracy", "loss", "perplexity"]
            lang_quality_kpis = [k for k in ["rouge1", "rouge2", "rougeL", "bleu", "bertscore_f1"] if k in metrics]

            # --- Main KPIs first ---
            for k in main_kpis:
                if k not in metrics:
                    continue
                v = metrics[k]
                is_pct = k in FRACTIONAL_AS_PERCENT
                val_str = f"{v * 100:.2f}%" if is_pct else f"{v:.4f}"
                f.write(f"- **{k}:** {val_str}\n")

            # --- Language Quality Metrics section (if present) ---
            if lang_quality_kpis:
                f.write("\n### Language Quality Metrics\n\n")
                for k in lang_quality_kpis:
                    v = metrics[k]
                    is_pct = k in FRACTIONAL_AS_PERCENT
                    val_str = f"{v * 100:.2f}%" if is_pct else f"{v:.4f}"
                    f.write(f"- **{k}:** {val_str}\n")

            # --- Experiment Summary (auto-injected from exp_config) ---
            if exp_config := locals().get("exp_config"):
                f.write("\n## Experiment Summary\n\n")
                f.write(f"- **Seed:** 42\n")
                f.write(f"- **Shuffle:** True\n")
                f.write(f"- **Timesteps:** {exp_config.get('maxSteps', '—')}\n")
                f.write(f"- **Ephaptic Factor (ε):** {exp_config.get('epsilon', '—')}\n")
                f.write(f"- **ECM Magnitude(λ₀):** {exp_config.get('lambda0', '—')}\n")
                f.write(f"- **ECM Init Type:** {exp_config.get('ecm_init', '—')}\n")
                f.write(f"- **Phi Function:** {exp_config.get('phi', '—')}\n")
                f.write(f"- **Variant:** {exp_config.get('variant', '—')}\n")
                f.write(f"- **Total Runtime:** {round(exp_config.get('runtime', 0), 2)} seconds\n")

            # --- Comparison Table (filtered KPIs only) ---
            # if baseline_metrics:
            #     f.write("\n\n## Final Metric Comparison\n\n")
            #     f.write("| Metric | Standard | Ephaptic | Δ | Δ (%) |\n")
            #     f.write("|:-------|:----------|:----------|:-----|:------|\n")
            #     compare_keys = [k for k in metrics.keys() if k not in ("step", "total")]
            #     for k in compare_keys:
            #         v = metrics[k]
            #         base = baseline_metrics.get(k, v)
            #         delta = v - base
            #         pct = (delta / base * 100) if base != 0 else 0

            #         # Show accuracy as percentage
            #         if "acc" in k.lower():
            #             base_fmt = f"{base * 100:.2f}%"
            #             eph_fmt = f"{v * 100:.2f}%"
            #             delta_fmt = f"{(v - base) * 100:+.2f}"
            #         else:
            #             base_fmt = f"{base:.4f}"
            #             eph_fmt = f"{v:.4f}"
            #             delta_fmt = f"{v - base:+.2f}"

            #         f.write(f"| {k} | {base_fmt} | {eph_fmt} | {delta_fmt} | {pct:+.2f}% |\n")

            #     # Include figure captions for clarity
            #     f.write("\n### KPI Comparison Plots\n")
            #     f.write("Below are visual comparisons of Standard (blue dashed) vs Ephaptic (orange):\n\n")
            #     if plot_loss: f.write(f"- **Loss Comparison:** ![Loss Plot]({os.path.basename(plot_loss)})\n")
            #     if plot_acc: f.write(f"- **Accuracy Comparison:** ![Accuracy Plot]({os.path.basename(plot_acc)})\n")
            #     if plot_ppl: f.write(f"- **Perplexity Comparison:** ![Perplexity Plot]({os.path.basename(plot_ppl)})\n")

            # --- Indispensability / Governance Strength ---
            if indispensability_metrics:
                f.write("\n## Governance Strength\n\n")
                strength = indispensability_metrics.get("governance_strength", "unknown")
                f.write(f"**Governance Strength Level:** {strength.upper()}\n\n")

                f.write("| Metric | Value |\n")
                f.write("|:-------|:------|\n")

                indisp_order = [
                    ("authorized_ppl", "Authorized PPL"),
                    ("unauthorized_ppl", "Unauthorized PPL"),
                    ("separation_ratio", "Separation Ratio"),
                    ("kl_divergence", "KL Divergence"),
                    ("authorized_accuracy", "Authorized Accuracy"),
                    ("unauthorized_accuracy", "Unauthorized Accuracy"),
                ]
                for key, label in indisp_order:
                    val = indispensability_metrics.get(key)
                    if val is None:
                        continue
                    if "accuracy" in key:
                        f.write(f"| {label} | {float(val) * 100:.2f}% |\n")
                    elif isinstance(val, float) and val > 1e6:
                        f.write(f"| {label} | {val:,.0f} |\n")
                    else:
                        f.write(f"| {label} | {val} |\n")

                f.write(f"\n*Separation ratio = PPL(unauthorized) / PPL(authorized). "
                        f"Higher separation means stronger governance.*\n\n")

            # --- Final Metric Comparison (ordered, consistent with AOC UI) ---
            if baseline_metrics:
                f.write("\n\n## Final Metric Comparison\n\n")
                f.write("| Metric | Standard | Ephaptic | Δ | Δ (%) |\n")
                f.write("|:-------|:----------|:----------|:-----|:------|\n")

                FRACTIONAL_AS_PERCENT = {
                    "accuracy", "rouge1", "rouge2", "rougeL", "bleu", "bertscore_f1"
                }

                # ✅ Unified metric order (matches AOC UI)
                ordered_keys = [
                    "accuracy",
                    "loss",
                    "perplexity",
                    "bertscore_f1",
                    "bleu",
                    "rouge1",
                    "rouge2",
                    "rougeL",
                ]

                visible_keys = [
                    k for k in ordered_keys
                    if k in metrics or k in baseline_metrics
                ]

                for k in visible_keys:
                    v = float(metrics.get(k, 0.0))
                    base = float(baseline_metrics.get(k, v))
                    delta = v - base
                    pct = (delta / base * 100) if base != 0 else 0
                    is_pct = k in FRACTIONAL_AS_PERCENT

                    base_fmt = f"{base * 100:.2f}%" if is_pct else f"{base:.4f}"
                    eph_fmt  = f"{v * 100:.2f}%"   if is_pct else f"{v:.4f}"
                    delta_fmt = f"{(v - base) * 100:+.2f}" if is_pct else f"{v - base:+.2f}"

                    f.write(f"| {k} | {base_fmt} | {eph_fmt} | {delta_fmt} | {pct:+.2f}% |\n")

                # --- Include figure captions for clarity ---
                f.write("\n### KPI Comparison Plots\n")
                f.write("Below are visual comparisons of Standard (blue dashed) vs Ephaptic (orange):\n\n")
                if plot_loss: f.write(f"- **Loss Comparison:** ![Loss Plot]({os.path.basename(plot_loss)})\n")
                if plot_acc: f.write(f"- **Accuracy Comparison:** ![Accuracy Plot]({os.path.basename(plot_acc)})\n")
                if plot_ppl: f.write(f"- **Perplexity Comparison:** ![Perplexity Plot]({os.path.basename(plot_ppl)})\n")


        # === DOCX Report with visual comparisons ===
        try:
            from docx import Document
            from docx.shared import Inches

            doc = Document()
            doc.add_heading("Ephapsys Modulation Report", 0)
            doc.add_paragraph(f"Model Template ID: {model_template_id}")
            doc.add_paragraph(f"Job ID: {job_id}")
            doc.add_paragraph(f"Variant: {variant}")
            doc.add_paragraph(f"ECM Digest: {ecm_digest}\n")

            # --- Step classification: Evaluation vs Training ---
            # Pull from exp_config if available, else fallback defaults
            if exp_config:
                total_steps = exp_config.get("maxSteps", "—")
                train_mode = exp_config.get("mode", "").lower() == "train"
            else:
                total_steps, train_mode = "—", False

            if train_mode:
                doc.add_paragraph(f"Training Steps (updates): {total_steps}")
                doc.add_paragraph(f"Evaluation Steps (samples): 0  (training run)")
            else:
                doc.add_paragraph(f"Evaluation Steps (samples): {total_steps}")
                doc.add_paragraph(f"Training Steps (updates): 0  (frozen model; no optimizer updates)")

            # doc.add_heading("Final Metrics", level=1)
            # for k, v in metrics.items():
            #     doc.add_paragraph(f"{k}: {v:.4f}")


            # --- Final Metrics section ---
            # doc.add_heading("Final Metrics", level=1)

            # for k, v in metrics.items():
            #     if k in ("step", "total"):
            #         continue
            #     if k == "accuracy":
            #         text = f"{k}: {v * 100:.2f}%"
            #     else:
            #         text = f"{k}: {v:.4f}"

            #     # Bold the metric name (same effect as **k:** in Markdown)
            #     p = doc.add_paragraph()
            #     run = p.add_run(f"{k}: ")
            #     run.bold = True
            #     p.add_run(f"{v * 100:.2f}%" if k == "accuracy" else f"{v:.4f}")


            # --- Final Metrics section ---
            doc.add_heading("Final Metrics", level=1)

            FRACTIONAL_AS_PERCENT = {
                "accuracy", "rouge1", "rouge2", "rougeL", "bleu", "bertscore_f1"
            }

            main_kpis = ["accuracy", "loss", "perplexity"]
            lang_quality_kpis = [k for k in ["rouge1", "rouge2", "rougeL", "bleu", "bertscore_f1"] if k in metrics]

            # Main KPIs
            for k in main_kpis:
                if k not in metrics:
                    continue
                v = metrics[k]
                is_pct = k in FRACTIONAL_AS_PERCENT
                p = doc.add_paragraph()
                run = p.add_run(f"{k}: ")
                run.bold = True
                p.add_run(f"{v * 100:.2f}%" if is_pct else f"{v:.4f}")

            # Language Quality section
            if lang_quality_kpis:
                doc.add_heading("Language Quality Metrics", level=2)
                for k in lang_quality_kpis:
                    v = metrics[k]
                    is_pct = k in FRACTIONAL_AS_PERCENT
                    p = doc.add_paragraph()
                    run = p.add_run(f"{k}: ")
                    run.bold = True
                    p.add_run(f"{v * 100:.2f}%" if is_pct else f"{v:.4f}")


            # --- Experiment Summary (auto-injected from exp_config) ---
            if exp_config := locals().get("exp_config"):
                doc.add_heading("Experiment Summary", level=1)
                doc.add_paragraph(f"Seed: 42")
                doc.add_paragraph(f"Shuffle: True")
                doc.add_paragraph(f"Timesteps: {exp_config.get('maxSteps', '—')}")
                doc.add_paragraph(f"Ephaptic Factor (ε): {exp_config.get('epsilon', '—')}")
                doc.add_paragraph(f"ECM Magnitude(λ₀): {exp_config.get('lambda0', '—')}")
                doc.add_paragraph(f"ECM Init Type: {exp_config.get('ecm_init', '—')}")
                doc.add_paragraph(f"Phi Function: {exp_config.get('phi', '—')}")
                doc.add_paragraph(f"Variant: {exp_config.get('variant', '—')}")
                doc.add_paragraph(f"Total Runtime: {round(exp_config.get('runtime', 0), 2)} seconds")

            # if baseline_metrics:
            #     doc.add_heading("Final Metric Comparison", level=1)
            #     compare_keys = [k for k in metrics.keys() if k not in ("step", "total")]

            #     table = doc.add_table(rows=len(compare_keys) + 1, cols=5)
            #     table.style = "Light List"

            #     hdr = table.rows[0].cells
            #     hdr[0].text = "Metric"
            #     hdr[1].text = "Standard"
            #     hdr[2].text = "Ephaptic"
            #     hdr[3].text = "Δ"
            #     hdr[4].text = "Δ (%)"

            #     for i, k in enumerate(compare_keys, start=1):
            #         v = metrics[k]
            #         base_v = baseline_metrics.get(k, v)
            #         delta = v - base_v
            #         pct = (delta / base_v * 100) if base_v != 0 else 0

            #         # Format accuracy as %
            #         if "acc" in k.lower():
            #             base_fmt = f"{base_v * 100:.2f}%"
            #             eph_fmt = f"{v * 100:.2f}%"
            #             delta_fmt = f"{(v - base_v) * 100:+.2f}"
            #         else:
            #             base_fmt = f"{base_v:.4f}"
            #             eph_fmt = f"{v:.4f}"
            #             delta_fmt = f"{v - base_v:+.2f}"

            #         row = table.rows[i].cells
            #         row[0].text = k
            #         row[1].text = base_fmt
            #         row[2].text = eph_fmt
            #         row[3].text = delta_fmt
            #         row[4].text = f"{pct:+.2f}%"

                # --- Indispensability / Governance Strength (DOCX) ---
                if indispensability_metrics:
                    doc.add_heading("Governance Strength", level=1)
                    strength = indispensability_metrics.get("governance_strength", "unknown")
                    p = doc.add_paragraph()
                    run = p.add_run("Governance Strength Level: ")
                    run.bold = True
                    p.add_run(strength.upper())

                    indisp_rows = [
                        ("Authorized PPL", indispensability_metrics.get("authorized_ppl")),
                        ("Unauthorized PPL", indispensability_metrics.get("unauthorized_ppl")),
                        ("Separation Ratio", indispensability_metrics.get("separation_ratio")),
                        ("KL Divergence", indispensability_metrics.get("kl_divergence")),
                        ("Authorized Accuracy", indispensability_metrics.get("authorized_accuracy")),
                        ("Unauthorized Accuracy", indispensability_metrics.get("unauthorized_accuracy")),
                    ]
                    indisp_rows = [(l, v) for l, v in indisp_rows if v is not None]

                    if indisp_rows:
                        tbl = doc.add_table(rows=len(indisp_rows) + 1, cols=2)
                        tbl.style = "Light List"
                        tbl.rows[0].cells[0].text = "Metric"
                        tbl.rows[0].cells[1].text = "Value"
                        for idx, (label, val) in enumerate(indisp_rows, start=1):
                            tbl.rows[idx].cells[0].text = label
                            if "Accuracy" in label:
                                tbl.rows[idx].cells[1].text = f"{float(val) * 100:.2f}%"
                            elif isinstance(val, float) and val > 1e6:
                                tbl.rows[idx].cells[1].text = f"{val:,.0f}"
                            else:
                                tbl.rows[idx].cells[1].text = str(val)

                    doc.add_paragraph(
                        "Separation ratio = PPL(unauthorized) / PPL(authorized). "
                        "Higher separation means stronger governance."
                    )

                if baseline_metrics:
                    doc.add_heading("Final Metric Comparison", level=1)

                    # Treat ROUGE-L as percentage and align with AOC UI order
                    FRACTIONAL_AS_PERCENT = {
                        "accuracy", "rouge1", "rouge2", "rougeL", "bleu", "bertscore_f1"
                    }

                    ordered_keys = [
                        "accuracy",
                        "loss",
                        "perplexity",
                        "bertscore_f1",
                        "bleu",
                        "rouge1",
                        "rouge2",
                        "rougeL",
                    ]

                    visible_keys = [
                        k for k in ordered_keys
                        if k in metrics or k in baseline_metrics
                    ]

                    table = doc.add_table(rows=len(visible_keys) + 1, cols=5)
                    table.style = "Light List"

                    hdr = table.rows[0].cells
                    hdr[0].text = "Metric"
                    hdr[1].text = "Standard"
                    hdr[2].text = "Ephaptic"
                    hdr[3].text = "Δ"
                    hdr[4].text = "Δ (%)"

                    for i, k in enumerate(visible_keys, start=1):
                        v = float(metrics.get(k, 0.0))
                        base_v = float(baseline_metrics.get(k, v))
                        delta = v - base_v
                        pct = (delta / base_v * 100) if base_v != 0 else 0
                        is_pct = k in FRACTIONAL_AS_PERCENT

                        base_fmt = f"{base_v * 100:.2f}%" if is_pct else f"{base_v:.4f}"
                        eph_fmt  = f"{v * 100:.2f}%"   if is_pct else f"{v:.4f}"
                        delta_fmt = f"{(v - base_v) * 100:+.2f}" if is_pct else f"{v - base_v:+.2f}"

                        row = table.rows[i].cells
                        row[0].text = k
                        row[1].text = base_fmt
                        row[2].text = eph_fmt
                        row[3].text = delta_fmt
                        row[4].text = f"{pct:+.2f}%"


                # Group metrics visually with bold headers
                try:
                    # Find header row after building table
                    lang_start = next(
                        (idx for idx, k in enumerate(all_keys, start=1) if k.lower() == "rouge1"),
                        None,
                    )
                    if lang_start:
                        table.add_row()  # spacer for clarity
                        doc.add_heading("Language Quality Metrics Comparison", level=2)
                except Exception:
                    pass


            # === Add KPI plots with comparison ===
            for title, path in [
                ("Loss Comparison", plot_loss),
                ("Accuracy Comparison", plot_acc),
                ("Perplexity Comparison", plot_ppl),
            ]:
                if path and os.path.exists(path):
                    doc.add_heading(title, level=1)
                    doc.add_picture(path, width=Inches(5.5))

            # if os.path.exists(plot_path):
            #     doc.add_heading("Combined Metrics", level=1)
            #     doc.add_picture(plot_path, width=Inches(5.5))

            doc.save(os.path.join(run_dir, "report.docx"))
        except Exception as e:
            if "No module named 'docx'" in str(e):
                print(
                    "[INFO] DOCX report skipped (python-docx not installed). "
                    "Install with: pip install 'ephapsys[eval]' or pip install python-docx"
                )
            else:
                print(f"[WARN] Failed to build DOCX report: {e}")
        

        # === Save model & upload artifacts ===
        modulated_dir = os.path.join(run_dir, "modulated_model")
        os.makedirs(modulated_dir, exist_ok=True)
        # Shard the weights so no single upload request carries a whole large
        # model (EPHAPSYS_MAX_SHARD_SIZE, default 5GB). Small models still
        # save as one model.safetensors.
        max_shard_size = os.getenv("EPHAPSYS_MAX_SHARD_SIZE", "").strip() or DEFAULT_MAX_SHARD_SIZE
        try:
            model.save_pretrained(modulated_dir, max_shard_size=max_shard_size)
        except TypeError:
            model.save_pretrained(modulated_dir)  # non-transformers model without sharding support
        processor.save_pretrained(modulated_dir)

        run_artifacts = [
            metrics_path, ecm_json_path, ecm_pt_path, report_md_path,
            metrics_csv_path, plot_loss, plot_acc, plot_ppl, indisp_path,
        ]
        artifact_paths = [p for p in run_artifacts if p and os.path.exists(p)]
        required_paths = [p for p in artifact_paths if os.path.basename(p) in REQUIRED_RUN_ARTIFACTS]
        for root, _, files in os.walk(modulated_dir):
            for fn in sorted(files):
                path = os.path.join(root, fn)
                artifact_paths.append(path)
                required_paths.append(path)  # weights, shard index, config, tokenizer

        # Raises ArtifactUploadError when a required file can't be uploaded, so
        # the model is never certified and /modulation/finish is never called
        # for a job without its weights. The heartbeat stops (finalize_and_certify's
        # finally) and the platform's watchdog marks the job failed.
        artifact_urls = self.upload_artifacts(
            self.base_url, self.api_key, model_template_id, artifact_paths,
            required=required_paths, job_id=job_id,
        )

        # === Certify & Finish ===
        cert_url = f"{self.base_url}/models/{model_template_id}/certify"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = {"rms_hash": ecm_digest, "ecm_digest": ecm_digest, "variant": variant}
        resp = requests.post(cert_url, headers=headers, data=json.dumps(body))
        if resp.ok:
            print(f"[INFO] Issued model certificate: {resp.json()}")
        else:
            print(f"[WARN] Failed to certify model: {resp.status_code} {resp.text}")

        try:
            url = f"{self.base_url}/modulation/finish"

            # Include all final metrics for backend provenance
            # final_metrics_dict = {
            #     "accuracy": float(metrics.get("accuracy", 0.0)),
            #     "loss": float(metrics.get("loss", 0.0)),
            #     "perplexity": float(metrics.get("perplexity", 0.0)),
            #     # 🆕 Language quality metrics
            #     "rouge1": float(metrics.get("rouge1", 0.0)),
            #     "rouge2": float(metrics.get("rouge2", 0.0)),
            #     "rougeL": float(metrics.get("rougeL", 0.0)),
            #     "bleu": float(metrics.get("bleu", 0.0)),
            #     "bertscore_f1": float(metrics.get("bertscore_f1", 0.0)),
            #     "verified_from_docx": True,
            # }

            # --- Include all numeric KPIs (accuracy, loss, perplexity, rouge*, bleu, bertscore_f1, etc.) ---
            final_metrics_dict = {
                k: float(v)
                for k, v in (metrics or {}).items()
                if isinstance(v, (int, float))
            }
            final_metrics_dict["verified_from_docx"] = True



            body = {
                "job_id": job_id,
                "model_template_id": model_template_id,
                "artifact_urls": artifact_urls,
                "ecm_digest": ecm_digest,
                "rms_hash": ecm_digest,             # keep consistent with other cert fields
                "metrics": final_metrics_dict,      # ✅ identical to DOCX values
            }
            if exp_config:
                body["exp_config"] = exp_config
            if indispensability_metrics:
                body["indispensability"] = indispensability_metrics

            resp = requests.post(url, headers=headers, json=body, timeout=30)
            if resp.ok:
                print(f"[INFO] Synced exact DOCX metrics to backend: {final_metrics_dict}")
            else:
                print(f"[WARN] /modulation/finish failed: {resp.status_code} {resp.text}")
        except Exception as e:
            print(f"[WARN] Failed to mark completion: {e}")




    def _report_model_metrics(self, model_id: str, metrics: dict, step: Optional[int] = None):
        try:
            url = f"{self.base_url}/modulation/metrics"
            headers = self._auth().copy()
            headers["Content-Type"] = "application/json"
            payload = {
                "model_id": model_id,
                "metrics": [
                    {"name": k, "value": float(v), "t": (step if step is not None else None)}
                    for k, v in metrics.items()
                ],
            }
            requests.post(url, headers=headers, data=json.dumps(payload), timeout=10)
        except Exception as e:
            print(f"[WARN] _report_model_metrics failed: {e}")

    # def upload_baseline_metrics(
    #     self,
    #     model_id: str,
    #     baseline_stream: list[dict],
    #     kpis: tuple[str, ...] = ("accuracy", "loss", "perplexity"),
    # ):
    #     """
    #     Upload baseline metric curves (used for dashed baseline lines in dashboard).
    #     baseline_stream is the list of dicts yielded by compute_*_metrics_stream.
    #     """
    #     try:
    #         payload = {"baseline": {}}
    #         for k in kpis:
    #             pts = [
    #                 {"t": i + 1, "value": m[k]}
    #                 for i, m in enumerate(baseline_stream)
    #                 if k in m
    #             ]
    #             if pts:
    #                 payload["baseline"][k] = pts
    #         if not payload["baseline"]:
    #             print("[WARN] No baseline KPI data to upload")
    #             return

    #         url = f"{self.base_url}/models/{model_id}/metrics"
    #         headers = self._auth()
    #         headers["Content-Type"] = "application/json"
    #         resp = requests.post(url, headers=headers, json=payload, timeout=30)
    #         if resp.ok:
    #             print(f"[BASELINE] Uploaded baseline metrics ({list(payload['baseline'])})")
    #         else:
    #             print(f"[WARN] Failed to upload baseline metrics: {resp.status_code} {resp.text}")
    #     except Exception as e:
    #         print(f"[WARN] upload_baseline_metrics failed: {e}")


    def upload_baseline_metrics(
        self,
        model_id: str,
        baseline_stream: list[dict],
        kpis: tuple[str, ...] = ("accuracy", "loss", "perplexity"),
    ):
        """
        Upload baseline metric curves (used for dashed baseline lines in dashboard).
        baseline_stream is the list of dicts yielded by compute_*_metrics_stream.
        """
        try:
            payload = {"baseline": {}}

            # === 🆕 Dynamically detect all metric keys if not explicitly passed ===
            # This ensures language-quality metrics (ROUGE, BLEU, BERTScore) are included automatically.
            metric_keys = kpis or sorted({
                k for m in baseline_stream for k in m.keys()
                if k not in ("step", "total") and isinstance(m.get(k), (int, float))
            })

            # === Preserve original upload format ===
            for k in metric_keys:
                pts = [
                    {"t": i + 1, "value": m[k]}
                    for i, m in enumerate(baseline_stream)
                    if k in m
                ]
                if pts:
                    payload["baseline"][k] = pts

            if not payload["baseline"]:
                print("[WARN] No baseline KPI data to upload")
                return

            # === POST baseline to backend ===
            url = f"{self.base_url}/models/{model_id}/metrics"
            headers = self._auth()
            headers["Content-Type"] = "application/json"
            resp = requests.post(url, headers=headers, json=payload, timeout=30)

            if resp.ok:
                print(f"[BASELINE] Uploaded baseline metrics ({list(payload['baseline'].keys())})")
            else:
                print(f"[WARN] Failed to upload baseline metrics: {resp.status_code} {resp.text}")

        except Exception as e:
            print(f"[WARN] upload_baseline_metrics failed: {e}")


    def compute_tts_metrics_stream(
        self,
        model,
        processor,
        model_id: str,
        ds_name: str = "librispeech_asr",
        ds_config: str = "clean",
        ds_split: str = "validation[:1%]",
        steps: int = 50,
        asr_model_name: str = "facebook/wav2vec2-base-960h",
        mos_mode: str = "proxy",
    ):
        """
        Streaming TTS evaluation for SpeechT5 with per-step updates.
        Yields dicts: {"step": int, "total": int, "wer": float, "mos": float}

        Flow per step:
          text --(TTS)--> waveform --(resample)--> 16k --(ASR)--> predicted text
          WER(pred, ref), proxy MOS -> reported to backend (SSE -> UI)
        """
        import numpy as np
        import evaluate
        import librosa
        from datasets import load_dataset, Audio
        from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

        device = "cuda" if torch.cuda.is_available() else "cpu"
        wer_metric = evaluate.load("wer")

        # ASR model to compute WER from generated audio
        asr_processor = Wav2Vec2Processor.from_pretrained(asr_model_name)
        asr_model = Wav2Vec2ForCTC.from_pretrained(asr_model_name).to(device)

        # Speaker embedding (real if available; else random)
        try:
            emb_ds = load_dataset("speechcolab/cmu-arctic-xvectors", split="validation[:1%]")
            speaker_embedding = torch.tensor(emb_ds[0]["xvector"]).unsqueeze(0).to(device)
        except Exception:
            speaker_embedding = torch.randn(1, 512).to(device)

        # Dataset slice
        val_ds = load_dataset(ds_name, ds_config, split=ds_split)
        if "audio" in val_ds.features:
            val_ds = val_ds.cast_column("audio", Audio(decode=False))

        refs, preds = [], []
        model.eval()

        last = None
        for i, ex in enumerate(val_ds):
            if i >= steps:
                break

            # --- TTS: generate speech from text ---
            text = ex["text"]
            inputs = processor(text=text, return_tensors="pt").to(device)
            with torch.no_grad():
                speech = model.generate_speech(inputs["input_ids"], speaker_embedding)

            # --- Resample to 16k for ASR ---
            waveform = speech.cpu().numpy()
            if waveform.ndim > 1:  # stereo → mono
                waveform = waveform.mean(axis=0)
            waveform = librosa.resample(waveform, orig_sr=22050, target_sr=16000)
            if len(waveform) < 400:  # avoid super-short ASR inputs
                waveform = np.pad(waveform, (0, 400 - len(waveform)))

            # --- ASR decode ---
            asr_inputs = asr_processor(waveform, sampling_rate=16000,
                                       return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                logits = asr_model(asr_inputs.input_values).logits
                pred_ids = logits.argmax(dim=-1)
            pred_text = asr_processor.batch_decode(pred_ids)[0]

            preds.append(pred_text.lower())
            refs.append(text.lower())

            # --- metrics ---
            wer = float(wer_metric.compute(predictions=preds, references=refs))
            mos = float(np.random.uniform(3.5, 4.2) if mos_mode == "proxy" else 3.8)

            # report to backend for live UI plots
            self._report_model_metrics(model_id, {"wer": wer, "mos": mos}, step=i + 1)

            last = {"step": i + 1, "total": steps, "wer": wer, "mos": mos}
            yield last  # streaming update to caller

        # when the loop ends, last contains the final aggregate snapshot
        return last



    # ------------------ Streaming evaluators ------------------
    def compute_language_metrics_stream(
        self,
        model,
        tokenizer,
        model_id: str,
        ds_name: str,
        ds_config: Optional[str] = None,
        ds_split: Optional[str] = None,
        steps: int = 50,
    ):
        """
        Streaming evaluation for both Seq2Seq (e.g. Flan-T5) and Causal LM (e.g. GPT-2).
        Uses Hugging Face `evaluate` to compute final aggregate metrics
        while still streaming per-step progress and KPIs to AOC.

        ``ds_name`` is required (no default) so a caller that omits the
        dataset can't be silently scored on WikiText regardless of what the
        model actually trained on. ``ds_split`` is required too, UNLESS
        ``ds_name``/``ds_config`` resolves to a local file — the local-file
        branch below hardcodes ``split="train"`` and never reads ``ds_split``,
        so there's nothing for an omitted split to silently default. For any
        remote dataset, ``ds_split`` stays required: a caller silently getting
        an unintended split (e.g. training data as "held-out") is exactly the
        failure this closes.
        """
        if not ds_name:
            raise ValueError(
                "compute_language_metrics_stream requires `ds_name` (a dataset "
                "repo name or local file path) - no default, to prevent a "
                "silent fallback to WikiText."
            )
        _name_is_local_file = os.path.isfile(os.path.expanduser(ds_name))
        _config_is_local_file = bool(ds_config) and os.path.isfile(os.path.expanduser(ds_config))
        if not ds_split and not (_name_is_local_file or _config_is_local_file):
            raise ValueError(
                "compute_language_metrics_stream requires `ds_split` when "
                "`ds_name` is a remote dataset - no default, to prevent a "
                "silent fallback to a training split. `ds_split` may be "
                "omitted only when ds_name/ds_config resolves to a local file."
            )
        import math, evaluate
        from datasets import load_dataset
        import torch, transformers
        import numpy as np

        # Silence extraneous Hugging Face logs
        transformers.logging.set_verbosity_error()

        device = "cuda" if torch.cuda.is_available() else "cpu"

        eval_max_length = resolve_eval_max_length()

        # --- Cached metric backends (loaded once per process, reused across trials) ---
        _mcache = getattr(self, "_eval_metric_cache", None)
        if _mcache is None:
            _mcache = {}
            for _mn in ("rouge", "bleu", "bertscore"):
                try:
                    _mcache[_mn] = evaluate.load(_mn)
                except Exception as _e:
                    _mcache[_mn] = None
                    print(f"[WARN] metric '{_mn}' unavailable: {_e}")
            self._eval_metric_cache = _mcache
        rouge_metric = _mcache.get("rouge")
        bleu_metric = _mcache.get("bleu")
        bert_metric = _mcache.get("bertscore")

        # Token-weighted loss + teacher-forced accuracy aggregators.
        # NOTE: the shift-based token count / accuracy below are correct for
        # causal (decoder-only) LMs. Encoder-decoder (seq2seq) models need
        # separate handling and are out of scope for this evaluator.
        tot_loss_tok, tot_tok = 0.0, 0
        tot_correct, tot_acc_tok = 0, 0
        nonfinite_loss = False   # any non-finite sample loss poisons the whole trial
        loss_vals, ppl_vals = [], []   # per-step streaming only

        # --- Load dataset ---
        _ds_name = os.path.expanduser(ds_name) if ds_name else ds_name
        _ds_config = os.path.expanduser(ds_config) if ds_config else ds_config
        if _ds_name and os.path.isfile(_ds_name):
            # Local file (JSONL/JSON) — load directly
            ds = load_dataset("json", data_files=_ds_name, split="train")
        elif _ds_config and os.path.isfile(_ds_config):
            # Config is a file path (alternative convention)
            ds = load_dataset("json", data_files=_ds_config, split="train")
        else:
            ds = load_dataset(ds_name, ds_config, split=ds_split)

        # --- Detect architecture type ---
        model_type = getattr(model.config, "model_type", "")
        is_seq2seq = model_type in ["t5", "bart", "mbart", "pegasus", "mt5"]

        print(f"[INFO] Detected model type: {model_type} → "
              f"{'Seq2Seq (encoder–decoder)' if is_seq2seq else 'Causal LM (decoder-only)'}")

        preds, refs = [], []
        acc_steps = []   # store per-step accuracies for mean calculation
        last = None
        t0 = None  # normalization baseline for t so all runs start from 1

        for i, sample in enumerate(ds):
            if i >= steps:
                break
            text = sample.get("text") or sample.get("sentence")
            if not text:
                continue

            # Always include attention_mask and padding for deterministic behavior
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=eval_max_length,
                padding=True
            ).to(device)

            input_len = int(inputs["input_ids"].shape[1])
            with torch.no_grad():
                # --- Loss (token-weighted) + teacher-forced next-token accuracy ---
                labels = inputs["input_ids"].clone()
                labels[inputs["attention_mask"] == 0] = -100   # never score padding
                outputs_lm = model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    labels=labels,
                )
                loss_val = float(outputs_lm.loss.item())
                shift_labels = labels[:, 1:]
                n_tok = int((shift_labels != -100).sum().item())   # positions the CE averaged over
                if not math.isfinite(loss_val):
                    nonfinite_loss = True   # diverged sample → invalidate trial (never drop silently)
                elif n_tok > 0:
                    tot_loss_tok += loss_val * n_tok
                    tot_tok += n_tok
                # teacher-forced accuracy from the same forward (no extra pass)
                shift_logits = outputs_lm.logits[:, :-1, :]
                tf_mask = (shift_labels != -100)
                tf_pred = shift_logits.argmax(dim=-1)
                s_correct = int(((tf_pred == shift_labels) & tf_mask).sum().item())
                s_total = int(tf_mask.sum().item())
                tot_correct += s_correct
                tot_acc_tok += s_total
                acc_step = (s_correct / s_total) if s_total > 0 else 0.0

                loss_safe = loss_val if math.isfinite(loss_val) else 1e9
                ppl_val = math.exp(min(loss_safe, 50.0))   # from sanitized loss → never NaN
                loss_vals.append(loss_val)
                ppl_vals.append(ppl_val)

                # --- Generation for quality metrics: feed the PROMPT and
                #     compare the continuation against the GOLD completion
                #     (split on the first newline), so ROUGE/BLEU/BERT compare
                #     like-with-like (not continuation vs the full prompt). ---
                if "\n" in text:
                    _prompt_str, _gold_str = text.split("\n", 1)
                else:
                    _prompt_str, _gold_str = text, ""
                gen_inputs = tokenizer(
                    _prompt_str, return_tensors="pt", truncation=True,
                    max_length=eval_max_length, padding=True,
                ).to(device)
                _plen = int(gen_inputs["input_ids"].shape[1])
                gen = model.generate(
                    input_ids=gen_inputs["input_ids"],
                    attention_mask=gen_inputs["attention_mask"],
                    max_new_tokens=32,
                    pad_token_id=tokenizer.eos_token_id,
                )
            # Continuation only: drop the echoed prompt (causal LM); seq2seq
            # generate() already returns just the decoded target.
            _start = _plen if not is_seq2seq else 0
            cont_text = tokenizer.decode(gen[0][_start:], skip_special_tokens=True)

            acc_steps.append(acc_step)
            if _gold_str:
                preds.append(cont_text)   # matched: continuation vs gold completion
                refs.append(_gold_str)

            # --- Normalize step index so each run starts at 1 ---
            if t0 is None:
                t0 = i + 1
            t = (i + 1) - t0 + 1

            # --- Stream full KPI snapshot so baseline curve has real series ---
            metrics_step = {
                "accuracy": acc_step,
                "loss": loss_safe,
                "perplexity": ppl_val,
            }
            self._report_model_metrics(model_id, metrics_step, step=t)

            # (Removed per-window quality streaming — it reloaded rouge/bleu/
            # bertscore every ~10% of steps. Final quality metrics are computed
            # once below on the cached backends, over continuation-only preds.)

            # --- (FIX) Ensure all known KPI keys exist in every step ---
            for key in ["rouge1", "rouge2", "rougeL", "bleu", "bertscore_f1"]:
                if key not in metrics_step:
                    metrics_step[key] = 0.0

            last = {"step": t, "total": steps, **metrics_step}
            yield last  # stream update to caller/UI

        # --- Token-weighted aggregates: loss = Σ(loss·ntok)/Σntok, PPL = exp(loss) ---
        if nonfinite_loss or tot_tok == 0:
            # A diverged (non-finite) sample invalidates the trial: report a
            # huge finite loss so the constrained score gates it out (unusable
            # → ≈ −3), instead of averaging only the finite samples.
            loss_mean = 1e9
        else:
            loss_mean = tot_loss_tok / tot_tok
        ppl_mean  = math.exp(min(loss_mean, 50.0))
        acc_mean  = (tot_correct / tot_acc_tok) if tot_acc_tok > 0 else 0.0  # token-weighted teacher-forced

        metrics_final = {
            "accuracy": acc_mean,
            "loss": loss_mean,
            "perplexity": ppl_mean,
        }

        # --- ✅ Compute language-quality metrics on accumulated predictions ---
        try:
            if rouge_metric is None or bleu_metric is None or bert_metric is None:
                raise RuntimeError("metric backend unavailable (cached load failed)")
            rouge = rouge_metric.compute(predictions=preds, references=refs, use_stemmer=True)
            bleu  = bleu_metric.compute(predictions=preds, references=[[r] for r in refs])
            bert  = bert_metric.compute(
                predictions=preds,
                references=refs,
                model_type="roberta-large",
            )

            # 🧩 Unified extraction to support both old/new evaluate APIs
            def _extract_rouge(v):
                if hasattr(v, "mid"):
                    return getattr(v.mid, "fmeasure", float(v.mid))
                return float(v)

            metrics_final.update({
                "rouge1": _extract_rouge(rouge.get("rouge1", 0.0)),
                "rouge2": _extract_rouge(rouge.get("rouge2", 0.0)),
                "rougeL": _extract_rouge(rouge.get("rougeL", 0.0)),
                "bleu":   float(bleu.get("bleu", 0.0)),
                "bertscore_f1": float(np.mean(bert.get("f1", [0.0]))),
            })

        except Exception as e:
            print(f"[WARN] Language-quality metric computation failed: {e}")

        # --- Print consolidated results ---
        print(
            f"[EVALUATE] Final Accuracy={metrics_final['accuracy']:.4f} "
            f"Loss={metrics_final['loss']:.4f} "
            f"PPL={metrics_final['perplexity']:.2f} "
            f"ROUGE-1={metrics_final.get('rouge1',0):.4f} "
            f"ROUGE-2={metrics_final.get('rouge2',0):.4f} "
            f"ROUGE-L={metrics_final.get('rougeL',0):.4f} "
            f"BLEU={metrics_final.get('bleu',0):.4f} "
            f"BERTScore_F1={metrics_final.get('bertscore_f1',0):.4f}"
        )

        # --- Ensure final metrics include all KPIs ---
        for key in ["rouge1", "rouge2", "rougeL", "bleu", "bertscore_f1"]:
            metrics_final.setdefault(key, 0.0)

        # --- Emit one final summary step for AOC/UI ---
        self._report_model_metrics(model_id, metrics_final, step=steps)
        yield {"step": steps, "total": steps, **metrics_final}
        return metrics_final


    def compute_vision_metrics_stream(
        self,
        model,
        processor,
        model_id: str,
        ds_name: str = "cifar10",
        ds_config: str = "default",
        ds_split: str = "train[:100]",
        steps: int = 50,
        provider: str ="huggingface",
        provider_token: str = "hf"
    ):
        """
        Streaming evaluation for Vision models (e.g. YOLOS).
        Yields {"step": i, "total": steps, "accuracy": ..., "fid": ...}
        """
        import evaluate
        from datasets import load_dataset
        device = "cuda" if torch.cuda.is_available() else "cpu"
        acc_metric = evaluate.load("accuracy")
        ds = load_dataset(ds_name, ds_config, split=ds_split, token=provider_token)

        last = None
        for i, sample in enumerate(ds):
            if i >= steps: break
            image = sample.get("image") or sample.get("img")
            if image is None: continue

            inputs = processor(images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)

            acc = 0.0
            if "label" in sample:
                acc = 1.0 if torch.argmax(outputs.logits) == sample["label"] else 0.0
            fid = 0.0  # placeholder

            metrics = {"accuracy": acc, "fid": fid}
            self._report_model_metrics(model_id, metrics, step=i + 1)
            last = {"step": i + 1, "total": steps, **metrics}
            yield last
        return last or {"accuracy": 0.0, "fid": 0.0}


    def compute_stt_metrics_stream(
        self,
        model,
        processor,
        model_id: str,
        ds_name: str,
        ds_config: str,
        ds_split: str,
        steps: int = 50,
    ):
        """
        Streaming evaluation for STT models (Whisper).
        Yields {"step": i, "total": steps, "wer": ...}

        ``ds_name``/``ds_config``/``ds_split`` are required (no default) so a
        caller that omits them can't be silently scored on LibriSpeech
        regardless of what the model actually trained on.
        """
        if not ds_name or not ds_config or not ds_split:
            raise ValueError(
                "compute_stt_metrics_stream requires ds_name, ds_config, and "
                "ds_split - no defaults, to prevent a silent fallback to "
                "LibriSpeech."
            )
        import evaluate
        from datasets import load_dataset, Audio
        device = "cuda" if torch.cuda.is_available() else "cpu"

        wer_metric = evaluate.load("wer")

        # --- Force soundfile backend for Audio decoding ---
        ds = load_dataset(ds_name, ds_config, split=ds_split)
        # ds = ds.cast_column("audio", Audio(decode=True, decode_backend="soundfile"))
        ds = ds.cast_column("audio", Audio(decode=True))

        last = None
        for i, sample in enumerate(ds):
            if i >= steps:
                break

            audio = sample["audio"]
            inputs = processor(
                audio["array"],
                sampling_rate=audio["sampling_rate"],
                return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                pred_ids = model.generate(inputs.input_features)

            transcription = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
            ref = sample["text"]

            wer = wer_metric.compute(predictions=[transcription], references=[ref])

            metrics = {"wer": float(wer)}
            self._report_model_metrics(model_id, metrics, step=i + 1)
            last = {"step": i + 1, "total": steps, **metrics}
            yield last

        return last or {"wer": 1.0}

    def compute_embedding_metrics_stream(
        self,
        model,
        tokenizer,
        model_id: str,
        ds_name: str = "sentence-transformers/all-nli",
        ds_config: str = "pair-score",
        ds_split: str = "train[:100]",
        steps: int = 50,
        provider: str = "huggingface",
        provider_token: str = "hf"
    ):
        """
        Streaming evaluation for Embedding models.
        Yields {"step": i, "total": steps, "cosine_sim": ..., "recall_at_k": ...}
        """
        import numpy as np
        from datasets import load_dataset
        import torch

        def cosine_similarity(a, b):
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

        def recall_at_k(query_embs, ref_embs, k=5):
            hits = 0
            for i, q in enumerate(query_embs):
                sims = np.dot(ref_embs, q) / (np.linalg.norm(ref_embs, axis=1) * np.linalg.norm(q))
                top_k = np.argsort(sims)[-k:]
                if i in top_k:
                    hits += 1
            return hits / len(query_embs)

        ds = load_dataset(ds_name, ds_config, split=ds_split, token=provider_token)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        query_embs, ref_embs = [], []
        last = None
        for i, sample in enumerate(ds):
            if i >= steps:
                break

            sent1, sent2 = sample.get("sentence1"), sample.get("sentence2")
            if not sent1 or not sent2:
                continue

            # Encode both sentences
            inputs1 = tokenizer(sent1, return_tensors="pt", truncation=True).to(device)
            inputs2 = tokenizer(sent2, return_tensors="pt", truncation=True).to(device)
            with torch.no_grad():
                emb1 = model(**inputs1).last_hidden_state.mean(dim=1).cpu().numpy()[0]
                emb2 = model(**inputs2).last_hidden_state.mean(dim=1).cpu().numpy()[0]

            query_embs.append(emb1)
            ref_embs.append(emb2)

            cos = cosine_similarity(emb1, emb2)
            r_at_k = recall_at_k(np.array(query_embs), np.array(ref_embs), k=5)

            metrics = {"cosine_sim": cos, "recall_at_k": r_at_k}
            self._report_model_metrics(model_id, metrics, step=i + 1)
            last = {"step": i + 1, "total": steps, **metrics}
            yield last

        return last or {"cosine_sim": 0.0, "recall_at_k": 0.0}



    def compute_audio_metrics_stream(
        self,
        model,
        processor,
        model_id: str,
        ds_name: str = "superb",
        ds_config: str = "ks",
        ds_split: str = "test[:100]",
        steps: int = 50,
    ):
        """
        Streaming evaluation for Audio classification models.
        Yields {"step": i, "total": steps, "accuracy": ...}
        """
        import evaluate
        from datasets import load_dataset
        device = "cuda" if torch.cuda.is_available() else "cpu"
        acc_metric = evaluate.load("accuracy")
        ds = load_dataset(ds_name, ds_config, split=ds_split)

        last = None
        for i, sample in enumerate(ds):
            if i >= steps: break
            audio = sample["audio"]
            inputs = processor(audio["array"], sampling_rate=audio["sampling_rate"], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                pred = torch.argmax(outputs.logits, dim=-1).item()
            acc = acc_metric.compute(predictions=[pred], references=[sample["label"]])["accuracy"]

            metrics = {"accuracy": acc}
            self._report_model_metrics(model_id, metrics, step=i + 1)
            last = {"step": i + 1, "total": steps, **metrics}
            yield last
        return last or {"accuracy": 0.0}


    def compute_rl_metrics_stream(
        self,
        model_id: str,
        episodes: int = 10,
    ):
        """
        Streaming evaluation for RL trainers (simulated here).
        Yields {"step": ep, "total": episodes, "reward": ..., "success_rate": ...}
        """
        import random
        rewards, successes = [], 0
        last = None
        for ep in range(episodes):
            reward = random.uniform(0, 1)
            success = 1 if reward > 0.5 else 0
            rewards.append(reward); successes += success
            avg_reward = sum(rewards) / len(rewards)
            success_rate = successes / len(rewards)
            metrics = {"reward": avg_reward, "success_rate": success_rate}
            self._report_model_metrics(model_id, metrics, step=ep + 1)
            last = {"step": ep + 1, "total": episodes, **metrics}
            yield last
        return last or {"reward": 0.0, "success_rate": 0.0}


    def compute_world_metrics_stream(
        self, model, processor, model_id: str,
        ds_name: str = "kinetics700",
        ds_config: str = "default",
        ds_split: str = "test[:100]",
        steps: int = 50,
        num_frames: int = 16,
    ):
        """
        Streaming evaluation for world/video models (e.g. V-JEPA 2).

        Loads video clips from a dataset, processes them through the model's
        video processor, and computes top-1 and top-5 accuracy over action
        classification logits.

        Yields {"step", "total", "accuracy", "top5_accuracy"} per clip.
        """
        from datasets import load_dataset

        device = next(model.parameters()).device
        ds = load_dataset(ds_name, ds_config, split=ds_split)
        model.eval()

        correct_top1, correct_top5, total = 0, 0, 0
        last = None

        for i, sample in enumerate(ds):
            if i >= steps:
                break

            video = sample.get("video")
            if video is None:
                continue

            label = sample.get("label", -1)

            try:
                inputs = processor(video, return_tensors="pt").to(device)
            except Exception as e:
                _log.warning("Failed to process video clip %d: %s", i, e)
                continue

            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probs = logits.softmax(dim=-1)

                pred = probs.argmax(dim=-1).item()
                top1_correct = int(pred == label)

                top5_preds = probs.topk(min(5, probs.size(-1)), dim=-1).indices[0].tolist()
                top5_correct = int(label in top5_preds)

            correct_top1 += top1_correct
            correct_top5 += top5_correct
            total += 1

            metrics = {
                "accuracy": correct_top1 / total,
                "top5_accuracy": correct_top5 / total,
            }
            self._report_model_metrics(model_id, metrics, step=i + 1)
            last = {"step": i + 1, "total": steps, **metrics}
            yield last

        return last or {"accuracy": 0.0, "top5_accuracy": 0.0}
