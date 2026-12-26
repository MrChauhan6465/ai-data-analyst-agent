"""Optional Google reCAPTCHA anti-bot gate.

Design rules (industry practice):
- Disabled unless BOTH site key and secret key are configured via
  Streamlit secrets or environment variables. Local/demo runs with no
  keys behave exactly as before (fail-safe, no Monday surprise).
- The secret key never reaches the browser and is never logged.
- Verification is server-side against Google's siteverify endpoint;
  a token is single-use and short-lived, so we verify then discard it.
- If keys are configured but verification fails, the protected action
  is blocked (fail closed) — a bot check that fails open is useless.
- reCAPTCHA stops automated abuse of the live app. It does NOT protect
  source code; code protection is a licence/repository matter.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass

SITEVERIFY_URL = "https://www.google.com/recaptcha/api/siteverify"
ENV_SITE = "RECAPTCHA_SITE_KEY"
ENV_SECRET = "RECAPTCHA_SECRET_KEY"
ENV_MIN_SCORE = "RECAPTCHA_MIN_SCORE"  # v3 only; default 0.5


@dataclass
class RecaptchaConfig:
    site_key: str = ""
    secret_key: str = ""
    min_score: float = 0.5

    @property
    def enabled(self) -> bool:
        return bool(self.site_key and self.secret_key)

    @property
    def misconfigured(self) -> bool:
        """Exactly one key set — operator error worth surfacing."""
        return bool(self.site_key) != bool(self.secret_key)


def load_config(secrets=None) -> RecaptchaConfig:
    """Read keys from Streamlit secrets mapping and/or environment.

    ``secrets`` is any mapping (st.secrets works); environment variables
    take precedence so a host can override without editing files.
    """
    def pick(name: str) -> str:
        env = os.environ.get(name, "").strip()
        if env:
            return env
        if secrets is not None:
            try:
                val = secrets.get(name, "")
            except Exception:
                val = ""
            return str(val or "").strip()
        return ""

    try:
        min_score = float(os.environ.get(ENV_MIN_SCORE, "") or 0.5)
    except ValueError:
        min_score = 0.5
    min_score = min(1.0, max(0.0, min_score))
    return RecaptchaConfig(site_key=pick(ENV_SITE),
                           secret_key=pick(ENV_SECRET),
                           min_score=min_score)


@dataclass
class VerifyResult:
    ok: bool
    reason: str = ""
    score: float | None = None


def verify_token(token: str | None, config: RecaptchaConfig,
                 remote_ip: str | None = None, opener=None,
                 timeout: float = 10.0) -> VerifyResult:
    """Server-side verify. Disabled config always passes (demo mode)."""
    if not config.enabled:
        return VerifyResult(True, "recaptcha disabled (no keys configured)")
    if not token:
        return VerifyResult(False, "Please complete the reCAPTCHA check.")
    payload = {"secret": config.secret_key, "response": token}
    if remote_ip:
        payload["remoteip"] = remote_ip
    data = urllib.parse.urlencode(payload).encode()
    request = urllib.request.Request(SITEVERIFY_URL, data=data)
    try:
        open_fn = opener or urllib.request.urlopen
        with open_fn(request, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        # Never leak the secret or token in an error message.
        return VerifyResult(False, "reCAPTCHA verification could not be "
                                   "completed. Please try again.")
    if not body.get("success"):
        return VerifyResult(False, "reCAPTCHA check failed. "
                                   "Please try again.")
    score = body.get("score")  # present for v3, absent for v2 checkbox
    if score is not None and float(score) < config.min_score:
        return VerifyResult(False, "reCAPTCHA score too low; automated "
                                   "traffic is blocked.", float(score))
    return VerifyResult(True, "verified",
                        float(score) if score is not None else None)
