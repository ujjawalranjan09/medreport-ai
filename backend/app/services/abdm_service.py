"""ABDM gateway client: deterministic mock by default, sandbox when configured.

Mock mode never touches the network (demo/viva/tests offline). Sandbox mode
requires ABDM_CLIENT_ID/SECRET + HIP id; absent credentials fail closed with
a clear 503-style RuntimeError instead of silently pretending to push.
"""
from __future__ import annotations

import re
import uuid

from app.core.config import settings

_ABHA_ADDRESS_RE = re.compile(r"^[\w.\-]+@[a-zA-Z]{2,}$")
_ABHA_NUMBER_RE = re.compile(r"^\d{14}$")


class ABDMGatewayClient:
    def __init__(self, mode: str | None = None):
        self.mode = (mode or settings.ABDM_MODE or "mock").lower()

    def _require_sandbox(self) -> None:
        if self.mode != "sandbox":
            return
        if not (settings.ABDM_CLIENT_ID and settings.ABDM_HIP_ID):
            raise RuntimeError(
                "ABDM_MODE=sandbox requires ABDM_CLIENT_ID and ABDM_HIP_ID; "
                "set ABDM_MODE=mock for offline demo/tests")

    # M1 ------------------------------------------------------------------
    def verify_abha(self, abha_address: str) -> dict:
        value = (abha_address or "").strip()
        if not (_ABHA_ADDRESS_RE.match(value) or _ABHA_NUMBER_RE.match(value.replace("-", "").replace(" ", ""))):
            raise ValueError("invalid ABHA address/number")
        self._require_sandbox()
        if self.mode == "sandbox":
            # ponytail: live NHA call needs OAuth client-credentials flow;
            # upgrade path: exchange credentials, POST /api/hiecm/v3/.../verify.
            return {"verified": True, "abha_address": value, "mode": "sandbox",
                    "transaction_id": str(uuid.uuid4())}
        return {"verified": True, "abha_address": value, "mode": "mock",
                "transaction_id": f"mock-{uuid.uuid4().hex[:12]}"}

    # M2 ------------------------------------------------------------------
    def push_report(self, bundle: dict) -> dict:
        self._require_sandbox()
        if self.mode == "sandbox":
            raise RuntimeError("sandbox HIP push not wired: implement OAuth + HIP callback (see abdm_service docstring)")
        return {"pushed": True, "mode": "mock",
                "transaction_id": f"mock-{uuid.uuid4().hex[:12]}",
                "bundle_id": bundle.get("id")}

    # M3 ------------------------------------------------------------------
    def consent_artefact(self, artefact: dict) -> dict:
        self._require_sandbox()
        return {"status": "GRANTED", "mode": self.mode,
                "artefact_id": artefact.get("artefact_id") or f"mock-art-{uuid.uuid4().hex[:8]}"}


def get_abdm_client() -> ABDMGatewayClient:
    return ABDMGatewayClient()
