"""Source registry loader and host rights/authority classifier."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import yaml

from app.core.contracts import RightsStatus, SourceKind, SourceRecord


@dataclass(frozen=True)
class RegistryRule:
    source_id: str
    hosts: Tuple[str, ...]
    source_kind: SourceKind
    publisher: str
    authority_tier: int
    scope: Tuple[str, ...]
    rights_status: RightsStatus
    license_ref: str
    fetch_policy: str
    owner_review_status: str


class SourceRegistry:
    def __init__(self, rules: List[RegistryRule], quarantined_hosts: Dict[str, str]) -> None:
        self._rules = rules
        self._host_to_rule: Dict[str, RegistryRule] = {}
        for rule in rules:
            for h in rule.hosts:
                self._host_to_rule[h.lower()] = rule
        self._quarantined: Dict[str, str] = {k.lower(): v for k, v in quarantined_hosts.items()}

    @classmethod
    def from_yaml(cls, path: Path) -> "SourceRegistry":
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        rules: List[RegistryRule] = []
        for entry in data.get("sources", []):
            rules.append(
                RegistryRule(
                    source_id=str(entry["source_id"]),
                    hosts=tuple(str(h).lower() for h in entry.get("hosts", [])),
                    source_kind=SourceKind(entry["source_kind"]),
                    publisher=str(entry["publisher"]),
                    authority_tier=int(entry["authority_tier"]),
                    scope=tuple(entry.get("scope", ["uit"])),
                    rights_status=RightsStatus(entry["rights_status"]),
                    license_ref=str(entry.get("license_ref", "unspecified")),
                    fetch_policy=str(entry.get("fetch_policy", "offline_only")),
                    owner_review_status=str(entry.get("owner_review_status", "pending")),
                )
            )
        quarantined = {
            str(q["host"]).lower(): str(q["reason"])
            for q in data.get("quarantined_hosts", [])
        }
        return cls(rules, quarantined)

    def classify_url(
        self,
        raw_url: Optional[str],
        *,
        fallback_scope: str = "uit",
    ) -> Tuple[Optional[SourceRecord], Optional[str], Optional[str]]:
        """Return (SourceRecord if eligible else None, quarantine_reason if quarantined else None, host)."""
        if not raw_url or not isinstance(raw_url, str) or not raw_url.strip():
            return None, "missing_source_url", None

        cleaned = raw_url.strip()
        parsed = urlparse(cleaned)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"} or not parsed.hostname:
            return None, "invalid_source_url", None

        host = parsed.hostname.strip(".").lower()
        if host in self._quarantined:
            return None, self._quarantined[host], host

        rule = self._host_to_rule.get(host)
        if rule is None:
            return None, "host_not_in_source_registry", host

        if rule.rights_status in {RightsStatus.UNKNOWN, RightsStatus.DENIED}:
            return None, f"rights_{rule.rights_status.value}", host

        # Merge fallback_scope into approved source scope when consistent
        scopes = list(rule.scope)
        if fallback_scope in ("uit", "cnpm") and fallback_scope not in scopes:
            scopes.append(fallback_scope)

        rec = SourceRecord(
            source_id=f"{rule.source_id}:{host}",
            canonical_url=cleaned,
            source_kind=rule.source_kind,
            publisher=rule.publisher,
            authority_tier=rule.authority_tier,
            scope=scopes,  # type: ignore[arg-type]
            rights_status=rule.rights_status,
            license_ref=rule.license_ref,
            fetch_policy=rule.fetch_policy,  # type: ignore[arg-type]
            owner_review_status=rule.owner_review_status,  # type: ignore[arg-type]
        )
        return rec, None, host
