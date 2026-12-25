"""Shared security, path-containment, SSRF, and redaction helpers for Dashboard routes."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import stat
import threading
import unicodedata
from pathlib import Path, PureWindowsPath
from typing import Any, Sequence
from urllib.parse import urlsplit, urlunsplit

_FALLBACK_LOCK_GUARD = threading.Lock()
_EMBEDDED_URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+)(@)")


def get_config_lock(request_or_state: Any) -> threading.RLock:
    """Return the app-wide RLock serializing config mutations, reloads, and saves."""
    app = getattr(request_or_state, "app", None)
    state = getattr(app, "state", request_or_state)
    lock = getattr(state, "config_lock", None)
    if isinstance(lock, type(threading.RLock())):
        return lock
    with _FALLBACK_LOCK_GUARD:
        lock = getattr(state, "config_lock", None)
        if lock is None:
            lock = threading.RLock()
            try:
                state.config_lock = lock
            except Exception:
                pass
        return lock


def redact_url_credentials(value: str) -> str:
    """Mask userinfo credentials in URLs (e.g. rtsp://user:pass@host -> rtsp://***:***@host)."""
    if not isinstance(value, str) or "://" not in value or "@" not in value:
        return value

    # First handle standard URLs directly so passwords containing '@' work cleanly.
    parsed = urlsplit(value)
    if parsed.scheme and parsed.netloc and "@" in parsed.netloc and value.startswith(f"{parsed.scheme}://"):
        userinfo, hostport = parsed.netloc.rsplit("@", 1)
        if userinfo:
            masked = "***:***" if ":" in userinfo else "***"
            return urlunsplit((
                parsed.scheme,
                f"{masked}@{hostport}",
                parsed.path,
                parsed.query,
                parsed.fragment,
            ))

    # Fall back to regex for prefixed streams such as "ffmpeg:rtsp://user:pass@host/..."
    def _mask(match: re.Match[str]) -> str:
        scheme, userinfo, at_sign = match.groups()
        masked = "***:***" if ":" in userinfo else "***"
        return f"{scheme}{masked}{at_sign}"

    return _EMBEDDED_URL_CRED_RE.sub(_mask, value)


def has_redacted_url_credentials(value: str) -> bool:
    """Return True if *value* contains masked URL userinfo placeholders (*** or ***:***)."""
    if not isinstance(value, str) or "://" not in value or "@" not in value:
        return False
    parsed = urlsplit(value)
    if parsed.scheme and parsed.netloc and "@" in parsed.netloc:
        userinfo, _ = parsed.netloc.rsplit("@", 1)
        return userinfo in {"***", "***:***"}
    return False


def restore_redacted_url_credentials(submitted: str, stored: str) -> str:
    """Substitute stored URL userinfo when *submitted* keeps masked credentials.

    Handles both exact redacted round-trips and same-host/same-scheme edits to
    port/path/query where the masked ``***:***@`` placeholder was left untouched.
    Refuses to transplant stored credentials onto a different host or scheme so
    a caller cannot exfiltrate credentials to an attacker-controlled server or
    downgrade TLS (e.g. ``https`` -> ``http`` / ``rtsps`` -> ``rtsp``).
    """
    if not isinstance(submitted, str) or not isinstance(stored, str):
        return submitted
    if submitted == redact_url_credentials(stored):
        return stored
    if not has_redacted_url_credentials(submitted):
        return submitted

    submitted_parsed = urlsplit(submitted)
    stored_parsed = urlsplit(stored)
    if (
        not submitted_parsed.scheme
        or not submitted_parsed.netloc
        or "@" not in submitted_parsed.netloc
        or not stored_parsed.scheme
        or not stored_parsed.netloc
        or "@" not in stored_parsed.netloc
    ):
        return submitted

    submitted_host = (submitted_parsed.hostname or "").lower()
    stored_host = (stored_parsed.hostname or "").lower()
    if (
        submitted_parsed.scheme.lower() != stored_parsed.scheme.lower()
        or not submitted_host
        or submitted_host != stored_host
    ):
        return submitted

    stored_userinfo, _ = stored_parsed.netloc.rsplit("@", 1)
    if not stored_userinfo:
        return submitted
    _, submitted_hostport = submitted_parsed.netloc.rsplit("@", 1)
    return urlunsplit((
        submitted_parsed.scheme,
        f"{stored_userinfo}@{submitted_hostport}",
        submitted_parsed.path,
        submitted_parsed.query,
        submitted_parsed.fragment,
    ))


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection in string CSV cells."""
    if not isinstance(value, str) or not value:
        return value
    stripped = value.lstrip(" ")
    if stripped and stripped != "-" and stripped[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def redact_credentials_recursive(obj: Any) -> Any:
    """Recursively redact URL credentials inside JSON-like structures."""
    if isinstance(obj, str):
        return redact_url_credentials(obj)
    if isinstance(obj, dict):
        return {k: redact_credentials_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_credentials_recursive(item) for item in obj]
    if isinstance(obj, tuple):
        return [redact_credentials_recursive(item) for item in obj]
    return obj


def is_safe_segment(value: str, *, max_len: int = 128) -> bool:
    """Validate that *value* is a single safe path segment without traversal or control chars."""
    if not isinstance(value, str) or not (0 < len(value) <= max_len):
        return False
    if value in {".", ".."} or ".." in value:
        return False
    if value.rstrip(" .") != value:
        return False
    if any(
        ch in '/\\:*?[]<>"|\x00' or unicodedata.category(ch) in {"Cc", "Cf", "Cs"}
        for ch in value
    ):
        return False
    if PureWindowsPath(value).is_reserved():
        return False
    return True


def is_link_or_reparse(path: Path) -> bool:
    """Return True if *path* is a symlink or Windows junction/reparse point."""
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def has_symlink_between(candidate: Path, root: Path) -> bool:
    """Check whether *candidate* or any existing ancestor below *root* is a symlink/reparse point."""
    try:
        resolved_root = root.resolve()
    except OSError:
        return True

    # Walk from candidate upward until reaching root (using lexical parents so symlinks are not followed).
    cur = candidate
    visited: set[str] = set()
    while True:
        key = str(cur)
        if key in visited:
            break
        visited.add(key)
        try:
            if cur.resolve(strict=False) == resolved_root:
                break
        except OSError:
            return True
        try:
            if is_link_or_reparse(cur):
                return True
        except FileNotFoundError:
            pass
        except OSError:
            return True
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return False


def _is_unc_or_malformed(raw: str) -> bool:
    if not isinstance(raw, str) or not raw.strip():
        return True
    if "\x00" in raw or "\r" in raw or "\n" in raw:
        return True
    if raw.startswith("\\\\") or raw.startswith("//"):
        return True
    return False


def resolve_contained_path(
    raw_path: str | Path,
    allowed_roots: Sequence[Path],
    *,
    allow_root_itself: bool = False,
    must_exist: bool = False,
    require_file: bool = False,
    require_dir: bool = False,
    allow_legacy_cwd_relative: bool = False,
) -> Path | None:
    """Resolve *raw_path* strictly inside one of *allowed_roots*, rejecting traversal and symlinks."""
    raw_str = str(raw_path)
    if _is_unc_or_malformed(raw_str):
        return None

    raw_obj = Path(raw_str)
    if ".." in raw_obj.parts:
        return None

    for root in allowed_roots:
        try:
            resolved_root = root.resolve()
        except OSError:
            continue

        candidates: list[Path] = []
        if raw_obj.is_absolute():
            candidates.append(raw_obj)
        else:
            candidates.append(resolved_root / raw_obj)
            if allow_legacy_cwd_relative:
                candidates.append(raw_obj)

        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=False)
            except OSError:
                continue
            if not resolved.is_relative_to(resolved_root):
                continue
            if not allow_root_itself and resolved == resolved_root:
                continue

            # Reject symlinks/reparse points at candidate or any ancestor inside root.
            rel_parts = resolved.relative_to(resolved_root).parts
            symlink_found = False
            walk = resolved_root
            for part in rel_parts:
                walk = walk / part
                try:
                    if is_link_or_reparse(walk):
                        symlink_found = True
                        break
                except FileNotFoundError:
                    break
                except OSError:
                    symlink_found = True
                    break
            if symlink_found or has_symlink_between(candidate, resolved_root):
                continue

            if must_exist and not resolved.exists():
                continue
            if require_file and not resolved.is_file():
                continue
            if require_dir and not resolved.is_dir():
                continue
            return resolved

    return None


def _is_blocked_webhook_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
    )


def _webhook_host_allowlist() -> set[str]:
    raw = os.environ.get("ARGUS_WEBHOOK_ALLOWLIST_HOSTS", "")
    return {h.strip().lower().rstrip(".") for h in raw.split(",") if h.strip()}


def validate_webhook_url(
    url: str,
    *,
    resolve_dns: bool = False,
) -> tuple[str | None, str | None]:
    """Validate an outbound webhook URL against SSRF targets.

    Returns ``(normalized_url, None)`` on success, or ``(None, error_message)`` on rejection.
    """
    if not isinstance(url, str):
        return None, "Webhook URL 必须是字符串"
    cleaned = url.strip()
    if not cleaned:
        return None, "Webhook URL 不能为空"
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        return None, "Webhook URL 包含非法字符"

    parsed = urlsplit(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        return None, "Webhook URL 仅支持 http 或 https 协议"

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return None, "Webhook URL 缺少有效主机名"

    allowlist = _webhook_host_allowlist()
    if hostname in allowlist:
        return cleaned, None

    if hostname == "localhost" or hostname.endswith(".localhost"):
        return None, "Webhook URL 禁止指向本地回环地址"

    # Check IP literals first
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None

    if ip is not None:
        if _is_blocked_webhook_ip(ip):
            return None, "Webhook URL 禁止指向回环、链路本地、未指定或组播地址"
        return cleaned, None

    # Resolve domain names to guard against DNS rebinding / localhost aliases
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError:
        if resolve_dns:
            return None, "无法解析 Webhook 目标主机名"
        return cleaned, None

    if not addr_infos:
        if resolve_dns:
            return None, "无法解析 Webhook 目标主机名"
        return cleaned, None

    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_ip = sockaddr[0]
        # Strip IPv6 zone index if present (e.g. fe80::1%eth0)
        raw_ip = raw_ip.split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        if _is_blocked_webhook_ip(resolved_ip):
            return None, "Webhook URL 解析到受禁止的内网回环或链路本地地址"

    return cleaned, None
