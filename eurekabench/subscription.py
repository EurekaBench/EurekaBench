'Host-only subscription authentication for the provider proxy.'

import argparse
import base64
import contextlib
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.request


CODEX_BASE = "https://chatgpt.com/backend-api/codex"
CLAUDE_BASE = "https://api.anthropic.com"
CODEX_REFRESH = "https://auth.openai.com/oauth/token"
CLAUDE_REFRESH = "https://platform.claude.com/v1/oauth/token"
CODEX_CLIENT = "app_EMoamEEZ73f0CkXaXp7hrann"
CLAUDE_CLIENT = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
REFRESH_MARGIN = 300
MAX_AUTH_BYTES = 1024 * 1024
_LOCK = threading.RLock()


class SubscriptionError(RuntimeError):
    """A deliberately credential-free diagnostic, safe to report to the user."""


def _agent(agent):
    if agent == "codex":
        return "codex"
    if agent in ("claude", "claude-code", "claude_code"):
        return "claude"
    raise SubscriptionError("Unsupported subscription agent")


def _path(agent):
    # Dedicated host variables, not the sandbox's CODEX_HOME/CLAUDE_CONFIG_DIR.
    if _agent(agent) == "codex":
        return Path(os.environ.get("EUREKA_CODEX_AUTH_FILE", Path.home() / ".codex/auth.json"))
    return Path(os.environ.get("EUREKA_CLAUDE_AUTH_FILE", Path.home() / ".claude/.credentials.json"))


def _private_read(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
                raise SubscriptionError("OAuth store must be a regular file owned by the current host user")
            if info.st_mode & 0o077:
                raise SubscriptionError("OAuth store permissions must be 0600 or more restrictive")
            raw = stream.read(MAX_AUTH_BYTES + 1)
        if len(raw) > MAX_AUTH_BYTES:
            raise SubscriptionError("OAuth store exceeds the size limit")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError
        return data, raw
    except SubscriptionError:
        raise
    except (OSError, ValueError, UnicodeError):
        raise SubscriptionError("Cannot read a valid private OAuth store; sign in with the provider CLI") from None


def _text(value, field):
    if not isinstance(value, str) or not value or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise SubscriptionError(f"OAuth store has an invalid {field}")
    return value


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _jwt_claims(token):
    # Only local expiry/identity metadata; the provider validates the token.
    if not isinstance(token, str):
        return {}
    try:
        part = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
        return claims if isinstance(claims, dict) else {}
    except (ValueError, IndexError, UnicodeError):
        return {}


def _epoch(value):
    if isinstance(value, str):
        try:
            return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return _number(value)


def _fields(agent, data):
    if agent == "codex":
        if data.get("auth_mode") not in (None, "chatgpt") or data.get("OPENAI_API_KEY"):
            raise SubscriptionError("Codex must be signed in with ChatGPT, not an API key")
        token = data.get("tokens")
        if not isinstance(token, dict):
            raise SubscriptionError("Codex ChatGPT tokens are missing; run codex login on the host")
        access = _text(token.get("access_token"), "access token")
        account = _text(token.get("account_id"), "ChatGPT account ID")
        expiry = _number(_jwt_claims(access).get("exp"))
        if expiry is None:
            refreshed = _epoch(data.get("last_refresh"))
            expiry = refreshed + 8 * 86400 if refreshed is not None else None
        return token, access, expiry, token.get("refresh_token"), account
    token = data.get("claudeAiOauth")
    if not isinstance(token, dict):
        raise SubscriptionError("Claude subscription OAuth is missing; run claude auth login on the host")
    scopes = token.get("scopes")
    if not isinstance(scopes, list) or "user:inference" not in scopes:
        raise SubscriptionError("Claude OAuth store lacks the user:inference scope")
    if any(not isinstance(scope, str) or not scope or any(c.isspace() for c in scope) for scope in scopes):
        raise SubscriptionError("Claude OAuth scopes are malformed")
    access = _text(token.get("accessToken"), "access token")
    expiry_ms = _number(token.get("expiresAt"))
    return token, access, expiry_ms / 1000 if expiry_ms is not None else None, token.get("refreshToken"), None


def status(agent=None):
    """Inspect host credential mode/expiry without network calls or writes."""
    if agent is None:
        return {name: status(name) for name in ("codex", "claude")}
    agent = _agent(agent)
    data, _ = _private_read(_path(agent))
    token, _, expiry, refresh, _ = _fields(agent, data)
    now = time.time()
    refresh_expiry = _number(token.get("refreshTokenExpiresAt")) if agent == "claude" else None
    refresh_possible = bool(refresh) and (refresh_expiry is None or refresh_expiry / 1000 > now)
    return {"agent": agent, "mode": "chatgpt" if agent == "codex" else "claude-subscription",
            "expires_at": dt.datetime.fromtimestamp(expiry, dt.timezone.utc).isoformat() if expiry else None,
            "expired": expiry is None or expiry <= now,
            "refresh_required": expiry is None or expiry <= now + REFRESH_MARGIN,
            "refresh_available": refresh_possible}


def check(agent):
    """Offline preflight: an expiring credential needs a usable refresh token."""
    result = status(agent)
    if result["refresh_required"] and not result["refresh_available"]:
        raise SubscriptionError("Subscription login expired or has unknown expiry and cannot be refreshed; sign in again")
    return result



class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise SubscriptionError("OAuth refresh redirect refused")


def _post_refresh(url, payload):
    # Fixed official HTTPS destinations. Never follow redirects with a refresh token.
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", "Accept": "application/json"},
                                     method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=45) as response:
            raw = response.read(MAX_AUTH_BYTES + 1)
            if len(raw) > MAX_AUTH_BYTES:
                raise SubscriptionError("OAuth refresh response exceeds the size limit")
            result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError
        return result
    except urllib.error.HTTPError as exc:
        # The server's error body may echo a credential: never print or chain it.
        raise SubscriptionError(f"Subscription refresh rejected (HTTP {exc.code}); sign in again if persistent") from None
    except (OSError, ValueError, UnicodeError, urllib.error.URLError):
        raise SubscriptionError("Subscription refresh failed; no API-key fallback was attempted") from None


@contextlib.contextmanager
def _locked(path):
    with _LOCK:
        try:
            fd = os.open(str(path) + ".eurekabench.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "a+b") as lock:
                info = os.fstat(lock.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise SubscriptionError("OAuth refresh lock is not private")
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                yield
        except OSError:
            raise SubscriptionError("Cannot lock the private OAuth store for refresh") from None


def _atomic_save(path, original, data):
    if _private_read(path)[1] != original:
        # Other provider CLI processes do not share our lock. Do not overwrite a
        # concurrent login, account switch or token rotation with stale state.
        raise SubscriptionError("OAuth store changed during refresh; retry with the current host login")
    temporary = None
    try:
        fd, temporary = tempfile.mkstemp(prefix=".eurekabench-oauth-", dir=path.parent)
        with os.fdopen(fd, "w") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(data, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if _private_read(path)[1] != original:
            raise SubscriptionError("OAuth store changed before save; refusing to overwrite the current host login")
        os.replace(temporary, path)
        temporary = None
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError:
        raise SubscriptionError("Cannot atomically save refreshed OAuth credentials") from None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def _credentials(agent):
    if os.environ.get("EUREKA_AUTH_MODE") != "subscription":
        raise SubscriptionError("Subscription forwarding requires EUREKA_AUTH_MODE=subscription")
    agent, path = _agent(agent), _path(agent)
    with _locked(path):
        data, original = _private_read(path)
        token, access, expiry, refresh, account = _fields(agent, data)
        now = time.time()
        if expiry is not None and expiry > now + REFRESH_MARGIN:
            return access, account
        refresh = _text(refresh, "refresh token")
        if agent == "claude":
            refresh_expiry = _number(token.get("refreshTokenExpiresAt"))
            if refresh_expiry is not None and refresh_expiry / 1000 <= now:
                raise SubscriptionError("Claude refresh token expired; sign in again on the host")
        payload = {"grant_type": "refresh_token", "refresh_token": refresh,
                   "client_id": CODEX_CLIENT if agent == "codex" else _text(token.get("clientId") or CLAUDE_CLIENT, "OAuth client ID")}
        if agent == "claude":
            payload["scope"] = " ".join(token["scopes"])
        result = _post_refresh(CODEX_REFRESH if agent == "codex" else CLAUDE_REFRESH, payload)
        new_access = _text(result.get("access_token"), "refreshed access token")
        new_refresh = _text(result.get("refresh_token", refresh), "refreshed refresh token")
        if agent == "codex":
            claims = _jwt_claims(result.get("id_token", ""))
            identity = claims.get("https://api.openai.com/auth", {})
            if isinstance(identity, dict) and identity.get("chatgpt_account_id") not in (None, account):
                raise SubscriptionError("Codex refresh changed account identity; refusing to replace the login")
            token.update(access_token=new_access, refresh_token=new_refresh)
            if "id_token" in result:
                token["id_token"] = _text(result["id_token"], "refreshed ID token")
            data["last_refresh"] = dt.datetime.fromtimestamp(now, dt.timezone.utc).isoformat()
        else:
            seconds = _number(result.get("expires_in"))
            if seconds is None or seconds <= 0:
                raise SubscriptionError("Claude refresh response lacks a valid expiration")
            token.update(accessToken=new_access, refreshToken=new_refresh, expiresAt=int((now + seconds) * 1000))
            if "scope" in result:
                token["scopes"] = _text(result["scope"], "refreshed scope").split()
                if "user:inference" not in token["scopes"]:
                    raise SubscriptionError("Refreshed Claude token lacks user:inference")
            if "refresh_token_expires_in" in result:
                seconds = _number(result["refresh_token_expires_in"])
                if seconds is None or seconds <= 0:
                    raise SubscriptionError("Claude refresh token expiration is invalid")
                token["refreshTokenExpiresAt"] = int((now + seconds) * 1000)
        _atomic_save(path, original, data)
        return new_access, account


def upstream(agent, model):
    """Return host-only (bearer, upstream base URL, unchanged model ID)."""
    if not isinstance(model, str) or not model or model.startswith("litellm_proxy/"):
        raise SubscriptionError("Subscription mode requires a direct provider model ID")
    access, _ = _credentials(agent)
    return access, CODEX_BASE if _agent(agent) == "codex" else CLAUDE_BASE, model


def upstream_headers(agent, model=None):
    'Full credential headers. Proxy must REMOVE every incoming credential.'
    access, account = _credentials(agent)
    if _agent(agent) == "codex":
        return {"Authorization": f"Bearer {access}", "ChatGPT-Account-Id": account}
    return {"Authorization": f"Bearer {access}", "anthropic-beta": "oauth-2025-04-20",
            "anthropic-version": "2023-06-01"}


def main():
    parser = argparse.ArgumentParser(description="Offline subscription credential check; never calls a model or refreshes")
    parser.add_argument("command", choices=("status", "check"), nargs="?", default="status")
    parser.add_argument("--agent", choices=("codex", "claude", "claude-code"))
    args = parser.parse_args()
    try:
        operation = check if args.command == "check" else status
        print(json.dumps([operation(a) for a in ([args.agent] if args.agent else ["codex", "claude"])], indent=2))
    except SubscriptionError as exc:
        parser.exit(1, f"Subscription check failed: {exc}\n")


if __name__ == "__main__":
    main()
