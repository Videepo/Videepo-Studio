from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Dict, Optional, Tuple

from .. import config

# Secret identifiers -> candidate OS environment variables
SECRET_ENV_MAP: Dict[str, Tuple[str, ...]] = {
    "gemini_api_key": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai_api_key": ("OPENAI_API_KEY",),
    "fal_api_key": ("FAL_KEY", "FAL_API_KEY"),
    "replicate_api_key": ("REPLICATE_API_TOKEN", "REPLICATE_API_KEY"),
    "wavespeed_api_key": ("WAVESPEED_API_KEY",),
}

CRYPTPROTECT_UI_FORBIDDEN = 0x01


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _get_portable_master_key() -> bytes:
    env_key = os.environ.get("VIDEEPO_VAULT_KEY", "").strip()
    if env_key:
        return env_key.encode("utf-8")
    sec_dir = Path(config.DATA_ROOT) / "secrets"
    sec_dir.mkdir(parents=True, exist_ok=True)
    key_file = sec_dir / ".vault_master.key"
    if key_file.is_file():
        raw = key_file.read_bytes()
        if len(raw) >= 32:
            return raw
    fresh = secrets.token_bytes(32)
    tmp = key_file.with_suffix(".tmp")
    tmp.write_bytes(fresh)
    try:
        os.chmod(tmp, 0o600)
    except Exception:
        pass
    tmp.replace(key_file)
    return fresh


def _portable_aead_encrypt(raw_bytes: bytes) -> str:
    """Authenticated Encrypt-then-MAC (scrypt + SHAKE256 + HMAC-SHA256) for Linux/macOS/containers."""
    master = _get_portable_master_key()
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    derived = hashlib.scrypt(master, salt=salt, n=16384, r=8, p=1, dklen=64)
    enc_key, mac_key = derived[:32], derived[32:]
    stream = hashlib.shake_256(enc_key + nonce).digest(len(raw_bytes))
    ciphertext = bytes(a ^ b for a, b in zip(raw_bytes, stream))
    tag = hmac.new(mac_key, b"VideepoVaultV1" + salt + nonce + ciphertext, hashlib.sha256).digest()
    return "enc1:" + base64.b64encode(salt + nonce + tag + ciphertext).decode("ascii")


def _portable_aead_decrypt(token: str) -> Optional[bytes]:
    try:
        blob = base64.b64decode(token[5:].encode("ascii"))
        if len(blob) < 64:
            return None
        salt, nonce, tag, ciphertext = blob[:16], blob[16:32], blob[32:64], blob[64:]
        master = _get_portable_master_key()
        derived = hashlib.scrypt(master, salt=salt, n=16384, r=8, p=1, dklen=64)
        enc_key, mac_key = derived[:32], derived[32:]
        expected_tag = hmac.new(mac_key, b"VideepoVaultV1" + salt + nonce + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_tag, tag):
            return None
        stream = hashlib.shake_256(enc_key + nonce).digest(len(ciphertext))
        return bytes(a ^ b for a, b in zip(ciphertext, stream))
    except Exception:
        return None


def _dpapi_encrypt(raw_bytes: bytes) -> str:
    """Encrypt bytes using Windows DPAPI (CurrentUser scope), or authenticated enc1 AEAD on Linux/macOS."""
    if os.name != "nt" or not hasattr(ctypes, "windll"):
        return _portable_aead_encrypt(raw_bytes)

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    in_blob = _DATA_BLOB(len(raw_bytes), buf)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "VideepoFrontierSecret",
        None,
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise RuntimeError(f"Windows DPAPI CryptProtectData failed (err={ctypes.GetLastError()})")
    try:
        enc = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return "dpapi:" + base64.b64encode(enc).decode("ascii")
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_decrypt(token: str) -> Optional[bytes]:
    if not token:
        return None
    if token.startswith("enc1:"):
        return _portable_aead_decrypt(token)
    if token.startswith("b64:"):
        try:
            return base64.b64decode(token[4:].encode("ascii"))
        except Exception:
            return None
    if not token.startswith("dpapi:"):
        return None
    if os.name != "nt" or not hasattr(ctypes, "windll"):
        return None

    raw_enc = base64.b64decode(token[6:].encode("ascii"))
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(raw_enc, len(raw_enc))
    in_blob = _DATA_BLOB(len(raw_enc), buf)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        return None
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def get_vault_file() -> Path:
    """Resolve vault path dynamically off config.DATA_ROOT so pytest tmp_path isolation is 100% hermetic."""
    sec_dir = Path(config.DATA_ROOT) / "secrets"
    sec_dir.mkdir(parents=True, exist_ok=True)
    return sec_dir / "frontier_secrets.json"


def _read_vault_store() -> Dict[str, str]:
    path = get_vault_file()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if isinstance(v, str)}
    except Exception:
        pass
    return {}


def _write_vault_store(store: Dict[str, str]) -> None:
    path = get_vault_file()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, indent=2), encoding="utf-8")
    tmp.replace(path)


def mask_secret(secret: Optional[str]) -> str:
    val = (secret or "").strip()
    if not val:
        return ""
    if len(val) <= 6:
        return "••••••"
    return f"••••{val[-4:]}"


def get_secret(name: str) -> Tuple[Optional[str], str]:
    """
    Retrieve `(plaintext_secret, source)` where `source` is `'vault'`, `'env'`, or `'none'`.
    Never expose `plaintext_secret` in API responses or logs.
    """
    store = _read_vault_store()
    tok = store.get(name)
    if tok:
        dec = _dpapi_decrypt(tok)
        if dec:
            txt = dec.decode("utf-8", errors="ignore").strip()
            if txt:
                return txt, "vault"

    for env_key in SECRET_ENV_MAP.get(name, ()):
        env_val = (os.environ.get(env_key) or "").strip()
        if env_val:
            return env_val, "env"

    return None, "none"


def get_secret_status(name: str) -> Dict[str, object]:
    val, source = get_secret(name)
    return {
        "configured": bool(val),
        "source": source,
        "masked_hint": mask_secret(val) if val else "",
    }


def set_secret(name: str, value: Optional[str]) -> Dict[str, object]:
    """Save an encrypted secret (or delete it from the vault if value is empty string)."""
    if name not in SECRET_ENV_MAP:
        raise ValueError(f"Unknown secret key: {name}")
    store = _read_vault_store()
    cleaned = (value or "").strip()
    if not cleaned:
        store.pop(name, None)
    else:
        store[name] = _dpapi_encrypt(cleaned.encode("utf-8"))
    _write_vault_store(store)
    return get_secret_status(name)
