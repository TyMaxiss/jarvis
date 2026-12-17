"""Только выбранный локальный адрес, TLS с привязкой сертификата и одноразовый QR-код."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import ipaddress
import json
import os
import secrets
import socket
import ssl
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psutil

PORT = 47821
PAIR_TTL = 120
_LAN = tuple(ipaddress.IPv4Network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))


@dataclass(frozen=True)
class Interface:
    name: str
    address: str
    network: ipaddress.IPv4Network

    def accepts(self, peer: str) -> bool:
        try:
            ip = ipaddress.IPv4Address(peer)
        except ValueError:
            return False
        return (
            ip in self.network
            and any(ip in lan for lan in _LAN)
            and ip not in (self.network.network_address, self.network.broadcast_address)
            and peer != self.address
        )


def interfaces() -> list[Interface]:
    """Реальные IPv4-адреса активных интерфейсов. Никаких '*' и маршрутов через интернет."""
    result = []
    stats = psutil.net_if_stats()
    for name, addresses in psutil.net_if_addrs().items():
        if name not in stats or not stats[name].isup:
            continue
        for item in addresses:
            if item.family != socket.AF_INET or not item.netmask:
                continue
            try:
                local = ipaddress.IPv4Interface(f"{item.address}/{item.netmask}")
            except ValueError:
                continue
            if local.network.prefixlen > 30 or not any(local.network.subnet_of(lan) for lan in _LAN):
                continue
            result.append(Interface(name, item.address, local.network))
    return result


def _dpapi(data: bytes, *, decrypt: bool) -> bytes:
    """Привязка ключа к текущему пользователю Windows. В репозитории и config.yaml его нет."""
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("ptr", ctypes.c_void_p)]

    source = ctypes.create_string_buffer(data)
    plain = Blob(len(data), ctypes.cast(source, ctypes.c_void_p))
    result = Blob()
    dll = ctypes.WinDLL("crypt32", use_last_error=True)
    free = ctypes.WinDLL("kernel32").LocalFree
    free.argtypes = [ctypes.c_void_p]
    free.restype = ctypes.c_void_p
    convert = dll.CryptUnprotectData if decrypt else dll.CryptProtectData
    if not convert(ctypes.byref(plain), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.ptr, result.size)
    finally:
        free(result.ptr)


def _identity() -> bytes:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Jarvis LAN")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


def pairing_image(payload: str) -> str:
    import qrcode

    buffer = io.BytesIO()
    qrcode.make(payload, box_size=6, border=4).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class Access:
    """Один привязанный телефон. В QR — одноразовый секрет, постоянный выдаётся только по TLS."""

    def __init__(self, path: Path | None = None) -> None:
        self._file = path if sys.platform == "win32" else None
        self._lock = threading.Lock()
        self._identity = b""
        self._digest = ""
        self._ticket = ""
        self._expires = 0.0
        self.fingerprint = ""

    def context(self) -> ssl.SSLContext:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization

        with self._lock:
            if not self._identity:
                if self._file and self._file.is_file():
                    saved = json.loads(_dpapi(self._file.read_bytes(), decrypt=True))
                    self._identity = saved["identity"].encode("ascii")
                    self._digest = saved["digest"]
                else:
                    self._identity = _identity()
            # OpenSSL принимает имя файла. Временный файл содержит только зашифрованный ключ.
            cert = x509.load_pem_x509_certificate(self._identity)
            self.fingerprint = cert.fingerprint(hashes.SHA256()).hex()
            key = serialization.load_pem_private_key(self._identity, password=None)
            password = secrets.token_bytes(32).hex().encode()
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            with tempfile.NamedTemporaryFile(delete_on_close=False) as pem:
                pem.write(cert.public_bytes(serialization.Encoding.PEM))
                pem.write(
                    key.private_bytes(
                        serialization.Encoding.PEM,
                        serialization.PrivateFormat.PKCS8,
                        serialization.BestAvailableEncryption(password),
                    )
                )
                pem.close()
                context.load_cert_chain(pem.name, password=password)
            return context

    def _save(self, digest: str) -> None:
        if self._file:
            record = json.dumps({"identity": self._identity.decode("ascii"), "digest": digest})
            blob = _dpapi(record.encode(), decrypt=False)
            self._file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self._file.parent, delete=False) as tmp:
                tmp.write(blob)
            os.replace(tmp.name, self._file)
        self._digest = digest

    @property
    def paired(self) -> bool:
        with self._lock:
            return bool(self._digest or (not self._identity and self._file and self._file.is_file()))

    @property
    def seconds_left(self) -> int:
        with self._lock:
            return max(0, int(self._expires - time.monotonic() + 0.999))

    def issue(self, address: str, port: int = PORT) -> str:
        with self._lock:
            if not self.fingerprint:
                raise RuntimeError("Сначала включите подключение")
            self._ticket = secrets.token_urlsafe(32)
            self._expires = time.monotonic() + PAIR_TTL
            return f"jarvis1|{address}|{port}|{self.fingerprint}|{self._ticket}"

    def cancel(self) -> None:
        with self._lock:
            self._ticket, self._expires = "", 0

    def forget(self) -> None:
        with self._lock:
            self._ticket, self._expires = "", 0
            self._digest, self._identity, self.fingerprint = "", b"", ""
            if self._file:
                self._file.unlink(missing_ok=True)

    def authenticate(self, kind: str, secret: str) -> str | None:
        """Новый токен, пустая строка при повторном входе или None при отказе."""
        if not isinstance(secret, str) or not secret.isascii() or len(secret) != 43:
            return None
        with self._lock:
            if kind == "auth":
                digest = hashlib.sha256(secret.encode()).hexdigest()
                return "" if hmac.compare_digest(self._digest, digest) else None
            if kind != "pair" or time.monotonic() >= self._expires:
                return None
            if not hmac.compare_digest(self._ticket, secret):
                return None
            self._ticket, self._expires = "", 0
            token = secrets.token_urlsafe(32)
            self._save(hashlib.sha256(token.encode()).hexdigest())
            return token
