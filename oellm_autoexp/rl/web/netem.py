"""Network emulation for sandboxed tool use: an offline CA for the HTTPS replay proxy, and the
environment that points sandboxed processes at the proxy.

Layout of a CA directory (default ``<store dir>/netem_ca``, staged together with the store)::

    ca.crt  ca.key  leaf.key          the CA and the one key shared by all leaf certificates
    public/ca.crt                     the CA certificate alone        (readable in the sandbox)
    public/ca-bundle.pem              system CAs + our CA             (readable in the sandbox)
    public/wgetrc                     wget: ca_certificate + proxy on (readable in the sandbox)
    leaves/<host>.crt                 leaf certificates, made on first use and cached

Only ``public/`` is meant to be readable from inside the sandbox (``extra_ro_paths``); the keys
stay outside. The CA is offline-only: no machine outside our sandboxes trusts it.

Certificates are made with the ``openssl`` CLI (present in the training image and on every
login node; the image's Python has no ``cryptography``). One leaf costs two openssl calls,
~10-20 ms; each host's certificate is made once per node and cached on disk.

    python -m oellm_autoexp.rl.web.netem init-ca --dir /path/netem_ca
    python -m oellm_autoexp.rl.web.netem env --proxy http://127.0.0.1:8765 --dir /path/netem_ca
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Mapping, Sequence

CA_SUBJECT = "/O=oellm offline web/CN=oellm offline web CA"
CA_DAYS = 3650
LEAF_DAYS = 3650
SYSTEM_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",  # Debian / Ubuntu (training image)
    "/etc/pki/tls/certs/ca-bundle.crt",  # RHEL (MN5 host)
    "/etc/ssl/cert.pem",  # Alpine / macOS
)
# environment variables that make common clients trust a CA bundle
CA_ENV_VARS = ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
               "PIP_CERT", "GIT_SSL_CAINFO", "AWS_CA_BUNDLE", "HTTPLIB2_CA_CERTS")
PROXY_ENV_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy",
                  "ALL_PROXY")
_HOST_RE = re.compile(r"^[A-Za-z0-9._-]{1,253}$")


class CAError(RuntimeError):
    pass


def _openssl() -> str:
    exe = shutil.which("openssl")
    if exe is None:
        raise CAError("the openssl CLI is required to make certificates")
    return exe


def _run(argv: Sequence[str], stdin: bytes | None = None) -> bytes:
    proc = subprocess.run(list(argv), input=stdin, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=60)
    if proc.returncode != 0:
        raise CAError(f"{' '.join(argv[:3])} failed: {proc.stderr.decode(errors='replace')}")
    return proc.stdout


def _write_private(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _write_public(path: Path, data: bytes | str) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    if isinstance(data, str):
        data = data.encode()
    tmp.write_bytes(data)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def system_ca_bundle() -> str | None:
    for path in SYSTEM_BUNDLES:
        if os.path.isfile(path):
            return path
    try:
        import certifi

        return certifi.where()
    except ImportError:
        return None


class OfflineCA:
    """The CA in ``ca_dir``. ``ensure()`` creates it once; ``context_for(host)`` returns a TLS
    server context with a leaf certificate for ``host`` (made on first use, cached)."""

    def __init__(self, ca_dir: str | os.PathLike, leaf_dir: str | os.PathLike | None = None):
        self.dir = Path(ca_dir)
        self.ca_crt = self.dir / "ca.crt"
        self.ca_key = self.dir / "ca.key"
        self.leaf_key = self.dir / "leaf.key"
        self.public = self.dir / "public"
        self.bundle = self.public / "ca-bundle.pem"
        # leaves go next to the CA unless that is read-only (a staged copy): then $TMPDIR
        self.leaf_dir = Path(leaf_dir) if leaf_dir else self.dir / "leaves"
        self._contexts: dict[str, ssl.SSLContext] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ CA
    def exists(self) -> bool:
        return self.ca_crt.is_file() and self.ca_key.is_file() and self.leaf_key.is_file()

    def ensure(self) -> "OfflineCA":
        if not self.exists():
            self._create()
        if not self.bundle.is_file():
            self.write_public()
        return self

    def _create(self) -> None:
        exe = _openssl()
        self.dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.dir) as tmp:
            ext = Path(tmp) / "ca.ext"
            ext.write_text(
                "[req]\ndistinguished_name=dn\n[dn]\n[v3_ca]\n"
                "basicConstraints=critical,CA:TRUE,pathlen:0\n"
                "keyUsage=critical,keyCertSign,cRLSign\n"
                "subjectKeyIdentifier=hash\n"
            )
            key = Path(tmp) / "ca.key"
            _run([exe, "genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256",
                  "-out", str(key)])
            crt = _run([exe, "req", "-x509", "-new", "-key", str(key), "-subj", CA_SUBJECT,
                        "-days", str(CA_DAYS), "-sha256", "-config", str(ext),
                        "-extensions", "v3_ca"])
            leaf = _run([exe, "genpkey", "-algorithm", "EC", "-pkeyopt",
                         "ec_paramgen_curve:P-256"])
            _write_private(self.ca_key, key.read_bytes())
            _write_private(self.leaf_key, leaf)
            _write_public(self.ca_crt, crt)
        self.write_public()

    def write_public(self, system_bundle: str | None = None) -> Path:
        """public/{ca.crt, ca-bundle.pem (system CAs + ours), wgetrc}."""
        self.public.mkdir(parents=True, exist_ok=True)
        os.chmod(self.public, 0o755)
        ca = self.ca_crt.read_text()
        _write_public(self.public / "ca.crt", ca)
        system_bundle = system_bundle or system_ca_bundle()
        parts = []
        if system_bundle and os.path.isfile(system_bundle):
            parts.append(Path(system_bundle).read_text().rstrip("\n") + "\n")
        parts.append("# oellm offline web CA\n" + ca)
        _write_public(self.bundle, "".join(parts))
        _write_public(self.public / "wgetrc",
                      f"ca_certificate = {self.bundle}\nuse_proxy = on\n")
        return self.bundle

    # ------------------------------------------------------------------ leaves
    def _leaf_paths(self, host: str) -> Path:
        return self.leaf_dir / f"{host}.crt"

    def leaf_cert(self, host: str) -> Path:
        """Path of the leaf certificate for ``host`` (made and cached on first use)."""
        host = host.lower().rstrip(".")
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        if not _HOST_RE.match(host.replace(":", "")):
            raise CAError(f"invalid host name {host!r}")
        crt = self._leaf_paths(host.replace(":", "_"))
        if crt.is_file():
            return crt
        with self._lock:
            lock = self._locks.setdefault(host, threading.Lock())
        with lock:
            if crt.is_file():
                return crt
            self.leaf_dir.mkdir(parents=True, exist_ok=True)
            try:
                ipaddress.ip_address(host)
                san = f"IP:{host}"
            except ValueError:
                san = f"DNS:{host}"
            exe = _openssl()
            # deterministic serial per (CA, host); < 2^159, positive
            serial = "0x" + hashlib.sha1(self.ca_crt.read_bytes() + host.encode()).hexdigest()[1:]
            with tempfile.TemporaryDirectory(dir=self.leaf_dir) as tmp:
                ext = Path(tmp) / "leaf.ext"
                ext.write_text(
                    f"subjectAltName={san}\nbasicConstraints=critical,CA:FALSE\n"
                    "keyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\n"
                    "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid:always\n"
                )
                cn = host if len(host) <= 64 else host[:64]
                csr = _run([exe, "req", "-new", "-key", str(self.leaf_key), "-subj",
                            f"/CN={cn}"])
                pem = _run([exe, "x509", "-req", "-CA", str(self.ca_crt), "-CAkey",
                            str(self.ca_key), "-set_serial", serial, "-days", str(LEAF_DAYS),
                            "-sha256", "-extfile", str(ext)], stdin=csr)
            _write_public(crt, pem)
        return crt

    def context_for(self, host: str) -> ssl.SSLContext:
        host = host.lower().rstrip(".")
        ctx = self._contexts.get(host)
        if ctx is not None:
            return ctx
        crt = self.leaf_cert(host)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.set_alpn_protocols(["http/1.1"])  # no HTTP/2
        ctx.load_cert_chain(str(crt), str(self.leaf_key))
        with self._lock:
            self._contexts.setdefault(host, ctx)
        return self._contexts[host]


def default_ca_dir(store_path: str | os.PathLike) -> Path:
    return Path(store_path).resolve().parent / "netem_ca"


def leaf_dir_for(ca_dir: str | os.PathLike) -> Path:
    """Where leaves are cached: next to the CA if writable, else under $TMPDIR."""
    ca_dir = Path(ca_dir)
    leaves = ca_dir / "leaves"
    if os.access(ca_dir, os.W_OK) or os.access(leaves, os.W_OK):
        return leaves
    tag = hashlib.sha1(str(ca_dir.resolve()).encode()).hexdigest()[:10]
    return Path(os.environ.get("TMPDIR", "/tmp")) / f"oellm_netem_leaves_{os.getuid()}_{tag}"


# --------------------------------------------------------------------------- sandbox side


def sandbox_settings(proxy_url: str, ca_bundle: str | os.PathLike,
                     no_proxy: str = "", extra_env: Mapping[str, str] | None = None,
                     assume_files: bool = False) -> dict:
    """Settings that route sandboxed processes through the replay proxy.

    Returns ``{"env", "allow_connect_ports", "extra_ro_paths"}`` for ``SandboxConfig``:
    proxy variables (both cases), every common CA-bundle variable pointing at ``ca_bundle``
    (system CAs + our CA), the proxy's port as the only TCP port the sandbox may connect to,
    and the bundle's directory as an extra read-only path. ``assume_files``: the public files
    are made later on the node (``stage_and_serve.sh``); include ``WGETRC`` without checking."""
    from urllib.parse import urlsplit

    parts = urlsplit(proxy_url if "://" in proxy_url else "http://" + proxy_url)
    if not parts.hostname or not parts.port:
        raise ValueError(f"proxy url needs host and port: {proxy_url!r}")
    proxy = f"http://{parts.hostname}:{parts.port}"
    bundle = str(Path(ca_bundle).absolute())
    env = {k: proxy for k in PROXY_ENV_VARS}
    env.update({k: bundle for k in CA_ENV_VARS})
    env["no_proxy"] = env["NO_PROXY"] = no_proxy
    wgetrc = Path(bundle).with_name("wgetrc")
    if assume_files or wgetrc.is_file():
        env["WGETRC"] = str(wgetrc)
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env.update(extra_env or {})
    return {"env": env, "allow_connect_ports": [int(parts.port)],
            "extra_ro_paths": [str(Path(bundle).parent)]}


def apply_to_sandbox_config(sandbox: Mapping | None, netem: Mapping, web_url: str | None,
                            store_path: str | None = None) -> dict:
    """Merge :func:`sandbox_settings` into a ``sandbox:`` config dict (agents.py hook).

    ``netem`` keys (all optional): ``proxy`` (URL; default ``web_url``, i.e. the node's
    offline-web service started with ``proxy: true``), ``ca_dir`` (default
    ``<store dir>/netem_ca``), ``ca_bundle`` (default ``<ca_dir>/public/ca-bundle.pem``),
    ``no_proxy``, ``env`` (extra variables)."""
    cfg = dict(sandbox or {})
    proxy = netem.get("proxy") or web_url
    if not proxy:
        raise ValueError("netem needs a proxy url (netem.proxy, or web_url / web_autostart)")
    bundle = netem.get("ca_bundle")
    if not bundle:
        ca_dir = netem.get("ca_dir") or (default_ca_dir(store_path) if store_path else None)
        if ca_dir is None:
            raise ValueError("netem needs ca_bundle or ca_dir (or web_autostart.store)")
        bundle = Path(os.path.expandvars(str(ca_dir))) / "public" / "ca-bundle.pem"
    settings = sandbox_settings(proxy, os.path.expandvars(str(bundle)),
                                no_proxy=netem.get("no_proxy", ""), extra_env=netem.get("env"))
    cfg["env"] = {**dict(cfg.get("env") or {}), **settings["env"]}
    ports = list(cfg.get("allow_connect_ports") or [])
    cfg["allow_connect_ports"] = sorted(set(ports) | set(settings["allow_connect_ports"]))
    cfg["extra_ro_paths"] = list(dict.fromkeys(
        list(cfg.get("extra_ro_paths") or []) + settings["extra_ro_paths"]))
    return cfg


def autostart_kwargs(web_autostart: Mapping, netem: Mapping | None) -> dict:
    """``ensure_service`` flags from a ``web_autostart:`` block: ``proxy`` / ``ca_dir`` keys;
    with ``netem`` set the service is always a proxy with HTTPS (default CA dir next to the
    store)."""
    ca_dir = web_autostart.get("ca_dir") or (netem or {}).get("ca_dir")
    if netem is not None and not ca_dir:
        ca_dir = default_ca_dir(os.path.expandvars(web_autostart["store"]))
    stage_from = web_autostart.get("stage_from")
    return {"proxy": bool(web_autostart.get("proxy")) or netem is not None,
            "ca_dir": os.path.expandvars(str(ca_dir)) if ca_dir else None,
            "stage_from": os.path.expandvars(str(stage_from)) if stage_from else None}


# --------------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="offline CA + sandbox env for the replay proxy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init-ca", help="create the CA (once) and public/ca-bundle.pem")
    a.add_argument("--dir", required=True)
    a.add_argument("--system-bundle", default=None)
    b = sub.add_parser("leaf", help="make (or show) the leaf certificate of hosts")
    b.add_argument("--dir", required=True)
    b.add_argument("hosts", nargs="+")
    e = sub.add_parser("env", help="print the sandbox settings as json (or shell exports)")
    e.add_argument("--proxy", required=True)
    e.add_argument("--dir", required=True, help="CA dir (bundle = DIR/public/ca-bundle.pem)")
    e.add_argument("--shell", action="store_true")
    e.add_argument("--compact", action="store_true",
                   help="one-line json (e.g. RL_SANDBOX_CONFIG for the sandbox service)")
    e.add_argument("--assume-files", action="store_true",
                   help="the CA dir is staged later on the node: do not check for wgetrc")
    args = ap.parse_args(argv)
    if args.cmd == "init-ca":
        ca = OfflineCA(args.dir).ensure()
        ca.write_public(args.system_bundle)
        print(ca.bundle)
    elif args.cmd == "leaf":
        ca = OfflineCA(args.dir, leaf_dir_for(args.dir)).ensure()
        for host in args.hosts:
            print(ca.leaf_cert(host))
    else:
        s = sandbox_settings(args.proxy, Path(args.dir) / "public" / "ca-bundle.pem",
                             assume_files=args.assume_files)
        if args.shell:
            import shlex

            for k, v in s["env"].items():
                print(f"export {k}={shlex.quote(v)}")
        else:
            print(json.dumps(s, separators=(",", ":")) if args.compact else json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
