#!/usr/bin/env python3
"""End-to-end check of the network emulation on a node (run inside the training image, after
``stage_and_serve.sh``): cached HTTPS pages via the replay proxy with curl and Python, same
bytes twice, deterministic 404s, replayed redirects, and from inside the RL sandbox (proxied
HTTPS works, direct connections fail).

    python scripts/posttrain/rl/web/netem_check.py --proxy http://127.0.0.1:8765 \\
        --ca-dir /tmp/oellm_rl_web/netem_ca --url https://en.wikipedia.org/wiki/Anarchism \\
        --redirect https://docs.python.org --sandbox rlimit

Prints one json report; exit status 0 iff every check passed.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from oellm_autoexp.rl.web.netem import apply_to_sandbox_config, sandbox_settings  # noqa: E402


def curl(url: str, env: dict, *extra: str) -> tuple[int, str, bytes, str]:
    """(returncode, http_code, body, stderr)."""
    proc = subprocess.run(["curl", "-sS", "--max-time", "20", "-w", "\n%{http_code}", *extra, url],
                          env=env, capture_output=True, timeout=60)
    body, _, code = proc.stdout.rpartition(b"\n")
    return proc.returncode, code.decode(), body, proc.stderr.decode(errors="replace")[-300:]


SANDBOX_SCRIPT = r"""
set -u
echo "CURL_PROXIED $(curl -sS --max-time 20 -o page.html -w '%{{http_code}}' '{url}') $(wc -c < page.html)"
echo "CURL_DIRECT $(curl -sS --noproxy '*' --max-time 5 -o /dev/null -w '%{{http_code}}' '{url}' 2>/dev/null)"
echo "CURL_DIRECT_ERR $(curl -sS --noproxy '*' --max-time 5 -o /dev/null '{url}' 2>&1 | tail -c 120)"
python3 - <<'PY'
import os, socket, urllib.request
body = urllib.request.urlopen('{url}', timeout=20).read()
print('PY_PROXIED', len(body))
for host, port in [('1.1.1.1', 443), ('127.0.0.1', {other_port}), ('{proxy_host}', {proxy_port})]:
    s = socket.socket(); s.settimeout(3)
    try:
        s.connect((host, port)); print('CONNECT_OK', host, port)
    except OSError as e:
        print('CONNECT_BLOCKED', host, port, e.errno)
    finally:
        s.close()
try:
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.sendto(b'x', ('1.1.1.1', 53)); print('UDP_OK')
except OSError as e:
    print('UDP_BLOCKED', e.errno)
print('SSL_CERT_FILE', os.environ.get('SSL_CERT_FILE'))
PY
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--proxy", required=True)
    ap.add_argument("--ca-dir", required=True)
    ap.add_argument("--url", action="append", required=True, help="cached URLs (expect 200)")
    ap.add_argument("--redirect", action="append", default=[], help="recorded redirects")
    ap.add_argument("--sandbox", default=None, help="sandbox backend (rlimit / bwrap / auto)")
    ap.add_argument("--workspace-root", default=None)
    args = ap.parse_args(argv)

    bundle = Path(args.ca_dir) / "public" / "ca-bundle.pem"
    settings = sandbox_settings(args.proxy, bundle)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **settings["env"]}
    report: dict = {"checks": {}, "details": {}}
    ok = report["checks"]

    if shutil.which("curl"):
        for url in args.url:
            rc1, code1, body1, err1 = curl(url, env)
            rc2, code2, body2, _ = curl(url, env)
            ok[f"curl 200 {url}"] = rc1 == 0 and code1 == "200" and len(body1) > 0
            ok[f"same bytes {url}"] = body1 == body2
            report["details"][url] = {"bytes": len(body1),
                                      "sha256": hashlib.sha256(body1).hexdigest()[:16],
                                      "stderr": err1}
        rc, code, body, err = curl("https://no-such-host.invalid/x?y=1", env)
        rc_b, code_b, body_b, _ = curl("https://no-such-host.invalid/x?y=1", env)
        ok["unknown -> 404, same bytes"] = code == code_b == "404" and body == body_b
        for url in args.redirect:
            rc, code, body, err = curl(url, env, "-o", "/dev/null", "-D", "-")
            ok[f"redirect replayed {url}"] = code in ("301", "302", "303", "307", "308")
            report["details"][url] = {"code": code}
        # only our CA (no system store) still verifies; a client without it refuses
        rc, code, _, _ = curl(args.url[0], env, "--cacert", str(Path(args.ca_dir) / "public" / "ca.crt"))
        ok["curl with only our CA"] = code == "200"
        env_sys = {k: v for k, v in env.items() if k not in ("CURL_CA_BUNDLE", "SSL_CERT_FILE")}
        rc, code, _, err = curl(args.url[0], env_sys, "--cacert", "/dev/null")
        ok["curl without our CA refuses"] = rc != 0
    try:
        import requests

        r1 = requests.get(args.url[0], proxies={"http": args.proxy, "https": args.proxy},
                          verify=str(bundle), timeout=20)
        ok["python requests 200"] = r1.status_code == 200
    except ImportError:
        report["details"]["requests"] = "not installed"
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": args.proxy}),
                                         urllib.request.HTTPSHandler(
                                             context=__import__("ssl").create_default_context(
                                                 cafile=str(bundle))))
    with opener.open(args.url[0], timeout=20) as resp:
        ok["python urllib 200"] = resp.status == 200

    if args.sandbox:
        import socket

        from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig, Workspace

        other = socket.socket()
        other.bind(("127.0.0.1", 0))
        other.listen(1)
        cfg = apply_to_sandbox_config({"backend": args.sandbox, "timeout_s": 60, "cpu_time_s": 30,
                                       "require": ["net", "fs"]}, {"ca_bundle": str(bundle)},
                                      args.proxy)
        box = Sandbox(SandboxConfig.from_dict(cfg))
        ws = Workspace.create(args.workspace_root)
        from urllib.parse import urlsplit

        p = urlsplit(args.proxy)
        script = SANDBOX_SCRIPT.format(url=args.url[0], other_port=other.getsockname()[1],
                                       proxy_host=p.hostname, proxy_port=p.port)
        try:
            res = asyncio.run(box.run_bash(script, ws))
        finally:
            other.close()
            ws.cleanup()
        out = res.stdout
        report["details"]["sandbox"] = {"backend": box.backend,
                                        "isolation": sorted(box.isolation),
                                        "stdout": out, "stderr": res.stderr[-500:]}
        ok["sandbox: proxied curl 200"] = "CURL_PROXIED 200" in out
        ok["sandbox: direct curl fails"] = "CURL_DIRECT 000" in out
        ok["sandbox: proxied python urllib"] = "PY_PROXIED" in out
        ok["sandbox: 1.1.1.1:443 blocked"] = "CONNECT_BLOCKED 1.1.1.1 443" in out
        ok["sandbox: other local port blocked"] = "CONNECT_BLOCKED 127.0.0.1" in out
        ok["sandbox: proxy port reachable"] = f"CONNECT_OK {p.hostname} {p.port}" in out
        ok["sandbox: UDP blocked"] = "UDP_BLOCKED" in out
    report["all_ok"] = all(ok.values())
    print(json.dumps(report, indent=1))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
