# Network emulation for RL tool use (offline web on MN5)

Status 2026-12-10. Implemented, unit-tested locally, and checked end to end on the MN5 login node
inside the training image (§8). Not yet run in an RL job. Labels: [V] verified, [est.] estimate.

MN5 compute nodes have no internet, and RL needs the same answer for the same request. So sandboxed
programs (`curl`, `python -c "requests.get(...)"`, `pip`, `wget`, ...) see an **emulated web**. A
node-local replay proxy answers HTTP and HTTPS from a recorded page cache, and anything not
recorded gets a fixed 404. The cache is built where there is internet, from the URLs that occur in
our training data, plus Wikipedia from its dumps.

Code: `oellm_autoexp/rl/web/` (`netem.py`, `service.py`, `store.py`, `recorder.py`, `urls.py`,
`wiki.py`). Scripts: `scripts/posttrain/rl/web/`. Tests: `tests/unit/rl/test_web*.py`.

## 1. Architecture

```
build (workstation / JUPITER login, internet)                 MN5 rollout node (no internet)
───────────────────────────────────────────                   ───────────────────────────────────────────────
training data ──urls.py extract──> seeds.jsonl                stage_and_serve.sh: GPFS store -> /tmp/oellm_rl_web
                                     │                          service.py serve --proxy --ca-dir   (127.0.0.1:8765)
                     recorder.py ◄───┘ (robots, rate limits,      ├─ /search /fetch       <- web_search / web_fetch tools
                         │              redirects, resume)        ├─ GET http://...       <- http_proxy
Wikipedia dumps ──wiki.py┤                                        └─ CONNECT host:443     <- https_proxy
                         ▼                                             TLS with a leaf cert for host (offline CA)
                  web.sqlite (pages + FTS5) + netem_ca/                ▼
                         │ finalize                              sandboxed command (rlimit + Landlock + seccomp)
                         └── stage_to_mn5.sh / hpctransfer ──>     env: https_proxy, SSL_CERT_FILE, ... = ours
                             /gpfs/scratch/.../posttrain/rl/web/   TCP connect allowed ONLY to port 8765;
                                                                   other TCP, UDP / DNS denied
```

- **One SQLite file** (`web.sqlite`) holds the pages, keyed by normalized URL, with a BM25 index
  (FTS5) and the recorded redirects, SERPs and fetch failures. Next to it is `netem_ca/` (the
  offline CA). Both are staged together.
- **One service per node** (`service.py`): a stdlib `ThreadingHTTPServer` on `127.0.0.1`.
  - It serves the tools' JSON endpoints and acts as the replay proxy.
  - It opens the store read-only and `immutable`, with one SQLite connection per thread.
  - The listen backlog is 1024, because many sandboxes connect at once.
- **HTTPS (MITM).** On `CONNECT host:port` the proxy:
  - answers `200`;
  - peeks the first byte: TLS, or plain HTTP through the tunnel;
  - terminates TLS with a leaf certificate for `host`, signed by our CA;
  - serves the requests inside the tunnel from the cache, with keep-alive.
- **Certificates.** Made with the `openssl` CLI: the training image's Python has no
  `cryptography`, but `/usr/bin/openssl` 3.0.13 is present (also on alogin2 and the JUPITER login).
  - One EC P-256 CA, and one EC key shared by all leaves.
  - A leaf is made on the first request for a host: two openssl calls, ~45-60 ms [V]. It is then
    cached on disk in `netem_ca/leaves/`, or under `$TMPDIR` if the CA dir is read-only.
  - Leaves carry SAN (DNS or IP), serverAuth EKU, SKI/AKI, and ALPN `http/1.1` (no HTTP/2).

## 2. Replay semantics

| request | response |
|---|---|
| cached page | recorded status + body; HTML as recorded; text-only pages recorded as `text/html` (the HF Wikipedia dump) wrapped in a minimal `<h1>` + `<p>` page; JSON / plain text / CSV with their content type + `charset=utf-8` |
| recorded redirect | the recorded 301 / 302 / 307 / 308 + `Location` (absolute); clients follow it to the cached target |
| recorded 404 etc. | the recorded status and body |
| anything else | `404` + a fixed "not available in the offline web cache" HTML page |
| `HEAD` | headers only (same `Content-Length`) |
| `POST` / `PUT` / `DELETE` / `PATCH` / `OPTIONS` | `405`, `Allow: GET, HEAD` (body read and discarded) |
| `Accept-Encoding: gzip` | gzip with `mtime=0` for bodies ≥ 1 KiB |

- **Determinism.** The `Date` header is fixed (`Mon, 01 Jun 2026 00:00:00 GMT`) and `Server` has no
  Python version. Same request, same response bytes [V]. TLS record bytes differ per connection, as
  in real TLS.
- **Cache keys.** `store.normalize_url`:
  - no scheme (http and https share a key), lower-case host, no `www.`;
  - no default port, fragment or tracking params; sorted query; no trailing slash.
  - Wikimedia: `en.m.wikipedia.org` maps to `en.wikipedia.org`, spaces to `_`, and
    `/w/index.php?title=X` to `/wiki/X`.
  - Redirects between URLs with the same key (http to https, `www.`, trailing slash) are not
    stored; the target is served directly.
- **Redirect rows.** The recorder stores every hop of a redirect chain as its own row (status 3xx
  plus Location), and the page under its final URL.
  - `PageStore.get()` follows the chain, so `web_fetch` / `/fetch` return the target page.
  - The proxy passes `follow_redirects=False` and replays the hop.

## 3. Sandbox integration

`netem.sandbox_settings(proxy_url, ca_bundle)` returns a `SandboxConfig` override:

- `env`:
  - `http_proxy`, `https_proxy`, `all_proxy` (both cases) = `http://127.0.0.1:8765`;
  - `no_proxy` = `""`;
  - `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `NODE_EXTRA_CA_CERTS`, `PIP_CERT`,
    `GIT_SSL_CAINFO`, `AWS_CA_BUNDLE`, `HTTPLIB2_CA_CERTS` = `netem_ca/public/ca-bundle.pem`
    (system CAs + ours);
  - `WGETRC` (sets `ca_certificate`);
  - `PIP_DISABLE_PIP_VERSION_CHECK=1`.
- `allow_connect_ports: [8765]`: Landlock TCP-connect rules (the sandbox agent's `SandboxConfig`
  field). Every other port is denied (`EACCES`), seccomp denies UDP (no DNS), and the sandbox keeps
  the host network namespace so that `127.0.0.1:8765` is reachable.
- `extra_ro_paths: [netem_ca/public]`: only the public dir is readable from inside the sandbox; the
  CA keys are not.

**RL job, default remote sandbox** (`RL_SANDBOX=1`: tools run in the sandbox service on every vLLM
node). The proxy must run on the rollout nodes, and the isolation settings go to the sandbox service.
`rl_node.sh` needs no edit; set two variables in the job environment
(`config/experiments/korbi/posttrain/rl_ambitious_mn5.yaml`):

```bash
RL_ROLLOUT_NODE_HOOK='bash scripts/posttrain/rl/web/stage_and_serve.sh /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/web_v1'
RL_SANDBOX_CONFIG='<output of the next command>'
python -m oellm_autoexp.rl.web.netem env --proxy http://127.0.0.1:8765 \
    --dir /tmp/oellm_rl_web/netem_ca --compact --assume-files
```

- The hook runs in the background before the services start. It copies the store to
  `/tmp/oellm_rl_web` (a 50 GB copy from GPFS takes about a minute [est.]) and starts the proxy;
  the first tool call comes after vLLM is up, which takes minutes.
- If the proxy cannot start (no space, missing store), the hook log says so
  (`$RL_RUN_DIR/vllm_logs/<host>.hook.log`). Proxied requests then fail with "connection refused";
  nothing reaches the internet.
- To make that a hard failure, use this line instead of the hook, in the rollout-node branch of
  `rl_node.sh` before `start_sandbox`:

  ```bash
  [ -n "${RL_WEB_STORE:-}" ] && { bash scripts/posttrain/rl/web/stage_and_serve.sh "$RL_WEB_STORE" || exit 1; }
  ```

**`web_search` / `web_fetch` tools** run in the agent on the trainer nodes and need the store there
too. `web_autostart` copies it from GPFS on first use:

```yaml
- agent_type: OellmToolUseAgent
  agent_args:
    tools: [web, exec]
    web_autostart:
      store: /tmp/oellm_rl_web/web.sqlite        # node-local
      stage_from: ${OELLM_RL_WEB}/web.sqlite     # finalized store on GPFS (+ netem_ca/ next to it)
      port: 8765
      proxy: true                                # optional: also replay HTTP(S) on this node
    netem: {}                                    # local sandbox only (RL_SANDBOX=0): proxy + CA env,
                                                 # allow_connect_ports, extra_ro_paths merged into `sandbox:`
```

`netem` keys, all optional:
- `proxy`: default = the `web_autostart` service;
- `ca_dir`: default `<store dir>/netem_ca`;
- `ca_bundle`;
- `no_proxy`;
- `env`: extra variables.

In remote mode the agent ignores isolation keys (the sandbox service's `RL_SANDBOX_CONFIG` sets
them), so there `netem:` only turns on `proxy` / `ca_dir` for the trainer-side service.

The bwrap backend also works: with `allow_connect_ports` the sandbox keeps `--share-net` and
applies the Landlock port rules. Apptainer task images get a fresh network namespace, so they cannot
reach the proxy.

## 4. Building the cache

Everything runs on a machine with internet. `scripts/posttrain/rl/web/build_store.sh` chains all
the steps; each is also a CLI. Use the JUPITER login for full-scale builds: 72 cores, a 1.3 TB
local `/tmp`, no CPU limit, and fast HF / Wikimedia downloads. This workstation has a slow uplink
(~5 MB/s to MN5) and a nearly full disk.

1. **URL seeds from training data** (`urls.py extract`):
   - Inputs: jsonl / `.gz` / `.zst` (every string value, or only `--fields`), parquet, or text.
   - URLs are found by regex (http(s) and bare `www.`), then cleaned: trailing punctuation,
     unbalanced brackets (markdown `[t](url)`, prose parentheses), HTML entities in `href`, and
     JSON-escaped slashes.
   - They are counted per cache key and filtered by the domain policy (below).
   - Output: `seeds.jsonl` ranked by count (`{url, key, count, host, rule}`),
     `seeds.wikipedia.jsonl` (served from the dump, not crawled), and `seeds.stats.json`.
2. **Policy** (`UrlPolicy`; override with `--policy policy.json`, `mode: allowlist | denylist`):
   - **Allowed:** static reference sites.
     - Wikipedia and its sister projects (articles only), Wikidata items.
     - Language and library docs: docs.python.org, readthedocs, MDN, cppreference, docs.rs, Go,
       Java, .NET, Node, numpy / pandas / scipy / sklearn / torch / HF docs, man pages, the Arch
       wiki, RFCs, W3C / WHATWG.
     - arXiv `/abs/`; GitHub repo pages and `blob`/`tree` pages; raw.githubusercontent.com.
     - Stack Exchange questions; PyPI / npm / crates.io package pages.
     - OEIS, MathWorld, SEP, PubMed / PMC, Britannica.
   - **Denied:**
     - binary downloads by extension (archives, wheels, models, media, PDF, office, images);
     - login / auth / account / cart paths, token query params;
     - social sites, URL shorteners, trackers and ads, search-engine result pages, shops and
       payment, private-docs hosts (Google Docs, Dropbox, SharePoint);
     - placeholder hosts (example.com, `*.test`, `*.local`, ...), IP addresses, localhost;
     - `api.*` hosts and `/api/` paths.
3. **Crawl** (`recorder.py`; `build_store.sh` step 2):
   - Polite: honours robots.txt incl. Crawl-delay (capped at 30 s), ≥ 1 s per host, seeds
     interleaved across hosts so the workers spread over sites.
   - Pages over 2 MiB and non-text types are skipped.
   - Redirect hops are recorded; real 4xx are stored as 4xx.
   - 5xx, 429, network errors, robots refusals, oversize and non-text pages go to `fetch_log` and
     are skipped on the next run (`--retry-failed` retries them). A rerun therefore resumes.
   - Optional: `--follow-links N` with `--follow-policy same-host | policy | any`;
     `--max-per-host` for sample crawls.
   - **Opt-outs (copyright / TDM; findings of `docs/aiact/copyright_policy.md`):**
     - robots.txt: a 5xx / 429 / unreachable robots.txt means disallow all (RFC 9309 §2.3.1.4);
       4xx means allow all. The final URL after redirects is checked too.
     - `X-Robots-Tag` and `<meta name="robots">` (unscoped, or scoped to our token
       `oellm-offline-web-recorder`) with `noai`, `none`, `noindex` or `noarchive` skip the
       page. `noimageai` is counted, not enforced, because images are never recorded.
     - TDMRep: a `tdm-reservation: 1` header or meta, or a matching rule with reservation 1 in
       `/.well-known/tdmrep.json`, skips the page.
     - Every decision (stored, or skipped with its reason) goes to the store's `crawl_log`. The
       crawl prints `optouts_honoured` (counts per reason).
     - User-Agent: `oellm-offline-web-recorder/1.0 (+https://openeurollm.eu/; ...)`, set with
       `--user-agent`. **TODO:** add a crawler contact mailbox once one exists.
     - Pages crawled before these fixes (2026-12-10 before 10:00: the workstation sample in
       `netem_test` and the first JUPITER crawl) are test data only. The non-compliant crawl
       part on MN5 was deleted, and `jupiter_build_web_v1.sh` re-crawls.
4. **Wikipedia from dumps** (`wiki.py`; never crawl Wikipedia):
   - `hf`: the `wikimedia/wikipedia` parquet (url, title, clean text). Small and fast, but no links.
     English `20231101.en` is 41 files / 11.6 GB.
   - `enterprise`: Wikimedia Enterprise HTML dumps (ndjson in `.json.tar.gz`), streamed from a file
     or straight from the URL.
     - Records carry the Parsoid HTML (links work through `<base href>`), the URL and the redirects
       (stored as aliases). Parsoid bookkeeping attributes are stripped.
     - Text extraction runs in `--workers` processes.
     - English is 140 GB compressed, so too big for node-local disk. Use it for Simple English or a
       subset.
5. **Combine and finish:**
   - `service.py merge --store dst src...`: first key wins, FTS refilled.
   - Licences: the `licenses` table holds a licence and attribution URL per page. The Wikipedia
     ingest records CC BY-SA 4.0 (Enterprise: the record's own licence) with the article history
     (`<url>?action=history`) as attribution. Stores ingested earlier get them with
     `service.py license --store S --source wikipedia`.
   - `netem.py init-ca --dir <store dir>/netem_ca`, once per store.
   - `service.py finalize`: WAL checkpoint, `journal_mode=DELETE`, FTS optimize, `VACUUM`.
   - `urls.py coverage --seeds seeds.wikipedia.jsonl --store web.sqlite`.

**Measured** (2026-12-10):

| step | input | result |
|---|---|---|
| seeds | Dolci-Instruct-SFT (15 parquet, 2.9 GB; HF cache on the workstation) | 1,187,590 URL occurrences, 571,043 unique keys → **55,062 allowlisted seeds** + 2,893 Wikimedia URLs; 1 min 49 s with 8 processes. Denied occurrences: not allowlisted 615k, `api` 185k, download 116k, social 38k, placeholder 35k. arXiv `/abs/` dominates (162k occurrences, one abstract 90k times), then GitHub repos (9.3k) |
| crawl, workstation (before the opt-out fixes; test only) | top 400 seeds, ≤ 8 per host | 365 fetched, 26 robots, 2 too large, 1 non-text, 1 network; 88 redirect rows; ~5 min |
| crawl, JUPITER (before the opt-out fixes; superseded) | 2,329 seeds (≤ 30 per host) | 2,158 fetched, 120 robots, 12 too large, 7 network, 3 non-text, 2 × 502, 27 already cached; ~14 min |
| Wikipedia HF, Simple English | 1 parquet, 157 MB | 241,787 pages, 529 MB store, 34 s (workstation) |
| Wikipedia HF, English shard 0/41 | 420 MB | 156,289 pages, +1.2 GB, 49 s (workstation, 3.2k pages/s) |
| Wikipedia HF, English full | 41 files, 11.6 GB (downloaded on JUPITER in 10 s) | 6.4M pages; the ingest ran at ~1.2k pages/s on the JUPITER login node's local `/tmp` and had reached 5.64M pages at 09:44 when JUPITER went into maintenance (unfinished; `jupiter_build_web_v1.sh` redoes it in ~90 min). Store ~30 GB [est.: 22.5 GB at 4.66M pages] |
| Wikipedia Enterprise HTML, Simple English | 2.2 GB `.tar.gz`, streamed | 260k pages, 3.0 GB store, ~8 min (JUPITER, 24 processes, 540 pages/s); a 5,000-page sample stores 10.8 KB/page |

[est.] English Enterprise HTML would be ~6.9M pages × ~30 KB ≈ 200 GB, so the plain-text dump is
the default for English. Ingest is CPU-bound in one process: the JUPITER login node does ~1.1k
pages/s, the workstation ~3k/s. On `/e/scratch` the ingest crawled at <1k/s, so ingest on local
`/tmp` and copy the finished file.

## 5. Staging and serving on MN5

- **Workstation to MN5** (small stores): `scripts/posttrain/rl/web/stage_to_mn5.sh <store_dir> <name>`.
  - Destination: `marenostrum_new:/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/<name>/`.
  - It refuses unfinalized stores (WAL present or journal mode not DELETE), copies `web.sqlite`,
    `netem_ca/` (without leaves), `seeds/` and `stats.json`, and checks sizes. `VERIFY=sha`
    re-hashes on the login node.
- **JUPITER to MN5** (large stores; no data through the workstation):
  `scripts/posttrain/rl/web/jupiter_to_mn5.sh <jupiter_dir> <mn5_dir> [16 streams] [2G pieces]`.
  - hpctransfer opens its own logins to `login0X.jupiter.fz-juelich.de`, which ask for TOTP and
    fail from here. This script instead reuses the shared `ssh jupiter` control master: it
    forwards the local agent over a `-R` socket, starts ONE detached job on the login node, and
    polls every 60 s.
  - The job splits big files and rsyncs the pieces in parallel to `transfer1-4.bsc.es`; MN5 joins
    them and checks sha256 [V on a small dir; ~12 MB/s per stream measured].
  - Every agent shares the JUPITER master, and sshd allows ~10 sessions on it, so keep sessions
    few.

- **Per node:** `scripts/posttrain/rl/web/stage_and_serve.sh <gpfs_store_dir> [/tmp/oellm_rl_web] [8765]`,
  inside the training image.
  - Under `flock`: copies the store once (checks free space), copies the CA keys, rewrites
    `public/` with the node's system CAs and node-local paths, and starts the service detached.
  - Waits for `/health` and writes `<local>/netem.env` (shell exports for manual use).
  - Idempotent: a healthy service is reused. Stop with `kill $(cat /tmp/oellm_rl_web/service.pid)`;
    the job end kills it anyway.
- **Disk.** Node-local `/tmp` holds the store. The alogin2 `/tmp` has 191 GB free. Check `df /tmp`
  on the rollout nodes before using a ~50 GB English store [open].
- **Check a node:** `python scripts/posttrain/rl/web/netem_check.py --proxy http://127.0.0.1:8765
  --ca-dir /tmp/oellm_rl_web/netem_ca --url <cached https url> --redirect <recorded redirect>
  --sandbox rlimit`.

Stores on MN5 (`/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/`):

| name | contents | size |
|---|---|---|
| `netem_test` (test only) | English Wikipedia shard 0/41 (HF text), 5,000 Simple English Enterprise HTML pages, 446 rows crawled before the opt-out fixes | 1.26 GB |
| `web_v1` | **not built yet**: English Wikipedia (HF text) + Simple English (Enterprise HTML) + a compliant crawl of the Dolci seeds | ~35 GB [est.] |

**Building web_v1** (next JUPITER window): copy the code tree to
`$W=/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2/web/code`, then start
`setsid nohup bash $W/code/scripts/posttrain/rl/web/jupiter_build_web_v1.sh > $W/logs/web_v1.log 2>&1 &`.
- It is resumable per part and smoke-tested locally on tiny inputs. It takes ~2.5 h:
  ~90 min English ingest, ~10 min Simple English, ~15 min crawl, then merge and finalize.
- Then run `jupiter_to_mn5.sh $W/web_v1 /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/web_v1`.

JUPITER (`$W`, group `datasets`, no purge) already has:
- `dl/wikipedia/20231101.en` (the 11 GB HF dump);
- `parts/simplewiki_html.sqlite` (260k pages, 3.0 GB; no licence rows yet: the merge step
  backfills them);
- `parts/crawl.sqlite` (the pre-fix crawl; overwritten by the rebuild, do not use);
- `seeds/` (the Dolci seed lists) and `code/`.

A partial English store may survive in the login node's `/tmp/poeppel1_web`; the script ignores
it.

## 6. Throughput

`scripts/posttrain/rl/web/load_test.py` starts the service as its own process and runs C clients
over a pool of client processes. Each request opens a fresh CONNECT + TLS handshake, as one sandboxed
`curl` does; `https-keepalive` reuses one tunnel per client. 10 % of requests are misses.

| where | store | mode | concurrency | req/s | p50 / p90 / p99 latency | errors | server CPU |
|---|---|---|---|---|---|---|---|
| workstation | 10k synthetic pages | https | 200 | 1,447 | 130 / 145 / 190 ms | 0 / 4000 | 7.2 s |
| workstation | 10k synthetic pages | https-keepalive | 200 | 1,713 | 121 / 131 / 168 ms | 0 | 5.9 s |
| workstation | 10k synthetic pages | http | 200 | 2,708 | 69 / 82 / 96 ms | 0 | 3.4 s |
| MN5 alogin2, training image | `netem_test` (20k real URLs) | https | 200 | 922 | 212 / 226 / 233 ms | 0 / 4000 | 8.7 s |
| MN5 alogin2, training image | `netem_test` | https-keepalive | 200 | 1,817 | 61 / 87 / 645 ms | 0 | 3.0 s |

One GIL-bound process does ~1-1.5k HTTPS requests/s. A rollout step issues 512 prompts × 8 samples ×
~10 web calls ≈ 40k requests [est.], spread over a step of minutes and over the rollout nodes, so a
single process per node suffices. Latency at 200 concurrent clients is queueing
(concurrency / throughput); one request costs ~2 ms of server CPU.

## 7. Limits and later work

- **GET / HEAD only.** No POST, so no form posts, logins or APIs (`api.*` hosts are not crawled
  either). Function-calling tasks use the mocked tools (`tools/mock_api.py`).
- **No WebSockets, no HTTP/2** (ALPN offers only `http/1.1`), **no binary assets.** Non-text types
  are not recorded, so images, PDFs and archives get a 404. Pages render without their images.
- **No search-engine pages.** `google.com/search` etc. return 404; search goes through the
  `web_search` tool (recorded SERPs + BM25).
- **Coverage.** Only recorded URLs exist. On a miss the model sees a deterministic 404 that says
  the page is not in the offline cache. Wikipedia URLs in the training data are covered by the dump
  (coverage via `urls coverage`; the HF dump has no redirect titles, so old titles miss).
- **pip / package mirrors (later).** A PyPI simple index for an allowlisted set of wheels could be
  served by the same proxy: record `pypi.org/simple/<pkg>/` plus the wheel files from
  `files.pythonhosted.org`, and store binaries in a blob table. Then `pip install` works in the
  sandbox, with `PIP_CERT` already set.
- **Contamination.** The crawl follows training-data URLs. Before RL, filter the store against the
  eval suites' answer pages (benchmark mirrors, dataset viewers), as for the browse-QA tasks
  (`rl_environments.md` §5).
- **TLS fingerprinting / certificate pinning.** Clients that pin certificates (some SDKs) fail; that
  is acceptable offline.

## 8. Tests

| suite / check | where | result |
|---|---|---|
| `tests/unit/rl/test_web_netem.py` (17): CA + leaf for arbitrary hosts and IPs (openssl verify); HTTPS via CONNECT with only our CA (http.client, urllib, requests; untrusted without it); keep-alive + HEAD in one tunnel; 404 identical bytes and headers; redirect replay; content types; 405; gzip determinism; 256 concurrent HTTPS clients; redirect rows / loops; Wikimedia normalization; recorder redirect chains + fetch_log + resume + replay; host interleaving; merge; `stage_from`; `env --compact`; **HTTPS fetch from inside the rlimit sandbox with `allow_connect_ports` while a direct connection is blocked** | workstation (Python 3.12, OpenSSL 3.6) | 17 passed |
| `tests/unit/rl/test_web_optout.py` (6): robots.txt 503 = disallow all, 404 = allow all, unreachable host = disallow; X-Robots-Tag noai / scoped to us / scoped to another bot; meta robots noindex / nofollow; TDMRep header, meta and tdmrep.json; noimageai counted; crawl_log decisions + opt-out stats; User-Agent sent; Wikipedia licence rows, backfill, merge | workstation | 6 passed |
| `tests/unit/rl/test_web_urls_wiki.py` (26): URL cleanup, policy decisions, extract end to end (jsonl.gz + text + parquet, `--fields`), coverage, HF parquet ingest, Enterprise tar.gz ingest (Parsoid strip, redirects as aliases) | workstation | 26 passed |
| `tests/unit/rl/` (whole suite, incl. the existing `test_web.py`) | workstation | all passed (4 skips are pre-existing) |
| `netem_check.py`: 4 cached HTTPS URLs (English Wikipedia text page, Simple English Parsoid page, Django docs, a raw GitHub CSV) with curl twice (same bytes), 404 twice (same bytes), 2 recorded redirects, curl with only our CA, curl without it refuses, requests, urllib; in the sandbox (rlimit, Landlock 6, seccomp): proxied curl 200, proxied urllib, direct curl fails (no DNS), `1.1.1.1:443` and other local ports `EACCES`, UDP blocked, proxy port reachable | **MN5 alogin2, inside the training image**, snapshot `netem`, store `netem_test` staged to `/tmp` | **all 22 checks pass** |
| load test | workstation, MN5 alogin2 | §6 |

Commands:

```
~/.miniconda3/envs/oellm/bin/python -m pytest tests/unit/rl/test_web.py tests/unit/rl/test_web_netem.py tests/unit/rl/test_web_urls_wiki.py --no-cov -q
python -m oellm_autoexp.rl.web.urls extract --out seeds/seeds.jsonl <inputs...>
python -m oellm_autoexp.rl.web.recorder --store web.sqlite --seeds seeds/seeds.jsonl --workers 32
python -m oellm_autoexp.rl.web.wiki hf --store web.sqlite <parquet files or URLs>
python -m oellm_autoexp.rl.web.wiki enterprise --store web.sqlite --workers 24 <tar.gz file or URL>
python -m oellm_autoexp.rl.web.service merge --store web.sqlite part1.sqlite part2.sqlite
python -m oellm_autoexp.rl.web.netem init-ca --dir netem_ca
python -m oellm_autoexp.rl.web.service finalize --store web.sqlite
scripts/posttrain/rl/web/stage_to_mn5.sh <store_dir> <name>
bash scripts/posttrain/rl/web/stage_and_serve.sh <gpfs_store_dir>          # on the node, in the image
python scripts/posttrain/rl/web/netem_check.py --proxy http://127.0.0.1:8765 --ca-dir /tmp/oellm_rl_web/netem_ca --url ... --sandbox rlimit
python scripts/posttrain/rl/web/load_test.py --pages 10000 --concurrency 200 --requests 4000
```
