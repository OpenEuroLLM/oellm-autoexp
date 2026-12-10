"""URLs from training data -> ranked seed list for the recorder.

    python -m oellm_autoexp.rl.web.urls extract --out seeds.jsonl \\
        sft/*.jsonl.zst rl_tasks/*.jsonl pretrain_sample.parquet [--max-records 200000]

Inputs: jsonl / jsonl.gz / jsonl.zst (every string value of every record is scanned, or only
``--fields``), parquet (string columns), or plain text. URLs are found with a regex
(``http(s)://`` and bare ``www.`` forms), then cleaned: trailing punctuation, unbalanced
closing brackets (markdown ``[x](url)``, prose ``(see url)``), HTML entities of ``href``
values, escaped quotes. They are counted per normalized cache key (``store.normalize_url``).

A domain policy decides what gets prefetched. The default is an allowlist of static
reference sites (Wikipedia & sister projects, language/library docs, MDN, cppreference, arXiv
abstracts, GitHub repo pages + raw files, Stack Exchange questions, PyPI project pages, RFCs,
...) and a denylist (social, login / account / cart paths, trackers, ads, URL shorteners,
search pages, placeholder / private hosts, binary downloads by extension). Override with
``--policy policy.json``::

    {"mode": "allowlist" | "denylist",          # denylist: everything not denied is allowed
     "allow": [{"host": "*.example.org", "path": "^/docs/", "name": "example-docs"}],
     "deny":  [{"host": "*.tracker.com"}, {"path": "/login"}],
     "extend_defaults": true}                    # add to the built-in lists (default true)

Outputs (``--out seeds.jsonl``), ranked by count:
  seeds.jsonl            {"url", "key", "count", "host", "rule"} -- allowed, to crawl
  seeds.wikipedia.jsonl  Wikimedia URLs (served from the dump ingest, not crawled; use it to
                         check the dump's coverage: ``urls coverage``)
  seeds.stats.json       counts per input, per rule, per deny reason, top hosts
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import fnmatch
import gzip
import html
import io
import json
import logging
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterator, Mapping, Sequence
from urllib.parse import unquote, urlsplit

from .store import WIKI_PROJECTS, normalize_url

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- extraction

_URL_RE = re.compile(
    r"""(?:(?<![\w@/.-])(?:https?://|www\.))"""  # scheme or bare www., not inside a word/path
    r"""[^\s<>"'`\\{}|^\u00a0\u2000-\u206f\u3000-\u303f\uff08\uff09\uff0c\uff1a]+""",
    re.IGNORECASE,
)
_TRAILING = ".,;:!?*_~'\"»”’…"
_PAIRS = {")": "(", "]": "[", "}": "{", ">": "<"}
_HOST_OK = re.compile(r"^(?=.{1,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62}$")


def clean_url(raw: str) -> str | None:
    """Trim a regex match to the URL it most likely denotes; None if it is not a URL."""
    url = html.unescape(raw) if "&" in raw else raw
    url = url.replace("\\/", "/")
    # markdown / prose: drop trailing punctuation and unbalanced closing brackets
    while url:
        last = url[-1]
        if last in _TRAILING:
            url = url[:-1]
        elif last in _PAIRS and url.count(last) > url.count(_PAIRS[last]):
            url = url[:-1]
        else:
            break
    # a markdown link whose text is the url itself: "url](url)" -> first url
    url = re.split(r"\]\(|\)\[|\]\[", url, maxsplit=1)[0]
    url = url.rstrip(_TRAILING)
    if url.lower().startswith("www."):
        url = "https://" + url
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        _ = parts.port  # raises on garbage ports
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not _HOST_OK.match(host):
        return None
    return url


def find_urls(text: str) -> Iterator[str]:
    if "http" not in text and "www." not in text and "HTTP" not in text and "WWW." not in text:
        return
    if "\\/" in text:  # json-escaped slashes in raw text
        text = text.replace("\\/", "/")
    for m in _URL_RE.finditer(text):
        url = clean_url(m.group(0))
        if url:
            yield url


def _strings(obj, fields: set[str] | None, inside: bool = False) -> Iterator[str]:
    """Every string in a json value; with ``fields`` only those below one of these keys."""
    if isinstance(obj, str):
        if fields is None or inside:
            yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield from _strings(v, fields, inside or (fields is not None and k in fields))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v, fields, inside)


def _open_text(path: str) -> io.TextIOBase:
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    if path.endswith(".zst"):
        try:
            import zstandard

            return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, "rb")),
                                    "utf-8", errors="replace")
        except ImportError:
            if not shutil.which("zstd"):
                raise RuntimeError(f"{path}: needs the zstandard package or the zstd CLI")
            proc = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE)
            return io.TextIOWrapper(proc.stdout, "utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def iter_texts(path: str, fields: Sequence[str] | None = None,
               max_records: int = 0) -> Iterator[str]:
    """Strings of one input file (records: jsonl lines, parquet rows, text lines)."""
    fields_set = set(fields) if fields else None
    n = 0
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                yield from _strings(row, fields_set)
                n += 1
                if max_records and n >= max_records:
                    return
        return
    is_json = any(path.endswith(s) for s in (".jsonl", ".jsonl.gz", ".jsonl.zst", ".json.gz",
                                             ".ndjson", ".jsonl.zstd"))
    with _open_text(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            if is_json:
                try:
                    yield from _strings(json.loads(line), fields_set)
                except json.JSONDecodeError:
                    yield line
            else:
                yield line
            n += 1
            if max_records and n >= max_records:
                return


def _scan_file(args) -> tuple[str, dict, dict, int]:
    path, fields, max_records = args
    keys: collections.Counter = collections.Counter()
    forms: dict[str, collections.Counter] = {}
    records = 0
    for text in iter_texts(path, fields, max_records):
        records += 1
        for url in find_urls(text):
            try:
                key = normalize_url(url)
            except ValueError:
                continue
            keys[key] += 1
            forms.setdefault(key, collections.Counter())[url] += 1
    best = {k: _representative(c) for k, c in forms.items()}
    return path, dict(keys), best, records


def _representative(forms: collections.Counter) -> str:
    """Most frequent original form; https and the shorter form win ties."""
    return sorted(forms.items(), key=lambda kv: (-kv[1], not kv[0].startswith("https://"),
                                                 len(kv[0]), kv[0]))[0][0]


# --------------------------------------------------------------------------- policy


@dataclasses.dataclass(frozen=True)
class Rule:
    host: str = "*"  # fnmatch on the host without "www."; "*.x.org" also matches "x.org"
    path: str | None = None  # regex searched in path(+?query)
    name: str = ""

    def matches(self, host: str, path_query: str) -> bool:
        if not (fnmatch.fnmatchcase(host, self.host) or (
                self.host.startswith("*.") and host == self.host[2:])):
            return False
        return self.path is None or re.search(self.path, path_query) is not None


def _r(host, path=None, name=None):
    return Rule(host, path, name or host.lstrip("*."))


DEFAULT_ALLOW: tuple[Rule, ...] = (
    _r("*.wikipedia.org", r"^/wiki/(?!(Special|Talk|User|User_talk|File|Wikipedia_talk):)",
       "wikipedia"),
    _r("*.wiktionary.org", r"^/wiki/(?!(Special|Talk|User):)", "wiktionary"),
    _r("*.wikibooks.org", r"^/wiki/(?!(Special|Talk|User):)"),
    _r("*.wikivoyage.org", r"^/wiki/(?!(Special|Talk|User):)"),
    _r("*.wikisource.org", r"^/wiki/(?!(Special|Talk|User):)"),
    _r("*.wikiquote.org", r"^/wiki/(?!(Special|Talk|User):)"),
    _r("wikidata.org", r"^/wiki/[QP]\d+$"),
    # programming references
    _r("docs.python.org"), _r("peps.python.org"), _r("*.readthedocs.io"),
    _r("readthedocs.org", r"^/projects/"), _r("developer.mozilla.org"),
    _r("en.cppreference.com"), _r("cppreference.com"), _r("cplusplus.com", r"^/reference/"),
    _r("docs.rs"), _r("doc.rust-lang.org"), _r("pkg.go.dev"), _r("go.dev", r"^/(doc|ref)/"),
    _r("docs.oracle.com", r"^/(javase|en/java)/"), _r("learn.microsoft.com", r"/(dotnet|cpp|"
                                                                           r"windows|sql)/"),
    _r("nodejs.org", r"^/(api|docs)/"), _r("typescriptlang.org", r"^/docs/"),
    _r("kotlinlang.org", r"^/docs/"), _r("docs.julialang.org"), _r("ruby-doc.org"),
    _r("php.net", r"^/manual/"), _r("perldoc.perl.org"), _r("docs.djangoproject.com"),
    _r("flask.palletsprojects.com"), _r("*.palletsprojects.com"), _r("fastapi.tiangolo.com"),
    _r("numpy.org", r"^/doc/"), _r("pandas.pydata.org", r"^/(docs|pandas-docs)/"),
    _r("docs.scipy.org"), _r("scikit-learn.org", r"^/(stable|dev)/"),
    _r("matplotlib.org", r"^/(stable|devdocs)/"), _r("pytorch.org", r"^/docs/"),
    _r("docs.pytorch.org"), _r("huggingface.co", r"^/docs/"), _r("tensorflow.org", r"^/api_docs/"),
    _r("sqlite.org"), _r("postgresql.org", r"^/docs/"), _r("dev.mysql.com", r"^/doc/"),
    _r("git-scm.com", r"^/(docs|book)/"), _r("docs.github.com"), _r("docs.docker.com"),
    _r("kubernetes.io", r"^/docs/"), _r("cmake.org", r"^/cmake/help/"),
    _r("gcc.gnu.org", r"^/onlinedocs/"), _r("gnu.org", r"^/software/"), _r("llvm.org", r"^/docs/"),
    _r("clang.llvm.org", r"^/docs/"), _r("man7.org", r"^/linux/man-pages/"),
    _r("manpages.debian.org"), _r("manpages.ubuntu.com"), _r("tldp.org"),
    _r("wiki.archlinux.org", r"^/title/"), _r("docs.kernel.org"), _r("kernel.org", r"^/doc/"),
    _r("tc39.es", r"^/ecma262"), _r("html.spec.whatwg.org"), _r("w3.org", r"^/TR/"),
    _r("json-schema.org"), _r("yaml.org", r"^/spec/"), _r("regular-expressions.info"),
    _r("datatracker.ietf.org", r"^/doc/"), _r("rfc-editor.org", r"^/rfc/"),
    _r("tools.ietf.org", r"^/html/"), _r("unicode.org", r"^/(reports|charts)/"),
    # code hosting: repository front pages + small text files
    _r("github.com", r"^/[^/]+/[^/]+/?$", "github-repo"),
    _r("github.com", r"^/[^/]+/[^/]+/(blob|tree)/", "github-file"),
    _r("raw.githubusercontent.com", None, "github-raw"), _r("gist.github.com"),
    _r("gitlab.com", r"^/[^/]+/[^/]+/?$", "gitlab-repo"),
    # Q&A, packages
    _r("stackoverflow.com", r"^/(questions|q|a)/\d+", "stackoverflow"),
    _r("*.stackexchange.com", r"^/(questions|q|a)/\d+", "stackexchange"),
    _r("superuser.com", r"^/(questions|q|a)/\d+"), _r("serverfault.com", r"^/(questions|q|a)/\d+"),
    _r("askubuntu.com", r"^/(questions|q|a)/\d+"), _r("mathoverflow.net", r"^/(questions|q|a)/\d+"),
    _r("pypi.org", r"^/project/[^/]+"), _r("npmjs.com", r"^/package/"), _r("crates.io",
                                                                          r"^/crates/"),
    # science / reference
    _r("arxiv.org", r"^/abs/", "arxiv-abs"), _r("oeis.org", r"^/A\d+"),
    _r("mathworld.wolfram.com"), _r("plato.stanford.edu", r"^/entries/"),
    _r("iep.utm.edu"), _r("ncbi.nlm.nih.gov", r"^/(pmc/articles|books)/"),
    _r("pubmed.ncbi.nlm.nih.gov", r"^/\d+"), _r("britannica.com"), _r("gutenberg.org",
                                                                     r"^/ebooks/\d+$"),
    _r("encyclopediaofmath.org"), _r("proofwiki.org"), _r("nist.gov", r"^/pml/"),
    _r("physics.nist.gov"), _r("ourworldindata.org"), _r("data.worldbank.org"),
    _r("cia.gov", r"^/the-world-factbook/"), _r("who.int", r"^/news-room/fact-sheets/"),
)

_DOWNLOAD_EXT = (
    r"\.(zip|tar|gz|tgz|bz2|xz|zst|7z|rar|exe|msi|dmg|iso|img|pkg|deb|rpm|whl|egg|jar|war|apk|"
    r"bin|so|dll|pt|pth|ckpt|safetensors|h5|hdf5|onnx|gguf|npy|npz|pkl|parquet|arrow|mp4|mkv|"
    r"avi|mov|webm|mp3|wav|flac|ogg|m4a|pdf|docx?|xlsx?|pptx?|odt|png|jpe?g|gif|bmp|tiff?|webp|"
    r"ico|svg|woff2?|ttf|otf|eot)$"
)
DEFAULT_DENY: tuple[Rule, ...] = (
    Rule("*", _DOWNLOAD_EXT, "download"),
    Rule("*", r"(^|/)(login|log-in|signin|sign-in|signup|sign-up|register|logout|auth|oauth2?|"
              r"sso|account|accounts|my-account|cart|checkout|basket|subscribe|unsubscribe|"
              r"password|session|wp-admin|wp-login\.php)(/|$|\?|\.)", "auth"),
    Rule("*", r"[?&](token|session|sid|auth|apikey|api_key|access_token|password)=", "auth"),
    *(Rule(h, None, "social") for h in (
        "facebook.com", "*.facebook.com", "fb.com", "twitter.com", "*.twitter.com", "x.com",
        "instagram.com", "*.instagram.com", "tiktok.com", "*.tiktok.com", "linkedin.com",
        "*.linkedin.com", "pinterest.*", "*.pinterest.com", "snapchat.com", "reddit.com",
        "*.reddit.com", "redd.it", "discord.com", "discord.gg", "t.me", "telegram.org",
        "whatsapp.com", "*.whatsapp.com", "youtube.com", "*.youtube.com", "youtu.be",
        "vimeo.com", "twitch.tv", "*.twitch.tv", "threads.net", "mastodon.social", "bsky.app",
        "quora.com", "*.quora.com", "medium.com", "*.medium.com", "weibo.com", "vk.com")),
    *(Rule(h, None, "tracking-ads") for h in (
        "*doubleclick.net", "*googlesyndication.com", "*googleadservices.com",
        "*google-analytics.com", "*googletagmanager.com", "*adservice.google.*", "*.adnxs.com",
        "*.criteo.com", "*.taboola.com", "*.outbrain.com", "*.scorecardresearch.com",
        "*.hotjar.com", "*.segment.io", "*.mixpanel.com", "ads.*", "ad.*", "track.*",
        "tracking.*", "pixel.*", "click.*", "*.list-manage.com", "*.mailchimp.com")),
    *(Rule(h, None, "shortener") for h in (
        "bit.ly", "t.co", "goo.gl", "tinyurl.com", "ow.ly", "is.gd", "buff.ly", "lnkd.in",
        "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy")),
    Rule("google.*", r"^/(search|url|imgres|maps)", "search"),
    Rule("*.google.*", r"^/(search|url|imgres|maps)", "search"),
    Rule("bing.com", r"^/search", "search"), Rule("duckduckgo.com", None, "search"),
    Rule("search.yahoo.com", None, "search"), Rule("yandex.*", r"^/search", "search"),
    Rule("amazon.*", None, "shop"), Rule("*.amazon.*", None, "shop"), Rule("ebay.*", None, "shop"),
    Rule("aliexpress.*", None, "shop"), Rule("paypal.com", None, "payment"),
    Rule("*.paypal.com", None, "payment"), Rule("mail.google.com", None, "mail"),
    Rule("outlook.*", None, "mail"), Rule("drive.google.com", None, "private-docs"),
    Rule("docs.google.com", None, "private-docs"), Rule("dropbox.com", None, "private-docs"),
    Rule("*.dropbox.com", None, "private-docs"), Rule("*.sharepoint.com", None, "private-docs"),
    *(Rule(h, None, "placeholder") for h in (
        "example.com", "*.example.com", "example.org", "*.example.org", "example.net",
        "*.example.net", "*.example", "*.test", "*.invalid", "*.localhost", "*.local",
        "*.internal", "your-domain.com", "yourdomain.com", "domain.com", "mydomain.com",
        "yoursite.com", "website.com", "foo.com", "bar.com", "foo.bar", "test.com")),
    Rule("api.*", None, "api"), Rule("*", r"^/api/", "api"),
    Rule("github.com", r"/(releases/download|archive)/", "download"),
)


def _host_path(url: str) -> tuple[str, str]:
    parts = urlsplit(url if "://" in url else "http://" + url)
    host = (parts.hostname or "").lower().removeprefix("www.")
    path = unquote(parts.path or "/")
    return host, path + ("?" + parts.query if parts.query else "")


def is_wikimedia(url: str) -> bool:
    labels = _host_path(url)[0].split(".")
    return len(labels) >= 2 and labels[-1] == "org" and labels[-2] in WIKI_PROJECTS


class UrlPolicy:
    def __init__(self, allow: Sequence[Rule] = DEFAULT_ALLOW, deny: Sequence[Rule] = DEFAULT_DENY,
                 mode: str = "allowlist"):
        if mode not in ("allowlist", "denylist"):
            raise ValueError(f"policy mode {mode!r}")
        self.allow, self.deny, self.mode = tuple(allow), tuple(deny), mode

    @classmethod
    def load(cls, path: str | None) -> "UrlPolicy":
        if not path:
            return cls()
        data = json.loads(Path(path).read_text())
        ext = data.get("extend_defaults", True)
        mk = lambda rules: tuple(Rule(r.get("host", "*"), r.get("path"), r.get("name", ""))  # noqa: E731
                                 for r in rules)
        allow = (DEFAULT_ALLOW if ext else ()) + mk(data.get("allow", []))
        deny = (DEFAULT_DENY if ext else ()) + mk(data.get("deny", []))
        return cls(allow, deny, data.get("mode", "allowlist"))

    def decide(self, url: str) -> tuple[bool, str]:
        """(allowed, rule name or deny reason)."""
        host, pq = _host_path(url)
        if not host or re.fullmatch(r"[\d.]+|\[?[0-9a-f:]+\]?", host) or host == "localhost":
            return False, "ip-or-local"
        for rule in self.deny:
            if rule.matches(host, pq):
                return False, rule.name or "deny"
        for rule in self.allow:
            if rule.matches(host, pq):
                return True, rule.name or host
        return (True, "denylist-mode") if self.mode == "denylist" else (False, "not-allowlisted")


# --------------------------------------------------------------------------- CLI


def extract(paths: Sequence[str], out: str, policy: UrlPolicy, fields: Sequence[str] | None = None,
            max_records: int = 0, workers: int = 1, min_count: int = 1, store: str | None = None,
            top_hosts: int = 50) -> dict:
    keys: collections.Counter = collections.Counter()
    rep_forms: dict[str, collections.Counter] = {}
    per_input = {}
    jobs = [(p, list(fields) if fields else None, max_records) for p in paths]
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 and len(jobs) > 1 \
        else None
    results = pool.imap_unordered(_scan_file, jobs) if pool else map(_scan_file, jobs)
    for path, k, best, records in results:
        keys.update(k)
        for key, url in best.items():
            rep_forms.setdefault(key, collections.Counter())[url] += k[key]
        per_input[path] = {"records": records, "urls": sum(k.values()), "unique": len(k)}
        logger.info("%s: %d records, %d urls (%d unique)", path, records, sum(k.values()), len(k))
    if pool:
        pool.close()
        pool.join()

    cached = None
    if store:
        from .store import PageStore

        cached = PageStore(store, readonly=True)
    rules: collections.Counter = collections.Counter()
    denied: collections.Counter = collections.Counter()
    hosts: collections.Counter = collections.Counter()
    out_path = Path(out)
    base = str(out_path)[:-len(".jsonl")] if str(out_path).endswith(".jsonl") else str(out_path)
    wiki_path = Path(base + ".wikipedia.jsonl")
    n_allowed = n_wiki = n_cached = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fa, open(wiki_path, "w") as fw:
        for key, count in sorted(keys.items(), key=lambda kv: (-kv[1], kv[0])):
            if count < min_count:
                continue
            url = _representative(rep_forms[key])
            ok, rule = policy.decide(url)
            if not ok:
                denied[rule] += count
                continue
            host = _host_path(url)[0]
            rec = {"url": url, "key": key, "count": count, "host": host, "rule": rule}
            if is_wikimedia(url):
                fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_wiki += 1
                continue
            if cached is not None and cached.get(url) is not None:
                n_cached += 1
                continue
            fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_allowed += 1
            rules[rule] += count
            hosts[host] += count
    stats = {"inputs": per_input, "url_occurrences": sum(keys.values()), "unique_keys": len(keys),
             "seeds": n_allowed, "wikimedia": n_wiki, "already_cached": n_cached,
             "allowed_by_rule": dict(rules.most_common()), "denied": dict(denied.most_common()),
             "top_hosts": dict(hosts.most_common(top_hosts))}
    Path(base + ".stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    return stats


def coverage(seeds: str, store: str) -> dict:
    """Fraction of seed URLs (weighted by count) that the store serves."""
    from .store import PageStore

    st = PageStore(store, readonly=True)
    n = hit = w = whit = 0
    missing = []
    with open(seeds) as fh:
        for line in fh:
            rec = json.loads(line)
            n += 1
            w += rec.get("count", 1)
            if st.get(rec["url"]) is not None:
                hit += 1
                whit += rec.get("count", 1)
            elif len(missing) < 20:
                missing.append(rec["url"])
    return {"urls": n, "cached": hit, "frac": hit / max(n, 1),
            "frac_weighted": whit / max(w, 1), "missing_examples": missing}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="URLs from training data -> recorder seed list")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("inputs", nargs="+")
    e.add_argument("--out", required=True)
    e.add_argument("--policy", default=None, help="policy json (see module doc)")
    e.add_argument("--fields", nargs="*", default=None, help="only these json keys")
    e.add_argument("--max-records", type=int, default=0, help="per input file (sampling)")
    e.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    e.add_argument("--min-count", type=int, default=1)
    e.add_argument("--store", default=None, help="skip URLs already in this store")
    c = sub.add_parser("coverage")
    c.add_argument("--seeds", required=True)
    c.add_argument("--store", required=True)
    d = sub.add_parser("decide", help="show the policy decision for URLs")
    d.add_argument("urls", nargs="+")
    d.add_argument("--policy", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.cmd == "extract":
        stats = extract(args.inputs, args.out, UrlPolicy.load(args.policy), args.fields,
                        args.max_records, args.workers, args.min_count, args.store)
        print(json.dumps({k: stats[k] for k in ("url_occurrences", "unique_keys", "seeds",
                                                 "wikimedia", "already_cached")}))
    elif args.cmd == "coverage":
        print(json.dumps(coverage(args.seeds, args.store), indent=1))
    else:
        policy = UrlPolicy.load(args.policy)
        for url in args.urls:
            print(policy.decide(url), url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
