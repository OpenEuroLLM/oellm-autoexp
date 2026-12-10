"""URL extraction from training data (+ policy) and the Wikipedia dump ingesters."""

import gzip
import io
import json
import tarfile

import pytest

from oellm_autoexp.rl.web.store import PageStore
from oellm_autoexp.rl.web.urls import UrlPolicy, clean_url, coverage, extract, find_urls
from oellm_autoexp.rl.web.wiki import ingest, iter_enterprise, iter_hf_parquet, strip_parsoid


def test_find_urls_cleanup():
    text = ('See [the docs](https://docs.python.org/3/library/ssl.html). Also '
            '(https://en.wikipedia.org/wiki/Python_(programming_language)), and www.sqlite.org/lang.html, '
            '<a href="https://stackoverflow.com/questions/123/foo?a=1&amp;b=2">x</a> '
            'https://github.com/user/repo. "https:\\/\\/arxiv.org\\/abs\\/1706.03762" '
            '[https://pypi.org/project/requests/](https://pypi.org/project/requests/) '
            'user@https://not.a.url x https://bad_host/x https://ok.org:99999/ https://x.org/a—b')
    assert list(find_urls(text)) == [
        "https://docs.python.org/3/library/ssl.html",
        "https://en.wikipedia.org/wiki/Python_(programming_language)",
        "https://www.sqlite.org/lang.html",
        "https://stackoverflow.com/questions/123/foo?a=1&b=2",
        "https://github.com/user/repo",
        "https://arxiv.org/abs/1706.03762",
        "https://pypi.org/project/requests/",
        "https://x.org/a",
    ]
    assert clean_url("https://example.org/path),") == "https://example.org/path"
    assert clean_url("https://en.wikipedia.org/wiki/C_(language)") == \
        "https://en.wikipedia.org/wiki/C_(language)"
    assert clean_url("ftp://x.org/") is None


@pytest.mark.parametrize("url,ok,rule", [
    ("https://en.wikipedia.org/wiki/Marie_Curie", True, "wikipedia"),
    ("https://en.wikipedia.org/wiki/Special:Random", False, "not-allowlisted"),
    ("https://docs.python.org/3/library/os.html", True, "docs.python.org"),
    ("https://numpy.readthedocs.io/en/latest/", True, "readthedocs.io"),
    ("https://arxiv.org/abs/1706.03762", True, "arxiv-abs"),
    ("https://arxiv.org/pdf/1706.03762.pdf", False, "download"),
    ("https://github.com/pytorch/pytorch", True, "github-repo"),
    ("https://github.com/pytorch/pytorch/issues/1", False, "not-allowlisted"),
    ("https://github.com/x/y/releases/download/v1/a.tar.gz", False, "download"),
    ("https://raw.githubusercontent.com/x/y/main/README.md", True, "github-raw"),
    ("https://stackoverflow.com/questions/231767/what-does-yield-do", True, "stackoverflow"),
    ("https://stackoverflow.com/users/login", False, "auth"),
    ("https://pypi.org/project/requests/", True, "pypi.org"),
    ("https://www.facebook.com/somepage", False, "social"),
    ("https://bit.ly/3abc", False, "shortener"),
    ("https://www.google.com/search?q=x", False, "search"),
    ("https://example.com/foo", False, "placeholder"),
    ("http://192.168.1.1/admin", False, "ip-or-local"),
    ("https://www.somerandomblog.net/post", False, "not-allowlisted"),
])
def test_default_policy(url, ok, rule):
    assert UrlPolicy().decide(url) == (ok, rule)


def test_policy_file_denylist_mode(tmp_path):
    pol = tmp_path / "p.json"
    pol.write_text(json.dumps({"mode": "denylist", "deny": [{"host": "*.blocked.org",
                                                             "name": "mine"}]}))
    p = UrlPolicy.load(str(pol))
    assert p.decide("https://www.somerandomblog.net/post") == (True, "denylist-mode")
    assert p.decide("https://a.blocked.org/x") == (False, "mine")
    assert p.decide("https://twitter.com/x")[0] is False  # defaults still apply


def test_extract_end_to_end(tmp_path):
    sft = tmp_path / "sft.jsonl.gz"
    convs = [
        {"messages": [{"role": "user", "content": "What is https://en.wikipedia.org/wiki/Marie_Curie about?"},
                      {"role": "assistant", "content": "See https://en.m.wikipedia.org/wiki/Marie%20Curie and "
                                                       "https://docs.python.org/3/library/ssl.html."}]},
        {"messages": [{"role": "user", "content": "docs: https://docs.python.org/3/library/ssl.html "
                                                  "https://twitter.com/x https://pypi.org/project/numpy"}],
         "meta": {"source_url": "https://docs.python.org/3/library/os.html"}},
    ]
    with gzip.open(sft, "wt") as fh:
        for c in convs:
            fh.write(json.dumps(c) + "\n")
    txt = tmp_path / "pretrain.txt"
    txt.write_text("blah https://docs.python.org/3/library/ssl.html blah\n")
    stats = extract([str(sft), str(txt)], str(tmp_path / "seeds.jsonl"), UrlPolicy())
    seeds = [json.loads(line) for line in open(tmp_path / "seeds.jsonl")]
    assert seeds[0] == {"url": "https://docs.python.org/3/library/ssl.html",
                        "key": "docs.python.org/3/library/ssl.html", "count": 3,
                        "host": "docs.python.org", "rule": "docs.python.org"}
    assert {s["url"] for s in seeds} == {"https://docs.python.org/3/library/ssl.html",
                                         "https://docs.python.org/3/library/os.html",
                                         "https://pypi.org/project/numpy"}
    wiki = [json.loads(line) for line in open(tmp_path / "seeds.wikipedia.jsonl")]
    assert len(wiki) == 1 and wiki[0]["count"] == 2  # mobile + %20 form normalized together
    assert stats["denied"] == {"social": 1}
    # --fields restricts to the conversation text (drops meta.source_url)
    extract([str(sft)], str(tmp_path / "s2.jsonl"), UrlPolicy(), fields=["content"])
    assert "os.html" not in (tmp_path / "s2.jsonl").read_text()
    # coverage of the wikipedia seeds against a store
    st = PageStore(tmp_path / "w.sqlite")
    from oellm_autoexp.rl.web.store import Page

    st.put(Page(url="https://en.wikipedia.org/wiki/Marie_Curie", title="MC", text="x"))
    st.close()
    cov = coverage(str(tmp_path / "seeds.wikipedia.jsonl"), str(tmp_path / "w.sqlite"))
    assert cov["frac"] == 1.0


def test_extract_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"text": ["see https://docs.python.org/3/ x", "none"],
                             "id": [1, 2]}), tmp_path / "d.parquet")
    extract([str(tmp_path / "d.parquet")], str(tmp_path / "s.jsonl"), UrlPolicy())
    assert json.loads((tmp_path / "s.jsonl").read_text().splitlines()[0])["url"] == \
        "https://docs.python.org/3/"


def test_wiki_hf_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    pq.write_table(pa.table({
        "id": ["1", "2"],
        "url": ["https://simple.wikipedia.org/wiki/April", "https://simple.wikipedia.org/wiki/Paris"],
        "title": ["April", "Paris"],
        "text": ["April is the fourth month.\n\nIt has 30 days.", "Paris is the capital of France."],
    }), tmp_path / "w.parquet")
    st = PageStore(tmp_path / "s.sqlite")
    assert ingest(st, iter_hf_parquet([str(tmp_path / "w.parquet")])) == 2
    page = st.get("https://simple.m.wikipedia.org/wiki/Paris")
    assert page.title == "Paris" and page.content_type == "text/html" and page.html is None
    assert st.search("fourth month", 1)[0].title == "April"


def _enterprise_tar(path, records):
    data = "".join(json.dumps(r) + "\n" for r in records).encode()
    with tarfile.open(path, "w:gz") as tf:
        info = tarfile.TarInfo("simplewiki_namespace_0_0.ndjson")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))


def test_wiki_enterprise(tmp_path):
    html = ('<!DOCTYPE html><html><head><base href="//simple.wikipedia.org/wiki/"/>'
            '<title>Marie Curie</title><meta property="mw:pageId" content="1"/></head>'
            '<body><section data-mw-section-id="0" id="mwAQ"><p id="mwAg" data-parsoid="{}" '
            'about="#mwt1" typeof="mw:Transclusion" data-mw="{&quot;parts&quot;:[]}">'
            'Marie Curie was a <a rel="mw:WikiLink" href="./Physicist">physicist</a>.</p>'
            '</section></body></html>')
    recs = [{"name": "Marie Curie", "url": "https://simple.wikipedia.org/wiki/Marie_Curie",
             "article_body": {"html": html, "wikitext": "x"},
             "redirects": [{"name": "Maria Sklodowska", "url":
                            "https://simple.wikipedia.org/wiki/Maria_Sklodowska"}]},
            {"name": "Empty", "url": "https://simple.wikipedia.org/wiki/Empty"},
            {"name": "Physicist", "url": "https://simple.wikipedia.org/wiki/Physicist",
             "article_body": {"html": "<html><body><p>A physicist studies physics.</p></body></html>"}}]
    _enterprise_tar(tmp_path / "e.json.tar.gz", recs)
    st = PageStore(tmp_path / "s.sqlite")
    assert ingest(st, iter_enterprise([str(tmp_path / "e.json.tar.gz")], workers=2)) == 2
    page = st.get("https://simple.wikipedia.org/wiki/Maria_Sklodowska", with_html=True)
    assert page.title == "Marie Curie" and "Marie Curie was a physicist." in page.text
    assert "data-mw" not in page.html and 'id="mwAg"' not in page.html and \
        'href="./Physicist"' in page.html and '<base href="//simple.wikipedia.org/wiki/"/>' in page.html
    assert len(list(iter_enterprise([str(tmp_path / "e.json.tar.gz")], workers=1, limit=1))) == 1


def test_strip_parsoid():
    assert strip_parsoid('<p data-parsoid="{&quot;a&quot;:1}" id="mwBw">x</p>') == "<p>x</p>"
    assert strip_parsoid('<p id="keep">x</p><meta property="mw:pageId" content="1"/>') == \
        '<p id="keep">x</p>'
