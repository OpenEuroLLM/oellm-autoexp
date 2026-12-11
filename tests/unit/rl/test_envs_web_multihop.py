"""Multi-hop web QA generator (rl/envs/web_multihop.py) on a tiny synthetic wiki."""

import pytest

from oellm_autoexp.rl.envs import web_multihop as W
from oellm_autoexp.rl.rewards.env_answers import short_answer_reward, numeric_reward

from ._envs_fixtures import make_store, wiki_pages


@pytest.fixture(scope="module")
def graph():
    return W.build_graph(wiki_pages())


def tpl(name):
    return next(t for t in W.TEMPLATES if t[0] == name)


def test_kinds_and_edges(graph):
    k = {t: graph.pages[t].kinds for t in graph.pages}
    assert "person" in k["Ilse Varga"] and "place" in k["Kremsdorf"]
    assert "country" in k["Veldoria"] and k["Mercury"] == {"disambiguation"}
    assert "band" in k["Grey Tide"]
    e = graph.edges
    assert e[("Moonlight Harbor (movie)", "director")] == "Ilse Varga"
    assert e[("Ilse Varga", "birthplace")] == "Kremsdorf"
    assert e[("Kremsdorf", "located")] == "Lower Brenna"  # qualifier "Veldoria" is in its lead
    assert e[("Lower Brenna", "located")] == "Veldoria"
    assert e[("Veldoria", "capital")] == "Astel"
    assert e[("The Glass Orchard", "author")] == "Petra Lind"
    assert e[("Moonlight Harbor (song)", "artist")] == "Grey Tide"
    assert e[("Grey Tide", "origin")] == "Kremsdorf"
    assert graph.birth_year["Ilse Varga"] == "1941"


def test_link_rules():
    pages = {"New York": W.PageInfo("New York", "", "New York is a state in the United States.",
                                    "", 0, {"place"}),
             "New Brunswick": W.PageInfo("New Brunswick", "", "New Brunswick is a province of "
                                         "Canada.", "", 0, {"place"})}
    assert W._link("New York", pages, "place") == "New York"
    assert W._link("New York City", pages, "place") is None  # truncated name
    assert W._link("New York. She", pages, "place") == "New York"  # sentence end
    assert W._link("New Brunswick", pages, "place", ", New Jersey") is None  # other place
    assert W._link("New Brunswick", pages, "place", ", Canada") == "New Brunswick"


def test_two_hop_task(graph):
    t = W.make_task(graph, tpl("director_birthplace"), "Moonlight Harbor (movie)")
    assert t["answer"] == "Kremsdorf" and t["difficulty"]["hops"] == 2
    # the display title is ambiguous (a song shares it): the year and kind disambiguate
    assert t["prompt"].startswith("Where was the director of the 1987 film Moonlight Harbor born?")
    assert [e["title"] for e in t["evidence"]] == ["Moonlight Harbor (movie)", "Ilse Varga"]
    assert short_answer_reward("<answer>Kremsdorf, Lower Brenna</answer>", t["verifier"])[0] == 1.0
    assert short_answer_reward("<answer>Astel</answer>", t["verifier"])[0] == 0.0


def test_three_hop_country_and_age(graph):
    t = W.make_task(graph, tpl("director_birth_country"), "Moonlight Harbor (movie)")
    assert t["answer"] == "Veldoria" and t["difficulty"]["hops"] == 3
    assert [e["title"] for e in t["evidence"]][-1] == "Kremsdorf"
    a = W.make_task(graph, tpl("director_age"), "Moonlight Harbor (movie)")
    assert a["verifier"] == {"type": "numeric", "value": 46, "abs_tol": 0}
    assert numeric_reward("<answer>46</answer>", a["verifier"])[0] == 1.0


def test_answer_on_first_page_is_rejected(graph):
    # Petra Lind's own page names Astel, so "capital of her birth country" is answerable from it
    assert W.make_task(graph, tpl("person_birth_capital"), "Petra Lind") is None
    assert W.make_task(graph, tpl("author_birthplace"), "The Glass Orchard")["answer"] == "Kremsdorf"


def test_generate_and_store_check(graph, tmp_path):
    tasks = W.generate(graph, 50, seed=0, hops=(2, 3))
    assert tasks and len({t["evidence"][0]["title"] for t in tasks}) == len(tasks)
    assert all(t["difficulty"]["hops"] in (2, 3) for t in tasks)
    store = make_store(tmp_path / "web.sqlite")
    for t in tasks:
        assert W.verify_against_store(t, str(store))["ok"], t["id"]
        assert t["tools"] == ["web"] and t["verifier"]["type"] in ("short_answer", "numeric")
