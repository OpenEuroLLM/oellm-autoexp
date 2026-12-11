"""Shared data for the tool-environment tests: a tiny synthetic wiki and scripted policies that
solve (or deliberately fail) tasks of the three generated environments through the tools."""

from oellm_autoexp.rl.envs.smoke import EnvPolicy, last_tool_output, tc  # noqa: F401

WIKI = {
    "Moonlight Harbor (movie)": "Moonlight Harbor is a 1987 drama film directed by Ilse Varga. "
                                "It is about a fisherman.",
    "Moonlight Harbor (song)": "Moonlight Harbor is a 2003 song by the band Grey Tide.",
    "Ilse Varga": "Ilse Varga (born 3 May 1941) is a film director. She was born in Kremsdorf. "
                  "She made eleven films.",
    "Kremsdorf": "Kremsdorf is a town in Lower Brenna, Veldoria. About 5,000 people live there.",
    "Lower Brenna": "Lower Brenna is a state in Veldoria. Its largest town is Kremsdorf.",
    "Veldoria": "Veldoria is a country in Europe. Its capital is Astel. It has many lakes.",
    "Astel": "Astel is the capital city of Veldoria. It is on a river.",
    "The Glass Orchard": "The Glass Orchard is a 1999 novel by Petra Lind. It won a prize.",
    "Petra Lind": "Petra Lind (born 12 June 1960) is a writer. She was born in Kremsdorf and "
                  "studied in Astel.",
    "Grey Tide": "Grey Tide is a rock band from Kremsdorf. They formed in 1995.",
    "Mercury": "Mercury may mean:\n Mercury (planet)\n Mercury (element)",
}


def wiki_url(title):
    return "https://simple.wikipedia.org/wiki/" + title.replace(" ", "_")


def wiki_pages():
    return [(t, wiki_url(t), text) for t, text in WIKI.items()]


def make_store(path):
    from oellm_autoexp.rl.web.store import Page, PageStore

    store = PageStore(path)
    for title, url, text in wiki_pages():
        store.put(Page(url=url, title=title, text=text))
    store.close()
    return path


