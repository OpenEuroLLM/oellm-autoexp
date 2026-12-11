"""Shared data for the tool-environment tests: a tiny synthetic wiki and scripted policies that
solve (or deliberately fail) tasks of the three generated environments through the tools."""

import json
import re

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


def tc(name, **args):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


THINK = "<think>\nscripted\n</think>\n\n"


def _role(m):
    return m["role"] if isinstance(m, dict) else m.role


def _content(m):
    return m["content"] if isinstance(m, dict) else m.content


def last_tool_output(conv):
    for m in reversed(conv):
        if _role(m) in ("tool", "user") and "<tool_response>" in _content(m):
            inner = re.findall(r"<tool_response>\n(.*?)\n</tool_response>", _content(m), re.S)
            return inner[-1] if inner else ""
    return ""


class EnvPolicy:
    """Solves a task of any of the three environments with real tool calls; ``fail=True``
    plays the same tool calls but answers wrong / skips the fix."""

    def __init__(self, tasks, fail=False):
        self.by_prompt = {t["prompt"]: t for t in tasks}
        self.fail = fail
        self.seen_outputs = []

    def task_of(self, conv):
        user = next(_content(m) for m in conv if _role(m) == "user")
        return self.by_prompt[user]

    def __call__(self, conv, turn):
        task = self.task_of(conv)
        if turn:
            self.seen_outputs.append(last_tool_output(conv))
        if "evidence" in task:
            return THINK + self.web(task, turn)
        if "question_spec" in task:
            return THINK + self.data(task, conv, turn)
        return THINK + self.bugfix(task, turn)

    def web(self, task, turn):
        ev = task["evidence"]
        if turn == 0:
            return tc("web_search", query=ev[0]["title"])
        if turn <= len(ev):
            return tc("web_fetch", url=ev[turn - 1]["url"])
        if self.fail:
            return "<answer>Atlantis</answer>"
        v = task["verifier"]
        return f"<answer>{v['answers'][0] if 'answers' in v else v['value']}</answer>"

    def data(self, task, conv, turn):
        from oellm_autoexp.rl.envs import data_analysis

        if turn == 0:
            return tc("write_file", path="solve.py",
                      content=data_analysis.SOLVERS[task["family"]])
        if turn == 1:
            return tc("bash", command="python3 solve.py '" + json.dumps(task["question_spec"]) + "'")
        out = last_tool_output(conv).strip().splitlines()
        answer = out[-1].strip() if out else ""
        if self.fail:
            answer = "nothing"
        return f"The result is computed from the files.\n<answer>{answer}</answer>"

    def bugfix(self, task, turn):
        patches = [] if self.fail else task["reference_patch"]
        if turn == 0:
            return tc("bash", command="python3 run_tests.py")
        if 1 <= turn <= len(patches):
            p = patches[turn - 1]
            return tc("edit_file", path=p["file"], old_str=p["buggy"], new_str=p["fixed"])
        if turn == len(patches) + 1:
            return tc("bash", command="python3 run_tests.py")
        return "Fixed the bug." if patches else "I could not find the bug."
