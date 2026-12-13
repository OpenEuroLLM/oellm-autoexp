"""Post-translation: span protection, mock translator, validation; language ID; synthetic IF."""

import asyncio
import re

import pytest

from oellm_autoexp.traces import lid, translate
from oellm_autoexp.traces.schema import PoolItem
from oellm_autoexp.traces.synth import augment_if, parse_proposal

SRC = ("To solve this, note that $x^2 = 4$ so $x = 2$. See https://example.org/page?a=1 and run\n\n"
       "```python\nprint(2 + 2)\n```\n\nThe area is 12.5 square meters, and `len(xs)` is 3. "
       "Final answer: \\boxed{\\frac{1}{2}}. Contact a@b.eu or open data/file.csv.")

DE = {"To": "Um", "solve": "zu lösen", "this": "dies", "note": "beachte", "that": "dass", "so": "also",
      "See": "Siehe", "and": "und", "run": "führe aus", "The": "Die", "area": "Fläche", "is": "ist",
      "square": "Quadrat", "meters": "Meter", "Final": "Endgültige", "answer": "Antwort", "Contact": "Kontakt",
      "or": "oder", "open": "öffne", "the": "die", "of": "der", "a": "ein", "what": "was", "What": "Was",
      "sum": "Summe", "Compute": "Berechne", "We": "Wir", "add": "addieren", "numbers": "Zahlen", "it": "es",
      "Answer": "Antwort", "Reason": "Begründe", "step": "Schritt", "by": "für", "put": "setze", "your": "deine",
      "final": "endgültige", "within": "innerhalb", "Please": "Bitte", "reason": "begründe"}


def fake_translate(text):
    return re.sub(r"[A-Za-z]+", lambda m: DE.get(m.group(0), m.group(0)), text) + " und die der ist nicht"


def test_protect_restore_roundtrip():
    masked, saved = translate.protect(SRC)
    for span in ["$x^2 = 4$", "https://example.org/page?a=1", "```python\nprint(2 + 2)\n```", "`len(xs)`",
                 "\\boxed{\\frac{1}{2}}", "a@b.eu", "data/file.csv", "12.5"]:
        assert span in saved, span
    assert "print" not in masked and "example.org" not in masked and "⟦P0⟧" in masked
    back, problems = translate.restore(masked, saved)
    assert back == SRC and not problems
    _, problems = translate.restore(masked.replace("⟦P1⟧", ""), saved)
    assert problems and "P1" in problems[0]
    m2, s2 = translate.protect("It costs $5 and $10 later.", protect_numbers=False)
    assert s2 == []  # currency is not math


def test_chunks_and_chrf():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 50 for i in range(10))
    cs = translate.chunks(text, max_chars=600)
    assert len(cs) > 1 and "".join(cs) == text
    assert translate.chrf("the cat sat", "the cat sat") == pytest.approx(100.0)
    assert translate.chrf("completely other", "the cat sat") < 30


def test_lid_heuristic():
    assert lid.heuristic_lid("Die Katze sitzt auf der Matte und das ist nicht schlecht.")[0] == "de"
    assert lid.heuristic_lid("Le chat est sur le tapis et il ne bouge pas.")[0] == "fr"
    assert lid.heuristic_lid("The cat is on the mat and it does not move.")[0] == "en"
    assert lid.heuristic_lid("Η γάτα κάθεται στο χαλί.")[0] == "el"


class FakeTranslator:
    def __init__(self, mode="ok"):
        self.mode = mode
        self.calls = 0

    async def chat(self, messages, n=1, sampling=None, tools=None, extra_body=None):
        from oellm_autoexp.traces.client import ChatResult, Choice

        self.calls += 1
        src = messages[-1]["content"]
        assert "⟦P" in messages[0]["content"]
        if self.mode == "drop_placeholder":
            out = re.sub(r"⟦P0⟧", "", fake_translate(src))
        elif self.mode == "english":
            out = src
        elif self.mode == "backtranslate":
            out = fake_translate(src) if "German" in messages[0]["content"] else src
        else:
            out = fake_translate(src)
        return ChatResult([Choice(out, None, [], "stop")], {}, 0.0, "fake")


def _row(domain="math", content="We add the numbers: \\boxed{4}", reasoning="2+2 is 4"):
    return {"id": "m:1|tA|0:think", "source": "traces_tA",
            "messages": [{"role": "user", "content": "What is the sum of 2 and 2? Please reason step by step."},
                         {"role": "assistant", "content": content, "reasoning_content": reasoning,
                          "tool_calls": None, "tools": None}],
            "meta": {"domain": domain, "item_id": "m:1"}}


def test_translate_row_validation():
    cfg = translate.TranslateConfig(languages=["de"])
    ver = {"type": "math", "answer": "4"}
    out = asyncio.run(translate.translate_row(_row(), "de", FakeTranslator(), cfg, ver))
    a = out["messages"][1]
    assert "\\boxed{4}" in a["content"] and "Wir" in a["content"]
    assert a["reasoning_content"] == "2+2 is 4"  # reasoning kept English by default
    assert out["meta"]["translation"]["checks"]["verifier"] is True
    assert out["meta"]["translation"]["checks"]["lid"]["lang"] == "de"
    assert out["id"].endswith(":de") and out["meta"]["language"] == "de"
    with pytest.raises(translate.TranslationError, match="placeholders"):
        asyncio.run(translate.translate_row(_row(), "de", FakeTranslator("drop_placeholder"), cfg, ver))
    with pytest.raises(translate.TranslationError, match="language id"):
        asyncio.run(translate.translate_row(_row(), "de", FakeTranslator("english"), cfg, ver))
    full = translate.TranslateConfig(languages=["de"], reasoning="translate", backtranslate=True)
    out = asyncio.run(translate.translate_row(_row(reasoning="We add it"), "de", FakeTranslator("backtranslate"), full, ver))
    assert out["messages"][1]["reasoning_content"] != "We add it"
    assert out["meta"]["translation"]["checks"]["backtranslation_chrf"] > 0


def test_translate_rows_domains_and_stats():
    cfg = translate.TranslateConfig(languages=["de", "fr"], domains=["math"])
    rows = [_row(), _row(domain="if")]
    out, st = asyncio.run(translate.translate_rows(rows, FakeTranslator(), cfg, {"m:1": {"type": "math", "answer": "4"}}))
    assert len(out) == 1 and st["skipped_domain"] == 1 and st["ok_de"] == 1 and st["failed_fr"] == 1
    assert st["reasons"]  # fr fails language id (the fake speaks German)


def test_if_augmentation_is_verifiable():
    from oellm_autoexp.rl.rewards.instruction import check_constraints

    base = [PoolItem(id=f"c:{i}", source="chat", domain="chat", prompt="Describe a sunset.") for i in range(30)]
    aug = augment_if(base, (2, 3), seed=1)
    assert len(aug) == 30 and all(it.domain == "if" and len(it.verifier["constraints"]) >= 2 for it in aug)
    for it in aug:  # every generated constraint is a known checker with valid arguments
        check_constraints("some answer text", it.verifier["constraints"])
    assert aug[0].prompt.startswith("Describe a sunset.\n\n")


def test_parse_proposal():
    assert parse_proposal('<think>hm</think>{"problem": "What is 3*3?", "answer": "9"}') == \
        {"problem": "What is 3*3?", "answer": "9"}
    assert parse_proposal("no json") is None


def test_script_whitelist():
    assert translate.script_problems("Die Katze läuft über die Straße.", "de") == []
    assert translate.script_problems("Η γάτα κάθεται στο API.", "el") == []           # Latin acronym ok
    assert "mixed scripts" in translate.script_problems("Η γάτα κάθεtαι.", "el")[0]   # mid-word slip
    assert "script CYRILLIC" in translate.script_problems("Die Katze läuft schnеll.", "de")[0] or \
        "mixed" in translate.script_problems("Die Katze läuft schnеll.", "de")[0]
    assert translate.script_problems("Der Name 東京 bleibt.", "de", source="The name 東京 stays.") == []
    assert "script CJK" in translate.script_problems("Der Name 東京 bleibt.", "de")[0]
    assert translate.script_problems("Tá an cat ar an mata.", "ga") == []
    assert "foreign letters" in translate.script_problems("Ő ő ű ű sind ungarisch.", "de")[-1]
    assert translate.script_problems("Gödel und Dvořák.", "fr", source="Gödel and Dvořák.") == []


def test_bridge_format_and_spot_check():
    ver = {"type": "math", "answer": "4"}
    cfg = translate.TranslateConfig(languages=["de"], reasoning="keep", bridge_note=True)
    out = asyncio.run(translate.translate_row(_row(), "de", FakeTranslator(), cfg, ver))
    tr = out["meta"]["translation"]
    assert tr["format"] == "bridge" and tr["reasoning_translated"] is False
    msg = out["messages"][1]
    assert msg["reasoning_content"].startswith("2+2 is 4") and msg["reasoning_content"].endswith(
        "The user wrote in German, so I will answer in German.")
    assert translate.TranslateConfig().reasoning == "fraction" and translate.TranslateConfig().reasoning_fraction <= 0.1
    rows = [_row() | {"id": f"m:{i}"} for i in range(5)]
    # the fake translator writes German: stand in "de" for a spot-check language
    cfg = translate.TranslateConfig(languages=["de"], reasoning="keep", spot_check_languages=["de"],
                                    spot_check_fraction=0.0)
    out, stats = asyncio.run(translate.translate_rows(rows, FakeTranslator(), cfg, {}))
    spots = [r for r in out if r["meta"]["translation"]["spot_check"]]
    assert len(out) == 5 and len(spots) == 1 and stats["spot_check_de"] == 1
    assert stats["format_bridge"] == len(out)
