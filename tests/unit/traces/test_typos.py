"""Language-aware typo noise (oellm_autoexp/traces/typos.py)."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from oellm_autoexp.traces import typos

EN = ("Hi! I'm trying to compute the median score for the Lab department in `data.csv` and I don't know how. "
      "Could you please tell me what you think? It's for a report due tomorrow, thanks.")
DE = ("Hallo, ich möchte wissen, wie ich die Daten in der Datei bereinigen kann. Können Sie mir bitte helfen? "
      "Vielleicht gibt es eine einfache Lösung. Danke für Ihre Geduld, das ist wirklich wichtig für die Besprechung.")


def test_deterministic_and_severity_ordered():
    a = typos.typo_text(EN, "en", "medium", random.Random(3))[0]
    assert a == typos.typo_text(EN, "en", "medium", random.Random(3))[0]
    # heavier = more edits on average
    n = {s: sum(sum(typos.typo_text(EN, "en", s, random.Random(i))[1]["ops"].values()) for i in range(60))
         for s in typos.SEVERITIES}
    assert n["light"] < n["medium"] < n["heavy"]


def test_protected_spans_survive():
    text = ('Please write "river balance" in `snake_case_name` at /tmp/x.py, 3.14 and <answer></answer> '
            'and keep Highlight at least 2 sections intact')
    for i in range(40):
        out, _ = typos.typo_text(text, "en", "heavy", random.Random(i), protect=["Highlight at least 2 sections"])
        for keep in ('"river balance"', "`snake_case_name`", "/tmp/x.py", "3.14", "<answer></answer>",
                     "Highlight at least 2 sections"):
            assert keep in out, (keep, out)


def test_keyboard_layouts_per_language():
    assert typos.layout_of("de") == "qwertz" and typos.layout_of("fr") == "azerty"
    assert typos.layout_of("sv") == "nordic_sv" and typos.layout_of("cs") == "qwertz_cs"
    assert typos.layout_of("xx") == "qwerty"
    # QWERTZ: z sits next to t / u; QWERTY: y does
    assert "z" in typos.KEYBOARDS["qwertz"]["t"] and "y" in typos.KEYBOARDS["qwerty"]["t"]
    # AZERTY: a is next to z, q below it
    assert set("zq") <= set(typos.KEYBOARDS["azerty"]["a"])
    # a German letter slip only produces letters of its own keyboard
    keys = set("".join(typos.LAYOUT_ROWS["qwertz"]))
    for i in range(30):
        out, info = typos.typo_text("Bereinigung", "de", "heavy", random.Random(i))
        assert set(out.lower()) <= keys | set("ae")


def test_language_habits():
    folded = typos.fold_diacritics("Grüße aus Łódź, élève, Ærø", "de")
    assert folded == "Grusse aus Lodz, eleve, Aero"
    assert typos.fold_diacritics("Grüße", "de", german_ascii=True) == "Gruesse"
    ops = Counter()
    for i in range(80):
        ops.update(typos.typo_text(DE, "de", "heavy", random.Random(i))[1]["ops"])
    assert ops["fold_diacritics"] > 0 and ops["abbrev"] > 0 and ops["all_lower"] > 0
    ops = Counter()
    for i in range(80):
        ops.update(typos.typo_text(EN, "en", "heavy", random.Random(i))[1]["ops"])
    assert ops["apostrophes"] > 0 and ops["drop_final_punct"] > 0 and ops["abbrev"] > 0


def test_light_is_mostly_letter_slips():
    ops = Counter()
    for i in range(100):
        ops.update(typos.typo_text(EN, "en", "light", random.Random(i))[1]["ops"])
    assert ops["abbrev"] == 0 and ops["autocorrect"] == 0 and ops["mixed_lang"] == 0


def test_pick_severity_mix():
    c = Counter(typos.pick_severity({"light": 0.6, "medium": 0.3, "heavy": 0.1}, random.Random(i)) for i in range(3000))
    assert 0.55 < c["light"] / 3000 < 0.65 and 0.07 < c["heavy"] / 3000 < 0.13
    assert typos.pick_severity({"heavy": 1.0}, random.Random(1)) == "heavy"
    with pytest.raises(ValueError):
        typos.pick_severity({"extreme": 1.0}, random.Random(1))


def test_empty_and_non_latin():
    assert typos.typo_text("", "en", "heavy", random.Random(1))[0] == ""
    out, info = typos.typo_text("Γεια σας, θα ήθελα να μάθω πώς μπορώ να καθαρίσω τα δεδομένα.", "el", "heavy",
                                random.Random(2))
    assert info["layout"] == "greek" and all(not ("a" <= ch.lower() <= "z") for ch in out)


def test_codes_and_acronyms_protected():
    # the 12-19 probe's one misread: a slip inside a reference code (TP-90112 -> RP-90112)
    text = "Please quote the fine reference TP-90112 for my A4 sheet; the EU rule and COVID-19 rules apply here."
    for i in range(40):
        out, _ = typos.typo_text(text, "en", "heavy", random.Random(i))
        for keep in ("TP-90112", "A4", "COVID-19"):
            assert keep in out, (keep, out)
