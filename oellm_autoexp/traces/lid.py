"""Language identification for the translation check.

fastText ``lid.176`` when the ``fasttext`` module (or ``fasttext_predict``) and a model file
(``$OELLM_LID_MODEL``, e.g. lid.176.ftz, 0.9 MB) are present; otherwise a stop-word heuristic
over the EU languages: per language the share of tokens that are frequent function words,
plus script checks (Greek, Cyrillic for bg). The heuristic is good enough to catch "the
translator answered in English / in the wrong language" on paragraph-length text, which is
what the check is for; it is not a general LID.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

STOPWORDS = {
    "en": "the and of to in is that it for on with as are this be was by not or at from have an but which you",
    "de": "der die und das ist nicht zu den von mit sich des auf für im dem ein eine als auch es an werden aus er hat dass sie",
    "fr": "le la les de des et est un une du en que qui dans pour pas sur au par plus ne il ce avec sont se cette",
    "es": "el la de que y en los del se las por un una para con no es al lo como más pero sus le ya o este",
    "it": "il di che e la per un in è non una sono del della le si con da al dei ma come anche più gli questo",
    "pt": "de que e o da do em um para é com não uma os no se na por mais as dos como mas ao ele das",
    "nl": "de het een van en in is dat op te zijn met voor niet aan er om ook als bij door maar dan nog wordt",
    "pl": "i w na nie się z do jest to że o jak ale po co tak za od jego przez są dla czy tylko może być",
    "cs": "a se na je že to v s z do o jak ale by pro jsou tak od který jeho podle jako až když bylo také",
    "sk": "a sa na je že to v s z do o ako ale by pre sú tak od ktorý jeho podľa aj keď bolo tiež ich",
    "sl": "in je v na se da so za z ki ne pa ali tudi bi kot iz po še to od ko pri lahko samo",
    "hr": "i je u na se da su za s koji ne a ili kao iz po od to bi što će biti ali kada samo",
    "ro": "și de în a la cu care nu este o să din pe un pentru se mai ca sunt sau dar fost acest",
    "hu": "a az és hogy nem is egy meg van de csak már el ha volt mint ki most vagy azt ez lesz",
    "fi": "ja on ei se että oli hän kun mutta myös ovat tai joka sen ole niin kuin jos ovat vain nyt",
    "et": "ja on ei et see oli ta kui aga ka nad või mis seda olema nii kes nagu siis ning veel",
    "lv": "un ir ka uz ar no par kas tas bet to vai arī jā ne tā lai bija kā tikai pēc",
    "lt": "ir yra kad su į iš ne kaip tai bet ar jo už per buvo jis taip tik dar o",
    "sv": "och i att det som en på är av för med till den har de inte om ett men var jag så",
    "da": "og i at det som en på er af for med til den har de ikke om et men var jeg så",
    "no": "og i at det som en på er av for med til den har de ikke om et men var jeg så",
    "ga": "agus an na ar is a le i go ag do sé bhí sí ach níl ní mar seo",
    "mt": "u il ta li fil ma huwa hija għal minn biex dan din kien jew aktar",
    "el": "και το η να του της την σε τα με που για δεν είναι από στο ένα οι τον στην",
    "bg": "и на да в е се за от не с че по са като той това но или ще към",
}
_SETS = {k: set(v.split()) for k, v in STOPWORDS.items()}
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_GREEK = re.compile(r"[Ͱ-Ͽ]")
_CYR = re.compile(r"[Ѐ-ӿ]")


def heuristic_lid(text: str) -> tuple[str, float]:
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return "und", 0.0
    letters = sum(len(w) for w in words)
    greek = len(_GREEK.findall(text)) / max(letters, 1)
    cyr = len(_CYR.findall(text)) / max(letters, 1)
    if greek > 0.3:
        return "el", min(1.0, greek)
    if cyr > 0.3:
        return "bg", min(1.0, cyr)
    scores = {lang: sum(w in s for w in words) / len(words) for lang, s in _SETS.items() if lang not in ("el", "bg")}
    best = max(scores, key=scores.get)
    ranked = sorted(scores.values(), reverse=True)
    margin = ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0)
    return best, round(min(1.0, ranked[0] * 2) * min(1.0, margin * 10 + 0.2), 3)


@lru_cache(maxsize=1)
def _fasttext():
    path = os.environ.get("OELLM_LID_MODEL")
    if not path or not os.path.exists(path):
        return None
    try:
        import fasttext  # type: ignore

        return fasttext.load_model(path)
    except ImportError:
        try:
            import fasttext_predict as fasttext  # type: ignore

            return fasttext.load_model(path)
        except ImportError:
            return None


def detect(text: str) -> tuple[str, float, str]:
    """(language code, confidence, backend)."""
    model = _fasttext()
    flat = " ".join(text.split())
    if model is not None and flat:
        labels, probs = model.predict(flat[:5000], k=1)
        return labels[0].replace("__label__", ""), float(probs[0]), "fasttext"
    lang, conf = heuristic_lid(flat)
    return lang, conf, "stopwords"
