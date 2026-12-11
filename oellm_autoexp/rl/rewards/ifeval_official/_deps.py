"""Lazy optional dependencies of the vendored checkers.

The official checkers import nltk / langdetect / emoji / syllapy at module level. They are imported
here on first use, so ``oellm_autoexp.rl.rewards`` imports without them and only the constraints that
need one fail (with an ImportError naming the missing package). nltk data (punkt, punkt_tab,
stopwords, averaged_perceptron_tagger_eng) is looked up in ``$OELLM_NLTK_DATA`` and ``$NLTK_DATA``;
nothing is downloaded (MN5 compute nodes have no internet). Install on MN5:
scripts/posttrain/data/install_if_deps_mn5.sh.
"""

from __future__ import annotations

import importlib
import os


class _Lazy:
    def __init__(self, name: str):
        self._name = name
        self._mod = None

    def _load(self):
        if self._mod is None:
            try:
                self._mod = importlib.import_module(self._name)
            except ImportError as exc:  # pragma: no cover - depends on the env
                raise ImportError(
                    f"the official instruction checkers need '{self._name}' "
                    "(pip install nltk langdetect emoji syllapy; on MN5 see "
                    "scripts/posttrain/data/install_if_deps_mn5.sh)") from exc
            if self._name == "nltk":
                for var in ("OELLM_NLTK_DATA", "NLTK_DATA"):
                    for p in reversed(os.environ.get(var, "").split(os.pathsep)):
                        if p and p not in self._mod.data.path:
                            self._mod.data.path.insert(0, p)
        return self._mod

    def __getattr__(self, attr):
        return getattr(self._load(), attr)


nltk = _Lazy("nltk")
langdetect = _Lazy("langdetect")
emoji = _Lazy("emoji")
syllapy = _Lazy("syllapy")
