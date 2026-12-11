Clean mini-repositories for the repository bug-fix environment (`rl/envs/repo_bugfix.py`).
Written for this project (Apache-2.0, like the repository). Each `<repo>/` holds the package
(`<repo>/<pkg>/`), `visible_tests.py` (shipped to the policy as `tests/test_<pkg>.py`) and
`hidden_tests.py` (copied in only after the episode, as the hidden suite). Every hidden test has
a docstring that describes the expected behaviour; it becomes the bug report.
Tests are pytest-compatible but need only `run_tests.py` (no pytest in the training image).
