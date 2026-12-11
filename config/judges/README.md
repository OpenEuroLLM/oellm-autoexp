# Judge prompt templates (docs/nucleus_hybrid_posttraining/judge_harness.md)

One YAML per template: `name`, `version` (bump on ANY change of the prompt text or sampling; the version is part of
the judge cache key and of every result row), `kind` (pairwise | pointwise | rubric_generate | rubric_item |
rubric_batch), `system`, `user` (str.format fields), `sampling` (deterministic: temperature 0, seed), `labels`
(pairwise: verdict label -> score for answer A). Loaded by `oellm_autoexp.judges.templates.load_template(name)`.
`judges.yaml` pins the judge models per role.
