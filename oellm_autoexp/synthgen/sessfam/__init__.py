"""Teacher-designed, verifiable tool-session families for the B5 gap of the 2T cooldown
(docs/nucleus_hybrid_posttraining/session_families.md).

Each family = an item source of facet combinations (:mod:`.facets`, ``FacetSource``), a DESIGN stage (the teacher
writes an executable task: data generator + reference solution, a small repository + tests, a web research question
with evidence quotes, a mock API as code), a VALIDATION stage (the design is executed in the sandbox; only tasks whose
reference passes and whose answer is non-trivial are kept) and a SOLVE stage (the teacher, as the assistant, solves
the task with real tools over several user turns; every turn is verified programmatically).

* :mod:`.datatask`  -- executable data-analysis tasks (family 1)
* :mod:`.synthrepo` -- synthetic repositories: bug fix + feature request with hidden tests (family 2)
* :mod:`.webtask`   -- research tasks over the offline web store (+ an MCP report variant) (family 3)
* :mod:`.apidomain` -- teacher-designed stateful mock API domains, multi-turn with a user simulator (family 4)
* :mod:`.recovery`  -- injected tool faults and plan-then-execute variants (family 5)

The GeneratorInterface classes live in :mod:`oellm_autoexp.synthgen.generators.sessfam`.
"""
