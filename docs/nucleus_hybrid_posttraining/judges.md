# Judges and reward models: plan

Status: plan, 2026-12-10. **Update 2026-12-11:** the tooling of J0 (templates in `config/judges/`, meta-eval vs human labels and public benchmarks), J1 (judged `arenahard_v2` / `alpacaeval` tasks in the chat-eval suite) and J3 (rubric generation + the `rubric_judge` RL verifier) is implemented and tested with Qwen3-8B as a small judge; see `judge_harness.md`. Judge choice and human labels are still open. It extends README §6.2 (environment 6, "general chat
against a reward model or an offline LLM judge [open]") and §7.2 (judged chat evals, "[open: which]").

Constraints, decided by the user:
- **Self-hosted only.** No external APIs; judges run on MN5 / JUPITER like the teachers.
- **English first.** Other languages come from translation, so judging non-English output matters mainly for
  checking translations and for multilingual evals.

Marks: [est.] = estimate, [open] = decision needed.

## 1. Where a judge is needed, and where it is not

A judge is the weakest kind of signal we have. It is biased, it can be gamed, and it costs compute. **Use a
program-based check whenever one exists**: math answers, unit tests, IFEval constraints, final states of tool
tasks, span F1. Judges are only for what those checks cannot score.

| Use | What is judged | When | Risk if the judge is wrong |
|---|---|---|---|
| J-eval | chat quality (Arena-Hard-v2-style, AlpacaEval-LC-style, m-ArenaHard) | gates SFT → RL → release (§7.3) | wrong ship / stop decisions |
| J-data | SFT data without a program check (open questions, writing, advice, multi-turn chat); picking the best teacher trace | trace pipeline (`teacher_traces.md`) | style bias baked into SFT |
| J-trans | translation quality of post-translated traces (adequacy, fluency, protected spans) | translation stage | broken multilingual SFT data |
| J-safety | refusal vs over-refusal labels for SFT block B8 and the safety evals | data + evals | over-refusing or unsafe model |
| J-reward | RL reward for prompts without a program check | RL stage R1, after RLVR works | reward hacking, which is the main danger |

Ordered by how early each is needed: J-eval and J-data now, J-trans / J-safety with the trace pipeline,
J-reward last.

## 2. Judge candidates (all self-hosted)

1. **Generative judges from the teacher pool** (DeepSeek 4.1 Flash, GLM, Kimi K3.1 Pro, MiniMax M4; being
   downloaded; see `teacher_traces.md`). They are strong, multilingual and flexible: rubrics, pairwise
   comparison, comparison against a reference. They are expensive and share style biases with the teachers.
2. **Open discriminative reward models**, e.g. the Skywork-Reward-V2 family and other leaders of RewardBench 2;
   to be checked when chosen [open]. One forward pass per sample, so cheap enough for RL scale. They are
   English-centric and easier to game.
3. **Our own small judge, distilled later**: a ≤8B generative reward model, or a reward head on a small model,
   trained on labels from (1). Only if J-reward judge compute becomes the bottleneck.

**Rule: different judges for evaluation and for optimization.** The model must never be trained against the
judge that evaluates it. Otherwise the eval measures how well we exploited that judge (Goodhart). Proposal:
- J-eval uses a pair of judges from different model families, averaged;
- J-reward and J-data use a third judge;
- **a judge family is never used to judge traces produced by the same family** (self-preference bias), so the
  J-data judge rotates.

### 2.1 Cross-family judge entries (2026-12-18)

DeepSeek V4.1 Flash writes most of the synthetic data, so its judge is **Inkling 2 Small** (Thinking Machines, Apache-2.0;
another family, 17B active, 2 MN5 nodes; [`teacher_inkling2small.md`](teacher_inkling2small.md) §7), and Inkling-written
data is judged by DeepSeek. Inkling is also the second family of ReviseStep / PairExportStep (`revise_critique`,
`revise_check`, `pairwise_second`). It replaced Mistral 5 Flash Preview the same day (licence; its entries stay
loadable, NOT USED). GLM-5.3 would need 4 MN5 nodes. Typed
endpoints and per-use entries: `config/judges/endpoints/registry.yaml` (`oellm_autoexp/judges/endpoints.py`,
deterministic sampling, `check_cross_family`). Wired into `SafetyJudgeStep`, the premise generator, the tool goal
judge, rubric rewards and the new `CrossJudgeStep` (answer cross-check, template `answer_crosscheck_v1`). Details
and the judge-agreement probe: [`teacher_inkling2small.md`](teacher_inkling2small.md) §7-8 (the plumbing:
[`teacher_mistral5flash.md`](teacher_mistral5flash.md) §7).

## 3. Known biases and the countermeasure for each

| Bias | Countermeasure |
|---|---|
| length / verbosity | length-controlled scores (AlpacaEval-LC-style regression on the length difference); rubric items scored independently of length; length drift monitor in RL |
| position (pairwise) | score both orders, keep only consistent verdicts or average them |
| self-preference / family style | cross-family judges (rule above); strip teacher markers before judging |
| format (markdown, lists, emojis) | rubric instructions that ignore formatting; a format-normalized copy for judging |
| sycophancy / confident tone | reference-guided judging on prompts that have a reference; penalize unsupported claims |
| weak judging in low-resource languages | judge in English where possible (back-translation for J-trans); measure per-language agreement |

## 4. Validating the judges before use (J0, the first concrete step)

1. **Calibration set**, built by the team: about 300-500 prompts with two responses each, labelled by people.
   - mostly English, plus about 100 multilingual items for the main EU languages;
   - covers chat, writing, advice, safety and over-refusal cases;
   - responses come from our models and reference models.

   This is the one thing that needs human time, about 2-3 person-days [est.] [open: who].
2. **Offline meta-evaluation** of each candidate judge on that set and on public judge benchmarks (RewardBench
   2, JudgeBench, the m-ArenaHard subsets). Measures:
   - agreement with the human labels;
   - consistency when the order is swapped;
   - correlation with response length;
   - throughput (tokens/s per node).
   **Labelling page (built 2026-12-11):** [Judge Calibration Bench](https://claude.ai/artifact/M7Yo3Lpfau6HcYoZBxFdBg), private
   until it is shared from its Share menu; labellers need Contributor access.
   - **Blind display:** responses are shown blind and their left/right order is randomized per labeller.
   - **What a label holds:** verdict (1 / 2 / equal / both bad), confidence, deciding factors and a note.
   - **Storage:** labels live in the artifact database under `labels/<labeller>/items/<pair id>`, with the
     verdict mapped back to canonical a/b. Only the labeller and editors can read them.
   - **Loading pairs:** editors paste JSONL pairs `{id, prompt, a, b, lang, category}`, or Claude writes them
     to the `items` collection.
   - **Reading results:** Claude reads the results back with the artifact-data tool for the agreement
     analysis.
   - **Placeholders:** three example pairs (`example-*`) are in it; delete them before the real round.
3. **Pick per use** (§1) and record the prompt templates, versions and sampling settings in `config/judges/`
   (to be created), so evals stay reproducible.

## 5. Judge rewards in RL (J-reward), only after RLVR works

Design, in order of preference:

1. **Rubric rewards** (in the style of "Rubrics as Rewards").
   - A strong teacher writes a checklist of 5-12 items once per prompt, offline: facts that must be present,
     required parts, things that must not happen. Stored with the prompt.
   - During RL the judge checks each item (yes / no plus a weight); the reward is the weighted fraction met.
   - Harder to game than a single 1-10 score, cheap to judge (short outputs), and the checklists can be
     audited.
2. **Pairwise comparison against a reference**: the judge compares the rollout with a fixed reference answer
   (the best teacher trace) and the reward is win / tie / loss. GRPO's normalization within a group makes this
   work.
3. **Discriminative RM score** (option 2 in §2) as a cheap alternative or tie-breaker.

Guards:
- **Mix.** Judge-rewarded prompts are a minority of each batch, about 10-20 % [est.]. The rest are
  program-checked, which anchors the policy.
- **No thinking in the judge reward.** Only the final answer after `</think>` is judged, so the model gains
  nothing by addressing the judge inside its reasoning.
- **Gaming monitors** on every step, compared against a held-out judge:
  - response length;
  - the share of a few formatting patterns;
  - reward from the reward judge vs a held-out judge on a fixed probe set; diverging curves = gaming;
  - refusal rate.
  
  Stop or roll back when they diverge.
- **Reproducibility.** The judge's sampling is deterministic (temperature 0), and the judge version is pinned
  per run.
- **Compute** [est.]: 1024 samples per step × (about 2-3k prompt tokens + about 200 output tokens) per
  judgement ≈ 3M judge tokens per step. Mostly prefill, so 1-2 judge nodes per 32 trainer nodes for a
  Flash-class judge. That's in addition to the rollout nodes.
  - The judge runs as one more OpenAI-compatible server in the RL job, like the vLLM rollout servers.
  - The reward function calls it from the environment, the same way the sandbox service is reached.

## 6. Phases

| Phase | Content | Needs | When |
|---|---|---|---|
| J0 | calibration set; meta-evaluation of 2-3 candidate judges; prompt templates; `config/judges/` | teacher weights on MN5 / JUPITER; a few node-hours; human labels | now, in parallel with the trace pipeline |
| J1 | J-eval in the chat-eval suite (`chat_evals.md`): Arena-Hard-v2 / AlpacaEval-LC-style, pairwise, length-controlled | J0 | before the first SFT gate |
| J2 | J-data / J-trans / J-safety stages in the trace pipeline | J0 | with trace generation |
| J3 | rubric generation for the RL chat prompts (offline, teacher) | J0, the prompt pool | before R1 |
| J4 | J-reward pilot: small-scale RL with 10-20 % judge-rewarded prompts, gaming monitors, held-out judge | RLVR R1 working | after the first R1 run |
| J5 | distill the reward judge into a small model if the judge is the bottleneck | J4 | only if needed |

## 7. Decisions for the user

1. **The calibration set:** who labels the ~300-500 pairs, and in which languages beyond English.
2. **Judge roles:** which teacher families judge evals vs data / rewards (proposal in §2), once J0 numbers
   exist.
3. **Judge rewards in RL at all for the first release?** Alternative: SFT with judge-filtered data plus RLVR
   only, with J-reward postponed. That is lower risk; the cost is that chat quality comes only from SFT.
4. **Preference tuning (DPO-style) on judge-ranked pairs** as a cheaper, more stable step between SFT and RL,
   instead of or before J-reward [open].
