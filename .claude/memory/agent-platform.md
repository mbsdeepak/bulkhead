---
name: agent-platform
description: "The six from-scratch repos that form an LLM-agent stack, the planned 7th self-improvement repo, and the intent to unify them under one \"AI platform\" umbrella name."
metadata: 
  node_type: memory
  type: project
  originSessionId: f4e1cea0-2477-434a-b5e1-583db14aefc6
---

Six personal repos under `~/projects` form the **six planes of an LLM-agent stack** (all ~2k readable lines, minimal deps, offline/deterministic tests, same house style):

- `loom` — context engineering (chunk/embed/retrieve/compact/budgeted assembly)
- `bulkhead` — resilient LLM gateway (retry/circuit-break/rate-limit/cache/failover/cost caps)
- `cogs` — agent runtime/harness (loop, typed tool protocol, permissions, sub-agents, record/replay)
- `ember` — inference serving (mini-vLLM, see [[ember-inference-server]])
- `sonar` — observability (spans, token/cost/latency meters, trace store, waterfalls)
- `gauntlet` — agentic tool-use eval (hermetic envs, pass@k with Wilson CIs)

`platform-demo` wires five of them (all but ember) into one narrated offline pipeline. Profile pins: cogs, gauntlet, sonar (+ athena-cost-guard, kalman-timeseries, text-diffusion).

**7th repo — self-improvement flywheel = `anvil`** (`~/projects/anvil`, BUILT 2026-08-21, local-only, no git yet). Closes the loop act→observe(sonar)→score(gauntlet)→extract-lesson→store/retrieve(loom)→re-measure. Pure orchestration on loom+gauntlet+sonar (editable deps via uv.sources); no bulkhead/cogs/ember code dep (documented as the runtime the same ReflectiveProvider slots into). L1 Reflection FULLY WIRED into the flywheel; L2 SkillLibrary + L3 PromptOptimizer built as standalone tested components (not yet wired into the main loop). **Skipped L4** (self fine-tune). VERIFIED: `uv run pytest` 25/25 pass, ruff clean, offline/deterministic; `uv run anvil demo` → ORGANIC curve 0%→50%→83%→100% over 4 iters (memory +6/+3/+1, tokens 488→11869 rising).
Key design: `LearningStubProvider` = deterministic offline model, STATELESS (gauntlet reuses one instance across attempts/tasks — derive task from messages[0], turn idx from assistant-msg count). STAGED pitfalls: 6 scenarios have difficulty 1-3 (cues tuple + one playbook per stage); each pitfall only surfaces after the prior fix; reflection addresses the FIRST unmet blocker → learns one cue/iteration → hard tasks take more iters (that's what makes the curve uneven, NOT a knob). Reflect on EVERY failing task/cycle (lessons_per_iteration now optional cap, default None). Tokens content-derived via loom.estimate_tokens (rise as memory grows the system prompt). Improvement HONEST: each cue genuinely appears in gauntlet's failure evidence. Earlier version had a fake-looking +2/+2/+2 curve (equal-difficulty tasks + fixed cap + flat per-step tokens) — user flagged it, redesigned 2026-08-21.
README demo shown via animated GIF recorded with VHS (`brew install vhs`): `demo/anvil.tape` → `demo/anvil.gif`, embedded at TOP of README. Pattern (Hide/Show to activate venv off-camera, `on_iteration` callback in loop.run + `anvil demo` animates the reveal) is reusable for the other 6 repos' READMEs — that rollout is the likely next task. Swap stub→cogs.AnthropicProvider (a `--live` flag, not yet built) = run a real model.

**Why:** self-improving agent = a closed feedback loop where past outcomes auto-change future behavior (NOT just memory/"having context" — that's only the store/retrieve box). The six repos are exactly the substrate that loop needs.

**Priority (user, 2026-08-21):** build the 7th repo FIRST. THEN unify all seven under a single "AI platform" umbrella name/org (tracking is getting hard) — do NOT do the umbrella rename yet.
