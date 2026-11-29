# Reproducible Public Multi-Repo, 5-Language Controlled A/B Proof (`pi-s3`)

> **Summary (Independent Compiler, `-race`, & Behavioral Oracle Only):** Across **32 non-toy coding tasks (`384` full agent trajectories)** drawn from **`kubernetes/kubernetes` (`Go`)**, **`apache/kafka` (`Java` + `Scala`)**, **`NousResearch/hermes-agent` (`Python` + `TypeScript`)**, and **`dimetron/pi-go` (`Go`)**, S3's deterministic structural sensors cut the share of agent PRs that ship concurrency or cross-file contract bugs by **`34.4%` pooled across 5 models (`32` -> `21` buggy PRs across `160` paired tasks, exact paired McNemar `p = 0.0347`; escaped bugs `46` -> `30`, `-34.8%`)** at under half a second per task and zero cloud calls. Clean completion is mixed (`111` -> `118`, `+4.4 pp` pooled, `p = 0.230`), and 3 of 5 models paid a `-3` functional-completion tax under the 6-turn cap.

---

## 1. Independent Zero-Circularity Headline Matrix (`N = 32` Tasks / Arm · `160` Paired Tasks)

Scored strictly by an external oracle (**zero `pi-s3` code or CLI calls**): `go test -race` (ThreadSanitizer + K8s `ready.wait` livelock & `FIFO.Pop` tests), `javac 21` + `java` (`ReentrantLock` / monitor runtime blocking + `BufferPool` byte conservation), `scalac 2.13` + `scala`, multi-threaded `Python 3.13`, and `Node 22` (`--experimental-strip-types`):

| Model (`32` Tasks / Arm) | Functional (`B` -> `S3`) | Independent Clean (`B` -> `S3`) | Delta Clean (McNemar `p`) | Buggy PRs (`B` -> `S3`, McNemar `p`) | Escaped Bugs (`B` -> `S3`) | `stateful_narrow_window` Clean (`B` -> `S3`) | Cost (`B` -> `S3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ollama/gemma4:latest`** (`8B` local) | `23` -> `20` | `11` (`34.4%`) -> **`15` (`46.9%`)** | `+12.5 pp` (`0.219`) | **`12` -> `5`** (`0.065`) | **`16` -> `6`** | `31.2%` -> `37.5%` (`5` -> `1` buggy) | `$0.00` -> `$0.00` |
| **`deepseek/deepseek-v4.1-flash`** (`6`-turn) | `30` -> `31` | `25` (`78.1%`) -> **`26` (`81.2%`)** | `+3.1 pp` (`1.000`) | `5` -> `5` (`1.000`) | `8` -> `8` | `81.2%` -> `93.8%` | `$0.03` -> `$0.04` |
| **`anthropic/claude-sonnet-5.5`** | `28` -> **`32`** | `23` (`71.9%`) -> **`27` (`84.4%`)** | `+12.5 pp` (`0.125`) | `5` -> `5` (`1.000`) | `7` -> `9` | `81.2%` -> **`100.0%` (`16/16`)** | `$0.72` -> `$0.98` |
| **`openai/gpt-5.3-codex`** | `30` -> `27` | `25` (`78.1%`) -> `24` (`75.0%`) | `-3.1 pp` (`1.000`) | **`5` -> `3`** (`0.625`) | **`8` -> `3`** | `93.8%` -> `81.2%` (`1` -> `0` buggy) | `$0.73` -> `$0.84` |
| **`x-ai/grok-4.7`** | `32` -> `29` | `27` (`84.4%`) -> `26` (`81.2%`) | `-3.1 pp` (`1.000`) | **`5` -> `3`** (`0.500`) | **`7` -> `4`** | `93.8%` -> `87.5%` (`1` -> `0` buggy) | `$0.44` -> `$0.54` |
| **Pooled (`160` pairs, 5 models)** | **`143` -> `139`** (`0.541`) | **`111` -> `118`** (`+4.4 pp`, `0.230`) | **`+4.4 pp`** | **`32` -> `21` (`-34.4%`, `p=0.0347`)** | **`46` -> `30` (`-34.8%`)** | `76.2%` -> `80.0%` (`8` -> `2` buggy) | — |
| **`s3_routed`** (`deepseek` -> `sonnet`, `17%` slow) | `32/32` | `25/32` (`78.1%`) | *(below hooked DS `26/32`)* | `7` | `10` | `93.8%` (`15/16`) | `$0.45` |

---

## 2. 3-Way Symbolic-Only vs. Full-S3 Ablation (`ollama/gemma4:latest`, `N = 32`)

Running **Arm C (`sensors_only`, `PI_SYSTEM1_URL=off`, `0` neural calls)** isolates the pure Go AST/polyglot sensor layer from the Apple Silicon neural tier (`s3-cortexd`):

| Arm (`ollama/gemma4:latest`, `N = 32`) | Independent Functional | Independent Clean | Buggy PRs (`Escaped Bugs`) | S3 Engine Latency / Task | Neural Calls |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm A: `baseline`** (no hooks) | `23/32` | `11/32` (`34.4%`) | `12` (`16` bugs) | `0 ms` | `0` |
| **Arm C: `sensors_only`** (`PI_SYSTEM1_URL=off`) | `19/32` | **`14/32` (`43.8%`)** | **`5` (`6` bugs)** | **`316.8 ms`** | **`0`** |
| **Arm B: `s3_hooked`** (live `s3-cortexd` ANE/GPU) | `20/32` | **`15/32` (`46.9%`)** | **`5` (`6` bugs)** | `434.0 ms` | live |

- **Sensors carry single-model bug prevention (`100%` of `12` -> `5`):** Final diffs between `sensors_only` and `s3_hooked` were identical on `26/32` tasks; forensics showed all `6` remaining divergences came from Go's randomized map iteration shuffling `BuildPreFlightRadar` bullets on Turn 1. After sorting `coWrite` pairs (`9637a8d`), 3 live same-config repeats (`temp = 0, seed = 42`) on `T02`, `T10`, and `T19` produced **`9/9` (`100%`) byte-identical diffs, turns, and token counts** (`0.0%` run-to-run variance). Pure Go `pi s3` runs on Linux/CI with zero Neural Engine required.
- **Neural routing status:** `s3_routed` (`25/32` clean, `7` buggy) scored below `deepseek-v4.1-flash` with hooks and no routing (`26/32` clean, `5` buggy), so the neural tier has not yet demonstrated routing value over a simple rule-based router.

---

## 3. Four Honest Findings (Including Trade-Offs & Sensor Fixes)

1. **Buggy-PR Reduction Is Statistically Significant (`p = 0.0347`):** Across `160` paired tasks, S3 fixed `17` buggy baseline PRs vs. `6` newly broken (`32` -> `21`, `-34.4%`). Across all three frontier flagships (`sonnet`, `codex`, `grok-4.7`), `s3_hooked` shipped **`0` concurrency/invariant failures across all `16` `stateful_narrow_window` tasks**.
2. **Two Distinct Effects ("Help It Finish" vs. "Help It See"):** On `claude-sonnet-5.5`, the entire `+12.5 pp` clean gain came from functional completion (`28` -> `32`, buggy tasks flat `5` -> `5`, escaped bugs `7` -> `9`). On `gemma4`, `codex`, and `grok-4.7`, S3 cut buggy PRs (`12`->`5`, `5`->`3`, `5`->`3`) while losing `-3` functional completions each.
3. **Root Cause of the Functional-Completion Tax (`0/14` Stop-Hook Vetoes):** Inspecting all `14` cases across 5 models where `baseline` was functional and `s3_hooked` was not shows **`0/14` had a Stop-hook veto (`vetoes = 0`)**. Instead:
   - **`6/14`** hit the `max_turns = 6` cap with `empty_diff` / unfinished edit after spending extra turns inspecting coupled fields/callers surfaced by Pre-Flight Radar (`codex` `T06, T15, T28`; `grok-4.7` `T15, T30`; `gemma4` `T05`).
   - **`5/14`** hit compile/runtime errors (`grok-4.7` `T29` `undefined: strings`, `gemma4` `T29` `undefined: log`, `codex` `T16` `failedPartitions.clear()`, `gemma4` `T02, T19`).
   - **`3/14`** were partial edits or syntax errors (`gemma4` `T22, T24`; `deepseek` `T22`).
4. **Sensor Calibrations Landed (Pending Re-Run Validation):** Based on the independent oracle's disagreements, `internal/sense` now filters benign auxiliary telemetry/sweep fields (`FIFO.syncedClosed`, `BotLoopGuard._last_sweep`), requires `>=50%` conditional co-mutation density, adds a `<1 ms` Go `MISSING_IMPORT` AST sensor (catching `T29`), and adds an Adaptive Reader Policy (`-45.5%` radar bytes on DeepSeek replay). Note that the table above reflects the trajectories recorded *before* these calibrations; re-running `codex` and `grok-4.7` with the updated binary is required to verify whether the `-3.1 pp` tax closes.

---

## Appendix: Superseded Self-Graded Results (~4x Baseline Bug Overcount)

> **Historical record only — superseded by Section 1 above.** The original harness graded `escaped_structural_bugs` using `pi-s3 s3 audit`, the same detector that steered `s3_hooked`. Re-scoring with the independent compiler/`-race` oracle showed the self-grader overcounted baseline bugs by ~4x (`codex: 34 vs. 8`, `grok-4.7: 27 vs. 7`) by penalizing benign auxiliary co-mutations (`T03`, `T05`, `T15`, `T19`) and missing unimported Go packages (`T29`).

| Model (`32` Tasks / Arm) | Self-Graded Clean (`B` -> `S3`) | Self-Graded Escaped Bugs (`B` -> `S3`) | Agreement w/ Independent Oracle (`B` / `S3`) |
| :--- | :---: | :---: | :---: |
| `ollama/gemma4:latest` | `14/32` (`43.8%`) -> `21/32` (`65.6%`) | `41` -> `15` | `84.4%` / `81.2%` |
| `deepseek/deepseek-v4.1-flash` (`6`-turn) | `25/32` (`78.1%`) -> `24/32` (`75.0%`) | `19` -> `30` | `93.8%` / `93.8%` |
| `anthropic/claude-sonnet-5.5` | `20/32` (`62.5%`) -> `24/32` (`75.0%`) | `26` -> `30` | `90.6%` / `90.6%` |
| `openai/gpt-5.3-codex` | `21/32` (`65.6%`) -> `25/32` (`78.1%`) | `34` -> `10` | `87.5%` / `96.9%` |
| `x-ai/grok-4.7` | `24/32` (`75.0%`) -> `27/32` (`84.4%`) | `27` -> `10` | `90.6%` / `96.9%` |
| `s3_routed` (`deepseek` -> `sonnet`) | `23/32` (`71.9%`) | `30` | `93.8%` |
