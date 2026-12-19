# GENESIS: research direction

Written 2026-12-18. This replaces "keep running experiments until a checkpoint passes" with a plan
that can actually show whether GENESIS has something new.

## The question

**Can a system find the governing laws of an unfamiliar system using far fewer experiments than
the best existing methods, by alternating between proposing laws and designing the experiment
that best tells them apart?**

"Far fewer" means **at least 2× fewer experiments for the same exact-recovery rate**, measured
on a **public benchmark** against **published tools**, not against our own code.

This is narrower than "intelligence that discovers its own knowledge". It's the narrowest version
that is testable on a laptop and would still matter: in most real science and engineering, the
expensive part is running experiments, not fitting equations.

## What the 31 experiments actually showed

Verdict: useful groundwork, no evidence of anything new yet.

| Finding | Experiments | Holds up? |
|---|---|---|
| Continuous parameter fitting beats a parameter grid by a wide margin (0/12 vs 6/12; 21/48 vs 42/48 on replay) | 015, thermal replay | Yes. Standard method, now the default |
| Screening many structures loosely keeps the true law in the shortlist (24/24) | 017 replay, 018 | Yes, on our own grammar |
| Endpoint-only data often can't separate rival laws; seeing the trajectory helps (11/12 at 6 runs vs 9/12 at 24) | identifiability diagnostic, 021 | Yes. The most interesting result so far |
| Picking experiments to separate the top rival laws beats standard information gain by 2× | 012, 013, 019, 020, 026 | **No.** Best was 1.18–1.46×. Every variant tied the baseline |
| Reusing discovered pieces across environments speeds up discovery | 002–005, 014 | **No.** 7× on a hand-built case, about 1× on fresh ones |

Four problems with the work so far:

1. **No external baseline.** Every comparison is our code against our code. The notes say the
   continuous fitter is "an in-house implementation of an established method" because SciPy
   wasn't installed. We don't know whether PySR or SINDy would already beat the whole pipeline.
2. **No public benchmark.** Every world comes from our own grammar or our own simulator, so a
   pass only shows the method suits what we built.
3. **Experiments 023–031 stopped being discovery.** The thermal lab chooses among **four
   hand-written models** (`MECHANISMS` in `experiment023.py`). That's model discrimination, a
   problem solved in principle by Box & Hill in 1967. Tuning it further can't produce a
   discovery result.
4. **Tuning against the target.** About 31 variants were each checked against the same 90%/2×
   bar. If one passes after enough tries, that's luck as much as method. Several notes already
   flag that the results are a "reproduction of standard principles".

## Prior work we have to beat or build on

We have to verify these and check for newer work before claiming anything is new (Phase 0).

- **Symbolic regression:** PySR (Cranmer 2023), AI Feynman (Udrescu & Tegmark 2020),
  SRBench (La Cava et al. 2021).
- **Discovering dynamics:** SINDy (Brunton et al. 2016) and PySINDy, ODEFormer and its ODEBench
  set of 63 ODEs (d'Ascoli et al. 2023).
- **Choosing experiments:** Bayesian optimal experimental design; Box & Hill (1967) for picking
  between rival models.
- **LLM-driven discovery:** LLM-SR (Shojaee et al. 2024), LLM-SRBench (2025), AI Descartes
  (Cornelio et al. 2023), DiscoveryWorld (Jansen et al. 2024).
- **Robot scientists:** Adam and Eve (King et al.), which closed the experiment loop in biology.

**Where something new might be:** most symbolic-regression tools assume the data is fixed.
Most experiment-design work assumes a fixed, small set of candidate models. Fewer systems close
the loop where the regressor *proposes* new structures and the designer *chooses the next
experiment* to tell them apart, and fewer still report experiments-to-recovery on a public
benchmark. Phase 0 checks whether that gap is real.

## Plan

### Phase 0: baseline gate (about 1 week, laptop CPU)

The aim is to learn whether our pipeline adds anything, and what the real field looks like.

1. Install PySR and PySINDy in a separate `genesis-env`.
2. Benchmark: a fixed subset of ODEBench (start with 12 systems, then all 63). A simulator lets
   us choose experiments: initial conditions, input signals, sampling times.
3. Run three arms with the same experiment budget, each budget measured in simulator runs:
   - **A.** PySR or SINDy on random experiments (space-filling design)
   - **B.** Our current pipeline (continuous fit plus information gain), ported to the benchmark
   - **C.** PySR proposing laws, plus standard experiment design across its top candidates
4. For each budget (2, 4, 8, 16, 32 runs), measure exact-recovery rate and held-out prediction
   error.
5. Do a 2–3 day literature search for closed-loop "propose law, then design experiment" work
   published 2023–2026.

**Decision rule:**
- If A or C matches or beats B, drop the in-house fitter, use PySR or SINDy for proposing laws,
  and put all research effort into choosing experiments.
- If the literature search finds the closed loop already done and reported on a public
  benchmark, pick a different gap (see "Alternative questions") before writing more code.

### Phase 1: one original idea, tested once (about 1 month)

Pick **one** mechanism, written down before testing. The strongest candidate, based on the
identifiability result:

> **Choose what to observe as well as which experiment to run.** Most laws we failed to
> recover couldn't be told apart from endpoint data at all. A system that decides which
> quantity to measure, and when, for the hypotheses still standing might cut experiment counts
> where input design alone can't.

Rules for Phase 1:
- **Freeze the test set first.** Pick the ODEBench systems and seeds and set them aside. Use a
  separate development set for tuning.
- **Evaluate on the test set once**, at the end. If it fails, the idea failed. Don't tune and
  rerun on the same test set.
- **Compare against arm C**, the strongest baseline, not against arm A.
- **Use a pass/fail bar set beforehand:** ≥2× fewer runs to reach the same recovery rate as C,
  with paired results over at least 48 systems or seeds, and a McNemar test on recovered or not.

### Phase 2: harder systems (only if Phase 1 passes)

Hidden state, noise, and laws outside the grammar. Then one real low-cost physical system,
because discovering simple equations from clean simulated data is already a solved problem.

## Alternative questions if the closed loop is taken

- **Knowing when it can't know:** return a verified set of equivalent laws plus the experiment
  that would separate them, instead of a single answer. Built on the identifiability diagnostic.
- **Cumulative discovery:** laws found in environment 1 become building blocks in environment 2.
  Our toy tests found no gain (002–005, 014), but they used tiny grammars where search was
  already cheap.

## When to stop

- After Phase 0: if the in-house pipeline is weaker than PySR and the closed loop is already
  published, GENESIS has no current edge. Pick an alternative question, or stop.
- After Phase 1: if the frozen test set misses the 2× bar, write up what was learned and stop
  that mechanism. Don't add variants.

## Skills this needs

To challenge existing methods you have to know them well. Minimum reading before Phase 1:
- The PySR paper and docs
- The SINDy paper
- A tutorial on Bayesian experimental design (Rainforth et al., "Modern Bayesian Experimental
  Design", 2023)
- Basic ODEs and dynamical systems: Strogatz, *Nonlinear Dynamics and Chaos*, chapters 1–6

## Status of older work

- Keep experiments 001–031 and their results as they are. They're the record.
- Freeze the thermal track (023–031). Don't add new experiments to it.
