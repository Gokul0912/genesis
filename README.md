# genesis

Can a program work out the equations behind an unfamiliar system with fewer experiments than existing methods, by choosing each next experiment to tell its candidate equations apart?

That's the question this repo is testing. In most real science the expensive part is running experiments, not fitting curves, so the goal is to cut the number of experiments: at least 2x fewer for the same recovery rate, measured on a public benchmark against published tools.

## How it works

The program gets access to a simulator it knows nothing about. It then loops:

1. propose candidate equations (structure search plus continuous parameter fitting),
2. keep the ones that still fit the data,
3. pick the next experiment that best separates the survivors,
4. check the winner on conditions it never saw.

## Where it stands

After 31 experiments: useful groundwork, but nothing that beats existing methods yet.

| Finding | Experiments | Holds up? |
|---|---|---|
| Continuous parameter fitting beats a parameter grid by a lot (0/12 to 6/12; 21/48 to 42/48 on replay) | 015, thermal replay | Yes, now the default |
| Loose screening keeps the true equation in the shortlist (24/24) | 017 replay, 018 | Yes, on this grammar |
| Endpoint-only data often can't tell rival equations apart; seeing the whole trajectory helps (11/12 at 6 runs vs 9/12 at 24) | identifiability diagnostic, 021 | Yes. The most interesting result so far |
| Picking experiments to separate the top rivals beats standard information gain by 2x | 012, 013, 019, 020, 026 | No. Best was 1.18 to 1.46x |
| Reusing discovered pieces across environments speeds things up | 002 to 005, 014 | No. About 1x on fresh cases |

Experiment 012 recovered 44 of 48 equations exactly without access to hidden state, using 16.3 measurements on average against 19.3 for information gain.

So far every comparison is against my own code on worlds from my own grammar. That's the main weakness, and the next phase fixes it.

## Next

1. Benchmark against PySR and SINDy on ODEBench, at equal experiment budgets. Drop any part of this pipeline that they beat.
2. Test one new idea, decided in advance: let the program choose *what to measure*, not only which experiment to run. Evaluate it once on a frozen test set.
3. Only if that passes: noise, hidden state, equations outside the grammar, and one cheap real physical system.

The full plan, with decision rules and when to stop, is in [RESEARCH_DIRECTION.md](RESEARCH_DIRECTION.md). Product checkpoints are in [ROADMAP.md](ROADMAP.md).

## Files

```
experiment001.py ... experiment031.py   one experiment per file
diagnose_*.py                           diagnostics (identifiability, shortlist, discrimination, ...)
results/                                one folder per run
```

Each script runs on its own and writes a new folder under `results/`:

```powershell
python -B experiment012.py
```

Needs Python 3.11+, `numpy` and `sympy`. Runs on a laptop CPU.

## Related work

PySR (Cranmer, 2023), AI Feynman (Udrescu and Tegmark, 2020), SRBench (La Cava et al., 2021), SINDy (Brunton et al., 2016), ODEFormer and ODEBench (d'Ascoli et al., 2023), Box and Hill (1967), LLM-SR (Shojaee et al., 2024), AI Descartes (Cornelio et al., 2023).

MIT licensed.
