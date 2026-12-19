"""Replay Experiment 017 to diagnose coarse-screening failures; no new measurements."""

import ast
import csv
import itertools
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment010 import expression_value, grammar, sensor
from experiment014 import simulate
from experiment015 import fit_parameters


SOURCE = 'experiment017-20261218-172444-512611'
GRID = np.array(list(itertools.product(np.linspace(.3, .7, 9), np.linspace(.3, .6, 7))))
COARSE = [i for i, (a, c) in enumerate(GRID) if a in (.3, .7) and c in (.3, .6)]


def evaluate_grid(expression, strength, controls):
    """Simulate all parameter pairs and all saved worlds in one NumPy batch."""
    a = GRID[None, :, 0, None]
    c = GRID[None, :, 1, None]
    x = np.zeros((len(controls), len(GRID), controls.shape[1]))
    h = np.zeros_like(x)
    for u in np.moveaxis(controls, -1, 0):
        u = u[:, None, :]
        extra = expression_value(expression, dict(x=x, h=h, u=u))
        x, h = a * x + .7 * h + strength * extra, c * h + u
    return x


def parse_model(value):
    # Older CSVs contain repr(np.float64(...)) rather than plain floats.
    return ast.literal_eval(re.sub(r'np\.float64\(([^()]+)\)', r'\1', value))


def main():
    root = Path(__file__).parent / 'results'
    with (root / SOURCE / 'paired.csv').open(newline='') as handle:
        saved = [row for row in csv.DictReader(handle) if row['step'] == '24' and row['policy'] == 'continuous_active']
    controls = np.array([json.loads(row['interventions']) for row in saved])
    observations = np.array([json.loads(row['observations']) for row in saved])
    truths = [parse_model(row['truth']) for row in saved]

    # Remove numerically equivalent syntax based on independent, public design
    # points, rather than counting aliases as distinct scientific hypotheses.
    rng = np.random.default_rng(4905)
    probe_points = rng.uniform(-1.7, 1.7, size=(32, 3))
    probes = dict(zip(('x', 'h', 'u'), probe_points.T))
    signatures = set()
    structures = []
    terms = []
    for expression, strength in itertools.product(grammar(5), (-.35, .35)):
        term = strength * expression_value(expression, probes)
        signature = np.round(term, 9).tobytes()
        if signature in signatures:
            continue
        signatures.add(signature)
        structures.append((expression, strength))
        terms.append(term)
    terms = np.array(terms)
    truth_terms = np.array([strength * expression_value(expression, probes) for expression, strength, _, _ in truths])

    coarse_scores, fine_scores, fine_starts = [], [], []
    for expression, strength in structures:
        predicted = evaluate_grid(expression, strength, controls)
        residuals = np.sum((np.clip(predicted, -6, 6) - observations[:, None, :]) ** 2, axis=-1)
        coarse_scores.append(residuals[:, COARSE].min(axis=1))
        fine_scores.append(residuals.min(axis=1))
        fine_starts.append(residuals.argmin(axis=1))
    coarse_scores = np.array(coarse_scores).T
    fine_scores = np.array(fine_scores).T
    fine_starts = np.array(fine_starts).T
    rows = []
    bins = np.linspace(-6, 6, 121)
    for world, (saved_row, truth) in enumerate(zip(saved, truths)):
        matches = np.flatnonzero(np.max(np.abs(terms - truth_terms[world]), axis=1) < 1e-8)
        if not len(matches):
            raise RuntimeError('True expression did not appear in the grammar')
        coarse_order = np.argsort(coarse_scores[world], kind='stable')
        fine_order = np.argsort(fine_scores[world], kind='stable')
        coarse_rank = min(np.flatnonzero(np.isin(coarse_order, matches))) + 1
        fine_rank = min(np.flatnonzero(np.isin(fine_order, matches))) + 1
        truth_index = matches[np.argmin(fine_scores[world, matches])]
        oracle, oracle_residual = fit_parameters(*structures[truth_index], GRID[fine_starts[world, truth_index]], controls[world], observations[world])
        original = parse_model(saved_row['recovered'])
        original_residual = float(np.sum((np.clip(simulate(*original, controls[world]), -6, 6) - observations[world]) ** 2))

        # Test a parameter-tolerant screen with the same 24 continuous fits as
        # the original method, using neither truth nor held-out outcomes.
        fitted = [(index, *fit_parameters(*structures[index], GRID[fine_starts[world, index]], controls[world], observations[world]))
                  for index in fine_order[:24]]
        winner, recovered, residual = min(fitted, key=lambda item: item[2])
        correct = bool(winner in matches)
        # The simulator uses a quantized sensor. Use its actual likelihood to
        # quantify ambiguity instead of treating tiny residual differences as
        # decisive. The 10:1 cutoff is an exploratory reporting threshold, not
        # a calibrated confidence guarantee.
        observed_bins = np.argmin(np.abs(observations[world, :, None] - bins), axis=1)
        log_likelihoods = []
        for index, model, _ in fitted:
            probability = sensor(simulate(*model, controls[world]), bins)
            log_likelihoods.append(float(np.log(probability[np.arange(len(observed_bins)), observed_bins]).sum()))
        best_log = max(log_likelihoods)
        plausible = [index for (index, _, _), log in zip(fitted, log_likelihoods) if best_log - log <= np.log(10)]
        truth_logs = [log for (index, _, _), log in zip(fitted, log_likelihoods) if index in matches]
        truth_log_gap = best_log - max(truth_logs) if truth_logs else None
        rows.append(dict(world=int(saved_row['world']), original_correct=saved_row['structure_correct'] == 'True',
                         original_retained=saved_row['shortlist_contains_truth'] == 'True', coarse_rank=int(coarse_rank),
                         fine_rank=int(fine_rank), fine_retained=bool(fine_rank <= 24), fine_correct=correct,
                         original_residual=original_residual, oracle_truth_residual=oracle_residual,
                         fine_winner_residual=residual, plausible_count=len(plausible),
                         plausible_contains_truth=bool(np.isin(plausible, matches).any()), truth_log_gap=truth_log_gap,
                         truth=repr(truth), oracle_fit=repr(oracle),
                         fine_winner=repr(recovered)))
    missed = [r for r in rows if not r['original_retained']]
    summary = dict(source=SOURCE, worlds=len(rows), unique_structures=len(structures), parameter_grid=len(GRID),
                   new_measurements=0, original_retained=sum(r['original_retained'] for r in rows),
                   original_correct=sum(r['original_correct'] for r in rows),
                   previously_excluded=len(missed),
                   excluded_truth_beats_original=sum(r['oracle_truth_residual'] < r['original_residual'] for r in missed),
                   fine_retained=sum(r['fine_retained'] for r in rows), fine_correct=sum(r['fine_correct'] for r in rows),
                   plausible_contains_truth=sum(r['plausible_contains_truth'] for r in rows),
                   mean_plausible_count=float(np.mean([r['plausible_count'] for r in rows])),
                   coarse_rank_max=max(r['coarse_rank'] for r in rows), fine_rank_max=max(r['fine_rank'] for r in rows),
                   retention_by_shortlist={size: dict(coarse=sum(r['coarse_rank'] <= size for r in rows),
                                                    fine=sum(r['fine_rank'] <= size for r in rows)) for size in (24, 48, 96, 192)})
    folder = root / datetime.now().strftime('shortlist-diagnostic-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    with (folder / 'per_world.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
