"""Replay fixed-sparse histories and compare profile ranking with evidence integration."""

import argparse
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from diagnose_shortlist import GRID, parse_model
from experiment010 import expression_value, grammar, sensor
from experiment014 import simulate
from experiment015 import fit_parameters
from experiment021 import trace_grid, scheduled_model, log_weights
from experiment022 import SEED


SOURCE = 'experiment022-20261218-183350-270527'


def grid_predictions(expression, strength, controls, parameters, timings):
    a = parameters[:, 0, None]
    c = parameters[:, 1, None]
    x = np.zeros((len(parameters), len(controls)))
    h = np.zeros_like(x)
    trace = []
    for u in controls.T:
        extra = expression_value(expression, dict(x=x, h=h, u=u))
        x, h = a * x + .7 * h + strength * extra, c * h + u
        trace.append(x)
    return np.take_along_axis(np.stack(trace, axis=-1), timings[None, :, :], axis=-1)


def integrated_evidence(structure, controls, observed_bins, timings, bins):
    """Numerical marginal likelihood with a uniform bounded parameter prior."""
    a = np.linspace(.3, .7, 41)
    c = np.linspace(.3, .6, 31)
    parameters = np.array(list(itertools.product(a, c)))
    wa, wc = np.ones(len(a)), np.ones(len(c))
    wa[[0, -1]] = .5
    wc[[0, -1]] = .5
    quadrature = np.outer(wa, wc).ravel()
    quadrature /= quadrature.sum()
    predictions = grid_predictions(*structure, controls, parameters, timings)
    probability = sensor(predictions, bins).reshape(len(parameters), -1, len(bins))
    observed = observed_bins.ravel()
    logs = np.log(probability[:, np.arange(len(observed)), observed]).sum(axis=1)
    weighted = logs + np.log(quadrature)
    maximum = weighted.max()
    return float(maximum + np.log(np.exp(weighted - maximum).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay', required=True)
    args = parser.parse_args()
    root = Path(__file__).parent / 'results'
    with (root / SOURCE / 'paired.csv').open(newline='') as handle:
        original = {(r['world'], r['runs']): r for r in csv.DictReader(handle) if r['policy'] == 'fixed_sparse'}
    with (root / args.replay / 'paired.csv').open(newline='') as handle:
        replay = list(csv.DictReader(handle))
    for row in replay:
        expected = original[row['world'], row['runs']]
        if (row['truth'] != expected['truth'] or row['recovered'] != expected['recovered'] or row['correct'] != expected['correct']
                or abs(float(row['endpoint_rmse']) - float(expected['endpoint_rmse'])) > 1e-12):
            raise RuntimeError('Deterministic replay differs from saved experiment')
    final = [r for r in replay if r['runs'] == '12']
    rng = np.random.default_rng(SEED)
    rng.choice((-1.5, -.75, 0., .75, 1.5), size=(64, 6))
    endpoint_test = rng.uniform(-1.3, 1.3, size=(32, 7))
    state_test = rng.uniform(-1.7, 1.7, size=(32, 3))
    state_values = dict(zip(('x', 'h', 'u'), state_test.T))
    probes = dict(zip(('x', 'h', 'u'), np.random.default_rng(4905).uniform(-1.7, 1.7, size=(32, 3)).T))
    bins = np.linspace(-6, 6, 121)
    seen = set()
    structures = []
    for expression, strength in itertools.product(grammar(5), (-.35, .35)):
        signature = np.round(strength * expression_value(expression, probes), 9).tobytes()
        if signature not in seen:
            seen.add(signature)
            structures.append((expression, strength))
    rows = []
    for row in final:
        truth = parse_model(row['truth'])
        controls = np.array(json.loads(row['interventions']))
        timings = np.array(json.loads(row['timings'])) - 1
        observed = np.array(json.loads(row['observations']))
        observed_bins = np.argmin(np.abs(observed[..., None] - bins), axis=-1)
        model = scheduled_model(timings)
        # Recreate all screening scores and exactly the same 24 continuous fits.
        predictions = np.array([trace_grid(*structure, controls) for structure in structures])
        predictions = np.take_along_axis(predictions, timings[None, None, :, :], axis=-1)
        residuals = np.sum((np.clip(predictions, -6, 6) - observed) ** 2, axis=(-1, -2))
        starts = residuals.argmin(axis=1)
        order = np.argsort(residuals.min(axis=1), kind='stable')[:24]
        fitted = [fit_parameters(*structures[i], GRID[starts[i]], controls, observed, simulate_model=model)[0] for i in order]
        profile_logs = log_weights(fitted, controls, observed_bins, bins, model)
        evidence_logs = np.array([integrated_evidence(fit[:2], controls, observed_bins, timings, bins) for fit in fitted])
        profile_winner = int(np.argmax(profile_logs))
        evidence_winner = int(np.argmax(evidence_logs))
        expected_term = truth[1] * expression_value(truth[0], state_values)
        matches = np.array([np.max(np.abs(fit[1] * expression_value(fit[0], state_values) - expected_term)) < 1e-8 for fit in fitted])
        expected = simulate(*truth, endpoint_test)
        for method, logs, winner in (('profile', profile_logs, profile_winner), ('marginal_evidence', evidence_logs, evidence_winner)):
            probabilities = np.exp(logs - logs.max())
            probabilities /= probabilities.sum()
            truth_log_gap = logs.max() - np.max(logs[matches]) if matches.any() else None
            plausible = logs >= logs.max() - np.log(10)
            recovered = fitted[winner]
            rows.append(dict(world=int(row['world']), method=method, original_correct=row['correct'] == 'True',
                             correct=bool(matches[winner]), retained=bool(matches.any()),
                             plausible_retained=bool(np.any(matches & plausible)), plausible_count=int(plausible.sum()),
                             true_model_weight=float(probabilities[matches].sum()), truth_log_gap=truth_log_gap,
                             endpoint_rmse=float(np.sqrt(np.mean((simulate(*recovered, endpoint_test) - expected) ** 2))),
                             truth=repr(truth), recovered=repr(recovered)))
        print(f'Diagnosed world {row["world"]}', flush=True)
    summary = dict(source=SOURCE, replay=args.replay, verified_replay_rows=len(replay), new_information=0,
                   worlds=len(final), quadrature_points=41 * 31, methods={})
    for method in ('profile', 'marginal_evidence'):
        selected = [r for r in rows if r['method'] == method]
        summary['methods'][method] = dict(correct=sum(r['correct'] for r in selected), retained=sum(r['retained'] for r in selected),
            plausible_retained=sum(r['plausible_retained'] for r in selected),
            mean_plausible=float(np.mean([r['plausible_count'] for r in selected])),
            endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])))
    folder = root / datetime.now().strftime('sparse-selection-diagnostic-%Y%m%d-%H%M%S-%f')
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
