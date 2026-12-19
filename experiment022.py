"""Optimize visible-state observation times jointly with experimental inputs."""

import argparse
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from diagnose_shortlist import GRID, COARSE, parse_model
from experiment008 import normalize
from experiment010 import expression_value, grammar, sensor, SIGMA
from experiment014 import simulate
from experiment021 import (TraceScreen, simulate_trace, scheduled_model, observe,
                           log_weights, particles_from_fit)


SEED = 20270104
PAIRS = np.array(list(itertools.combinations(range(6), 2)))
FULL = np.arange(6)[None, :]
POLICIES = ('fixed_sparse', 'adaptive_sparse', 'full_trace')


def schedule_scores(weights, predictions, schedules):
    """Joint Gaussian information proxy for each input/timing combination."""
    predictions = np.clip(predictions, -6, 6)
    centered = predictions - np.einsum('h,hat->at', weights, predictions)
    covariance = np.einsum('h,hat,has->ats', weights, centered, centered)
    selected = covariance[:, schedules[:, :, None], schedules[:, None, :]]
    _, logdet = np.linalg.slogdet(np.eye(schedules.shape[1]) + selected / SIGMA ** 2)
    return .5 * logdet


def optimize_schedule(models, weights, menu, predictions, schedules):
    significant = np.flatnonzero(weights > 1e-8)
    significant_weights = normalize(weights[significant])
    scores = schedule_scores(significant_weights, predictions[significant], schedules)
    start, _ = np.unravel_index(int(np.argmax(scores)), scores.shape)
    current = menu[start].copy()
    shortlist = significant[np.argsort(-weights[significant])[:64]]
    local_weights = normalize(weights[shortlist])
    for delta in (.375, .1875):
        neighbors = [current.copy()]
        for coordinate in range(len(current)):
            for direction in (-1, 1):
                neighbor = current.copy()
                neighbor[coordinate] = np.clip(neighbor[coordinate] + direction * delta, -1.5, 1.5)
                neighbors.append(neighbor)
        neighbors = np.array(neighbors)
        predicted = np.array([simulate_trace(*models[i], neighbors) for i in shortlist])
        scores = schedule_scores(local_weights, predicted, schedules)
        winner, _ = np.unravel_index(int(np.argmax(scores)), scores.shape)
        current = neighbors[winner].copy()
    finalists = np.array([menu[start], current])
    predicted = np.array([simulate_trace(*models[i], finalists) for i in significant])
    scores = schedule_scores(significant_weights, predicted, schedules)
    winner, timing = np.unravel_index(int(np.argmax(scores)), scores.shape)
    return finalists[winner], schedules[timing]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=int, default=12)
    parser.add_argument('--runs', type=int, default=12)
    parser.add_argument('--replay-fixed', action='store_true', help='Reconstruct the original fixed-sparse observations only.')
    args = parser.parse_args()
    policies = ('fixed_sparse',) if args.replay_fixed else POLICIES
    rng = np.random.default_rng(SEED)
    menu = rng.choice((-1.5, -.75, 0., .75, 1.5), size=(64, 6))
    endpoint_test = rng.uniform(-1.3, 1.3, size=(32, 7))
    state_test = rng.uniform(-1.7, 1.7, size=(32, 3))
    state_values = dict(zip(('x', 'h', 'u'), state_test.T))
    bins = np.linspace(-6, 6, 121)
    probes = dict(zip(('x', 'h', 'u'), np.random.default_rng(4905).uniform(-1.7, 1.7, size=(32, 3)).T))
    seen = set()
    structures = []
    for expression, strength in itertools.product(grammar(5), (-.35, .35)):
        signature = np.round(strength * expression_value(expression, probes), 9).tobytes()
        if signature not in seen:
            seen.add(signature)
            structures.append((expression, strength))
    root = Path(__file__).parent / 'results'
    previous = set()
    prior_runs = ('experiment015-20261218-171803-287071', 'experiment016-20261218-172047-272439',
                  'experiment017-20261218-172444-512611', 'experiment018-20261218-173607-199502',
                  'experiment019-20261218-180431-537183', 'experiment020-20261218-180959-823476',
                  'experiment021-20261218-182801-716489')
    for name in prior_runs:
        with (root / name / 'paired.csv').open(newline='') as handle:
            previous.update(parse_model(row['truth'])[0] for row in csv.DictReader(handle))
    shallow = set(grammar(4))
    eligible = [expression for expression in grammar(5) if expression not in shallow and expression not in previous
                and any(op in repr(expression) for op in ('sin', 'tanh'))
                and any(op in repr(expression) for op in ("'+'", "'*'"))
                and sum(f"'{name}'" in repr(expression) for name in ('x', 'h', 'u')) >= 2]
    truths = [(eligible[i], float(rng.choice((-.35, .35))), float(rng.uniform(.34, .66)), float(rng.uniform(.33, .57)))
              for i in rng.choice(len(eligible), args.worlds, replace=False)]
    screen = TraceScreen(structures, menu)
    coarse_models = [(*structure, *GRID[i]) for structure in structures for i in COARSE]
    coarse_trace = np.stack([screen.get(action)[:, COARSE, :].reshape(-1, 6) for action in menu], axis=1)
    prior = np.full(len(coarse_models), 1 / len(coarse_models))
    # Choose the strongest average two-reading schedule under the prior before
    # any world is observed. It remains fixed for the entire baseline run.
    fixed = PAIRS[int(np.argmax(schedule_scores(prior, coarse_trace, PAIRS).mean(axis=0)))][None, :]
    schedules = dict(fixed_sparse=fixed, adaptive_sparse=PAIRS, full_trace=FULL)
    rows = []
    for world, truth in enumerate(truths):
        screen.reset()
        expected = simulate(*truth, endpoint_test)
        expected_term = truth[1] * expression_value(truth[0], state_values)
        for policy in policies:
            history, observed, timings, counts = [], [], [], {}
            posterior = prior.copy()
            fitted = None
            particles = None
            for run in range(1, args.runs + 1):
                if particles is None:
                    action, timing = optimize_schedule(coarse_models, posterior, menu, coarse_trace, schedules[policy])
                else:
                    particle_models, weights, menu_predictions = particles
                    action, timing = optimize_schedule(particle_models, weights, menu, menu_predictions, schedules[policy])
                key = tuple(action)
                reading = observe(truth, action, 4000 + world, counts.get(key, 0), bins)[timing]
                counts[key] = counts.get(key, 0) + 1
                history.append(action)
                observed.append(reading)
                timings.append(timing)
                if particles is None:
                    predictions = screen.get(action)[:, COARSE, :].reshape(-1, 6)[:, timing]
                    likelihood = sensor(predictions, bins)
                    log_posterior = np.log(np.maximum(posterior, 1e-300)) + np.log(likelihood[:, np.arange(len(reading)), reading]).sum(axis=1)
                    posterior = normalize(np.exp(log_posterior - log_posterior.max()))
                # Fit once there are at least four sensor observations. Every
                # subsequent run revisits all structures, without truth access.
                if run * len(timing) < 4:
                    continue
                model = scheduled_model(timings)
                fitted = screen.fit(history, bins[np.array(observed)], 'trace', timings=timings)
                fitted_models = [fit for _, fit, _ in fitted]
                logs = log_weights(fitted_models, history, observed, bins, model)
                best = int(np.argmax(logs))
                recovery = fitted_models[best]
                matches = [np.max(np.abs(fit[1] * expression_value(fit[0], state_values) - expected_term)) < 1e-8 for fit in fitted_models]
                plausible = logs >= logs.max() - np.log(10)
                rows.append(dict(world=world, policy=policy, runs=run, sensor_readings=run * len(timing),
                                 truth=repr(truth), recovered=repr(recovery), correct=bool(matches[best]), retained=bool(any(matches)),
                                 plausible_retained=bool(np.any(plausible & matches)),
                                 endpoint_rmse=float(np.sqrt(np.mean((simulate(*recovery, endpoint_test) - expected) ** 2))),
                                 timings=json.dumps([(t + 1).tolist() for t in timings]),
                                 interventions=json.dumps([action.tolist() for action in history]),
                                 observations=json.dumps(bins[np.array(observed)].tolist())))
                if run < args.runs:
                    particle_models, weights = particles_from_fit(fitted, history, observed, bins, model)
                    menu_predictions = np.array([simulate_trace(*p, menu) for p in particle_models])
                    particles = particle_models, weights, menu_predictions
        print(f'World {world + 1}/{args.worlds} complete', flush=True)
    summary = dict(seed=SEED, worlds=args.worlds, fixed_timing=(fixed[0] + 1).tolist(), structures=len(structures), by_runs={}, by_sensor_readings={})
    for metric, key in (('runs', 'by_runs'), ('sensor_readings', 'by_sensor_readings')):
        for value in sorted(set(r[metric] for r in rows)):
            summary[key][value] = {}
            for policy in policies:
                selected = [r for r in rows if r['policy'] == policy and r[metric] == value]
                if selected:
                    summary[key][value][policy] = dict(correct=sum(r['correct'] for r in selected),
                        retained=sum(r['retained'] for r in selected), plausible_retained=sum(r['plausible_retained'] for r in selected),
                        endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])))
    prefix = 'sparse-replay' if args.replay_fixed else 'experiment022'
    folder = root / datetime.now().strftime(prefix + '-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    with (folder / 'paired.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
