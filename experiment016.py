"""Continuous theory fitting inside an active discovery loop."""

import argparse
import ast
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment006 import entropy
from experiment008 import normalize
from experiment010 import expression_value, grammar, sensor
from experiment013 import optimize_action
from experiment014 import simulate, observation
from experiment015 import fit_candidates, LOW, HIGH


SEED = 20261228
POLICIES = ('two_stage', 'continuous_active')


def fit_particles(models, predictions, controls, observed, bins, menu):
    """Use recent continuously fitted structures and local parameter particles.

    Periodic refits retain a discrete fallback so early sparse fits cannot
    permanently eliminate hypotheses outside the fitted shortlist.
    """
    fitted = fit_candidates(models, np.array(predictions).T, np.array(controls), bins[np.array(observed)])
    particles = []
    scale = .08 / np.sqrt(len(controls))
    for model, _ in fitted:
        expression, strength, a, c = model
        for offset in ((0., 0.), (scale, 0.), (-scale, 0.), (0., scale), (0., -scale)):
            parameters = np.clip(np.array([a, c]) + offset, LOW, HIGH)
            particles.append((expression, strength, *parameters))
    particles = list(dict.fromkeys(particles))
    predicted = np.array([simulate(*model, np.array(controls)) for model in particles])
    likelihood = sensor(predicted, bins)
    log_weight = np.sum(np.log(likelihood[:, np.arange(len(observed)), observed]), axis=1)
    weights = normalize(np.exp(log_weight - log_weight.max()))
    menu_likelihood = sensor(np.array([simulate(*model, menu) for model in particles]), bins)
    return particles, weights, menu_likelihood, entropy(menu_likelihood)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=int, default=12)
    parser.add_argument('--budget', type=int, default=12, choices=(12, 24))
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--fresh', action='store_true', help='Exclude target expressions used in experiments 015 and 016.')
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    menu = rng.choice((-1.5, -.75, 0., .75, 1.5), size=(64, 6))
    design = rng.uniform(-1.3, 1.3, size=(12, 7))
    endpoint_test = rng.uniform(-1.3, 1.3, size=(32, 7))
    state_test = rng.uniform(-1.7, 1.7, size=(32, 3))
    state_values = dict(zip(('x', 'h', 'u'), state_test.T))
    bins = np.linspace(-6, 6, 121)
    shallow = set(grammar(4))
    all_expressions = grammar(5)
    expressions = [expr for expr in all_expressions if expr not in shallow
                   and any(op in repr(expr) for op in ('sin', 'tanh'))
                   and any(op in repr(expr) for op in ("'+'", "'*'"))
                   and sum(f"'{name}'" in repr(expr) for name in ('x', 'h', 'u')) >= 2]
    if args.fresh:
        previous = set()
        for name in ('experiment015-20261218-171803-287071', 'experiment016-20261218-172047-272439'):
            path = Path(__file__).parent / 'results' / name / 'paired.csv'
            with path.open(newline='') as handle:
                previous.update(ast.literal_eval(row['truth'])[0] for row in csv.DictReader(handle))
        expressions = [expression for expression in expressions if expression not in previous]
    truths = [(expressions[i], float(rng.choice((-.35, .35))), float(rng.uniform(.34, .66)), float(rng.uniform(.33, .57)))
              for i in rng.choice(len(expressions), args.worlds, replace=False)]
    seen = set()
    models, predictions = [], []
    for model in itertools.product(all_expressions, (-.35, .35), (.3, .7), (.3, .6)):
        values = simulate(*model, menu)
        signature = np.round(np.concatenate([values, simulate(*model, design)]), 9).tobytes()
        if signature in seen:
            continue
        seen.add(signature)
        models.append(model)
        predictions.append(values)
    predictions = np.array(predictions)
    menu_likelihood = sensor(predictions, bins)
    menu_entropy = entropy(menu_likelihood)
    prior = np.full(len(models), 1 / len(models))
    cache = {tuple(action): predictions[:, i] for i, action in enumerate(menu)}
    rows = []
    for world, truth in enumerate(truths):
        expected = simulate(*truth, endpoint_test)
        expected_term = truth[1] * expression_value(truth[0], state_values)
        for policy in POLICIES:
            posterior = prior.copy()
            counts = {}
            controls, observed, history_predictions = [], [], []
            particle_data = None
            for step in range(1, args.budget + 1):
                if policy == 'continuous_active' and len(controls) >= 3 and len(controls) % 3 == 0:
                    particle_data = fit_particles(models, history_predictions, controls, observed, bins, menu)
                if particle_data is None:
                    action = optimize_action('optimized_information', posterior, models, menu, menu_likelihood, menu_entropy, bins, simulate_model=simulate)
                else:
                    particles, weights, fitted_likelihood, fitted_entropy = particle_data
                    # Keep 25% of acquisition mass on the globally enumerated
                    # discrete library and 75% on continuously refined models.
                    significant = np.flatnonzero(posterior > 1e-8)
                    mixed_models = [models[i] for i in significant] + particles
                    mixed_weights = np.concatenate([.25 * normalize(posterior[significant]), .75 * weights])
                    mixed_likelihood = np.concatenate([menu_likelihood[significant], fitted_likelihood])
                    mixed_entropy = np.concatenate([menu_entropy[significant], fitted_entropy])
                    action = optimize_action('optimized_information', mixed_weights, mixed_models, menu,
                                             mixed_likelihood, mixed_entropy, bins, simulate_model=simulate)
                key = tuple(action)
                outcome = observation(truth, action, 2000 + world, counts.get(key, 0), bins)
                counts[key] = counts.get(key, 0) + 1
                if key not in cache:
                    cache[key] = np.array([simulate(*model, action[None, :])[0] for model in models])
                posterior = normalize(posterior * sensor(cache[key], bins)[:, outcome])
                if particle_data is not None:
                    particles, weights, fitted_likelihood, fitted_entropy = particle_data
                    particle_prediction = np.array([simulate(*model, action[None, :])[0] for model in particles])
                    weights = normalize(weights * sensor(particle_prediction, bins)[:, outcome])
                    particle_data = particles, weights, fitted_likelihood, fitted_entropy
                controls.append(action)
                observed.append(outcome)
                history_predictions.append(cache[key])
                if step not in (6, 12, 24):
                    continue
                # Both policies receive identical final parameter-refinement
                # code, so the comparison isolates the intervention strategy.
                fitted = sorted(fit_candidates(models, np.array(history_predictions).T, np.array(controls), bins[np.array(observed)]), key=lambda item: item[1])
                recovered = fitted[0][0]
                correct_ranks = [rank for rank, (model, _) in enumerate(fitted, start=1)
                                 if np.max(np.abs(model[1] * expression_value(model[0], state_values) - expected_term)) < 1e-8]
                term = recovered[1] * expression_value(recovered[0], state_values)
                structure_rmse = float(np.sqrt(np.mean((term - expected_term) ** 2)))
                endpoint_rmse = float(np.sqrt(np.mean((simulate(*recovered, endpoint_test) - expected) ** 2)))
                rows.append(dict(world=world, step=step, policy=policy, truth=repr(truth), recovered=repr(recovered),
                                 structure_correct=structure_rmse < 1e-8, endpoint_rmse=endpoint_rmse,
                                 a_error=abs(recovered[2] - truth[2]), c_error=abs(recovered[3] - truth[3]),
                                 shortlist_contains_truth=bool(correct_ranks), correct_rank=min(correct_ranks) if correct_ranks else None,
                                 interventions=json.dumps([action.tolist() for action in controls]),
                                 observations=json.dumps([float(bins[value]) for value in observed])))
        print(f'World {world + 1}/{args.worlds} complete', flush=True)
    summary = dict(seed=args.seed, fresh=args.fresh, worlds=args.worlds, budget=args.budget, candidate_models=len(models), by_measurements={})
    for step in (6, 12, 24):
        if step > args.budget:
            continue
        summary['by_measurements'][step] = {}
        for policy in POLICIES:
            selected = [r for r in rows if r['step'] == step and r['policy'] == policy]
            summary['by_measurements'][step][policy] = dict(structure_correct=sum(r['structure_correct'] for r in selected),
                shortlist_contains_truth=sum(r['shortlist_contains_truth'] for r in selected),
                endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])),
                mean_a_error=float(np.mean([r['a_error'] for r in selected])),
                mean_c_error=float(np.mean([r['c_error'] for r in selected])))
    prefix = 'experiment017' if args.fresh else 'experiment016'
    folder = Path(__file__).parent / 'results' / datetime.now().strftime(prefix + '-%Y%m%d-%H%M%S-%f')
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
