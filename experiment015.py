"""Harder nonlinear discovery with unknown continuous physical parameters.

Compare the discrete Bayesian estimator with bounded nonlinear least squares
on the exact same active endpoint observations.
"""

import argparse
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


SEED = 20261227
LOW = np.array([.3, .3])
HIGH = np.array([.7, .6])
FIT_STRUCTURES = 24


def fit_parameters(expression, strength, initial, controls, observations, simulate_model=simulate):
    """Bounded damped Gauss-Newton fit using finite-difference Jacobians."""
    params = np.array(initial, dtype=float)

    def residual(values):
        return (np.clip(simulate_model(expression, strength, *values, controls), -6, 6) - observations).ravel()

    current = residual(params)
    damping = 1e-3
    for _ in range(20):
        jacobian = np.column_stack([(residual(params + offset) - residual(params - offset)) / .0002
                                    for offset in np.eye(2) * .0001])
        update = np.linalg.solve(jacobian.T @ jacobian + damping * np.eye(2), -jacobian.T @ current)
        candidate = np.clip(params + update, LOW, HIGH)
        proposed = residual(candidate)
        if np.dot(proposed, proposed) < np.dot(current, current):
            params, current = candidate, proposed
            damping = max(damping / 3, 1e-8)
            if np.linalg.norm(update) < 1e-6:
                break
        else:
            damping *= 5
    return (expression, strength, *params), float(current @ current)


def fit_candidates(models, history_predictions, controls, observations):
    # Coarse screening ranks every expression/sign combination using the same
    # observations. Refine the 24 distinct best structures continuously.
    scores = np.sum((np.clip(history_predictions, -6, 6) - observations) ** 2, axis=1)
    tested = set()
    fitted = []
    for index in np.argsort(scores):
        expression, strength, a, c = models[index]
        key = (expression, strength)
        if key in tested:
            continue
        tested.add(key)
        model, residual = fit_parameters(expression, strength, (a, c), controls, observations)
        fitted.append((model, residual))
        if len(tested) >= FIT_STRUCTURES:
            break
    return fitted


def fit_structure(models, history_predictions, controls, observations):
    return min(fit_candidates(models, history_predictions, controls, observations), key=lambda item: item[1])[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=int, default=12)
    parser.add_argument('--budget', type=int, default=24, choices=(12, 24))
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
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
    likelihood = sensor(predictions, bins)
    conditional = entropy(likelihood)
    prior = np.full(len(models), 1 / len(models))
    cache = {tuple(action): predictions[:, i] for i, action in enumerate(menu)}
    rows = []
    for world, truth in enumerate(truths):
        posterior = prior.copy()
        counts = {}
        controls, observations, fitted_predictions = [], [], []
        expected = simulate(*truth, endpoint_test)
        expected_term = truth[1] * expression_value(truth[0], state_values)
        for step in range(1, args.budget + 1):
            action = optimize_action('optimized_information', posterior, models, menu, likelihood, conditional, bins, simulate_model=simulate)
            key = tuple(action)
            outcome = observation(truth, action, 1000 + world, counts.get(key, 0), bins)
            counts[key] = counts.get(key, 0) + 1
            if key not in cache:
                cache[key] = np.array([simulate(*model, action[None, :])[0] for model in models])
            posterior = normalize(posterior * sensor(cache[key], bins)[:, outcome])
            controls.append(action)
            observations.append(bins[outcome])
            fitted_predictions.append(cache[key])
            if step not in (6, 12, 24):
                continue
            coarse = models[int(np.argmax(posterior))]
            refined = fit_structure(models, np.array(fitted_predictions).T, np.array(controls), np.array(observations))
            for name, model in (('discrete_bayes', coarse), ('nonlinear_least_squares', refined)):
                term = model[1] * expression_value(model[0], state_values)
                structure_rmse = float(np.sqrt(np.mean((term - expected_term) ** 2)))
                prediction_rmse = float(np.sqrt(np.mean((simulate(*model, endpoint_test) - expected) ** 2)))
                rows.append(dict(world=world, step=step, method=name, truth=repr(truth), recovered=repr(model),
                                 structure_correct=structure_rmse < 1e-8, structure_rmse=structure_rmse,
                                 endpoint_rmse=prediction_rmse, a_error=abs(model[2] - truth[2]), c_error=abs(model[3] - truth[3])))
    summary = dict(seed=SEED, worlds=args.worlds, budget=args.budget, candidate_models=len(models),
                   refined_structures=FIT_STRUCTURES, by_measurements={})
    for step in (6, 12, 24):
        if step > args.budget:
            continue
        summary['by_measurements'][step] = {}
        for method in ('discrete_bayes', 'nonlinear_least_squares'):
            selected = [r for r in rows if r['step'] == step and r['method'] == method]
            summary['by_measurements'][step][method] = dict(structure_correct=sum(r['structure_correct'] for r in selected),
                endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])),
                mean_a_error=float(np.mean([r['a_error'] for r in selected])),
                mean_c_error=float(np.mean([r['c_error'] for r in selected])))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment015-%Y%m%d-%H%M%S-%f')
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
