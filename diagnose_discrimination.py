"""Profile competing laws on saved failures; simulation only, no new observations."""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from diagnose_shortlist import GRID, parse_model, evaluate_grid
from experiment010 import SIGMA
from experiment014 import simulate
from experiment015 import fit_parameters


SOURCE = 'experiment018-20261218-173607-199502'
SEED = 20261231


def fit_from_grid(structure, controls, observed):
    predictions = evaluate_grid(*structure, controls[None, :, :])[0]
    residuals = np.sum((np.clip(predictions, -6, 6) - observed) ** 2, axis=1)
    return fit_parameters(*structure, GRID[int(np.argmin(residuals))], controls, observed)


def predictions_and_jacobian(model, controls):
    expression, strength, a, c = model
    parameters = np.array([a, c])

    def predict(p):
        return np.clip(simulate(expression, strength, *p, controls), -6, 6)

    prediction = predict(parameters)
    jacobian = np.column_stack([(predict(parameters + offset) - predict(parameters - offset)) / .0002
                                for offset in np.eye(2) * .0001])
    return prediction, jacobian


def discrimination_scores(a, b, history, candidates):
    """Local profile score accounts for nuisance-parameter compensation."""
    _, history_a = predictions_and_jacobian(a, history)
    _, history_b = predictions_and_jacobian(b, history)
    values_a, future_a = predictions_and_jacobian(a, candidates)
    values_b, future_b = predictions_and_jacobian(b, candidates)
    # Small regularizer avoids divergent leverage if a parameter is locally
    # unidentifiable. This is a local approximation, checked with exact refits.
    inverse_a = np.linalg.inv(history_a.T @ history_a + 1e-8 * np.eye(2))
    inverse_b = np.linalg.inv(history_b.T @ history_b + 1e-8 * np.eye(2))
    leverage_a = np.einsum('ni,ij,nj->n', future_a, inverse_a, future_a)
    leverage_b = np.einsum('ni,ij,nj->n', future_b, inverse_b, future_b)
    nominal = ((values_a - values_b) / SIGMA) ** 2
    robust = nominal / (1 + np.maximum(leverage_a, leverage_b))
    return nominal, robust


def profile_gain_batch(a, b, history, observed, future):
    """Exact alternative refits after hypothetical, noiseless future readings.

    Returns the smaller of the two directional increases in residual error,
    expressed in sensor-variance units. Nothing here observes a true world.
    """
    expanded = np.vstack([history, future])
    gains = []
    for generator, alternative in ((a, b), (b, a)):
        values = np.clip(simulate(*generator, future), -6, 6)
        hypothetical = np.concatenate([observed, values])
        _, old_residual = fit_parameters(*alternative[:2], alternative[2:], history, observed)
        _, new_residual = fit_parameters(*alternative[:2], alternative[2:], expanded, hypothetical)
        gains.append(max(0., (new_residual - old_residual) / SIGMA ** 2))
    return min(gains)


def profile_gain(a, b, history, observed, action, repeats):
    return profile_gain_batch(a, b, history, observed, np.repeat(action[None, :], repeats, axis=0))


def design_batch(a, b, history, candidates, count):
    """Greedy diversity: maximize discrepancy that survives joint refitting.

    Maintain the local least-squares information matrices for both possible
    truths. This favors new input directions when reusing the same direction
    would let nuisance parameters compensate for all measurements.
    """
    _, old_a = predictions_and_jacobian(a, history)
    _, old_b = predictions_and_jacobian(b, history)
    value_a, jacobian_a = predictions_and_jacobian(a, candidates)
    value_b, jacobian_b = predictions_and_jacobian(b, candidates)
    matrices = [old_a.T @ old_a + 1e-8 * np.eye(2), old_b.T @ old_b + 1e-8 * np.eye(2)]
    jacobians = (jacobian_a, jacobian_b)
    differences = (value_b - value_a, value_a - value_b)
    gradients = [np.zeros(2), np.zeros(2)]
    totals = np.zeros(2)
    chosen = []
    for _ in range(count):
        gains = []
        for matrix, gradient, jacobian, difference in zip(matrices, gradients, jacobians, differences):
            inverse = np.linalg.inv(matrix)
            adjusted = difference - jacobian @ (inverse @ gradient)
            leverage = np.einsum('ni,ij,nj->n', jacobian, inverse, jacobian)
            gains.append(adjusted ** 2 / (1 + leverage))
        index = int(np.argmax(np.minimum(totals[0] + gains[0], totals[1] + gains[1])))
        chosen.append(candidates[index])
        for direction in range(2):
            j = jacobians[direction][index]
            matrices[direction] += np.outer(j, j)
            gradients[direction] += j * differences[direction][index]
            totals[direction] += gains[direction][index]
    return np.array(chosen)


def design_multi_batch(models, weights, history, candidates, count):
    """Joint profile discrimination of every plausible pair of structures.

    Score the diminishing return of pairwise separation after each proposed
    measurement. Each directional profile allows its own nuisance refit.
    """
    pairs = np.array([(i, j) for i in range(len(models)) for j in range(i + 1, len(models))])
    old = np.array([predictions_and_jacobian(model, history)[1] for model in models])
    future = [predictions_and_jacobian(model, candidates) for model in models]
    predictions = np.array([item[0] for item in future])
    jacobian = np.array([item[1] for item in future])
    jacobians = jacobian[pairs]
    matrices = np.einsum('pdoi,pdoj->pdij', old[pairs], old[pairs]) + 1e-8 * np.eye(2)
    difference = predictions[pairs[:, 1]] - predictions[pairs[:, 0]]
    differences = np.stack((difference, -difference), axis=1)
    pair_weights = weights[pairs[:, 0]] * weights[pairs[:, 1]]
    pair_weights /= pair_weights.sum()
    gradients = np.zeros((len(pairs), 2, 2))
    totals = np.zeros((len(pairs), 2))
    chosen = []
    for _ in range(count):
        inverse = np.linalg.inv(matrices)
        adjusted = differences - np.einsum('pdni,pdij,pdj->pdn', jacobians, inverse, gradients)
        leverage = np.einsum('pdni,pdij,pdnj->pdn', jacobians, inverse, jacobians)
        gains = adjusted ** 2 / (1 + leverage)
        projected = np.min(totals[:, :, None] + gains, axis=1)
        utility = pair_weights @ np.log1p(projected / SIGMA ** 2)
        index = int(np.argmax(utility))
        chosen.append(candidates[index])
        selected = jacobians[:, :, index]
        matrices += np.einsum('pdi,pdj->pdij', selected, selected)
        gradients += selected * differences[:, :, index, None]
        totals += gains[:, :, index]
    return np.array(chosen)


def optimize(a, b, history, menu, use_robust):
    scores = discrimination_scores(a, b, history, menu)[int(use_robust)]
    action = menu[int(np.argmax(scores))].copy()
    for delta in (.375, .1875):
        neighbors = [action.copy()]
        for coordinate in range(len(action)):
            for direction in (-1, 1):
                candidate = action.copy()
                candidate[coordinate] = np.clip(candidate[coordinate] + direction * delta, -1.5, 1.5)
                neighbors.append(candidate)
        neighbors = np.array(neighbors)
        scores = discrimination_scores(a, b, history, neighbors)[int(use_robust)]
        action = neighbors[int(np.argmax(scores))].copy()
    return action


def main():
    root = Path(__file__).parent / 'results'
    with (root / SOURCE / 'paired.csv').open(newline='') as handle:
        failures = [row for row in csv.DictReader(handle) if row['step'] == '18' and row['correct'] == 'False']
    rng = np.random.default_rng(SEED)
    menu = rng.uniform(-1.5, 1.5, size=(2000, 6))
    rows = []
    for failure in failures:
        history = np.array(json.loads(failure['interventions']))
        observed = np.array(json.loads(failure['observations']))
        truth = parse_model(failure['truth'])
        wrong = parse_model(failure['recovered'])
        a, truth_residual = fit_from_grid(truth[:2], history, observed)
        b, wrong_residual = fit_from_grid(wrong[:2], history, observed)
        # The truth is used ONLY to diagnose a previously known failure. A
        # deployed policy would choose two plausible fitted structures instead.
        candidates = np.vstack([menu, history])
        nominal_action = optimize(a, b, history, candidates, False)
        robust_action = optimize(a, b, history, candidates, True)
        for method, action in (('nominal', nominal_action), ('profile', robust_action)):
            nominal, robust = discrimination_scores(a, b, history, action[None, :])
            rows.append(dict(world=int(failure['world']), policy=failure['policy'], method=method,
                             truth=repr(truth[:2]), wrong=repr(wrong[:2]),
                             truth_residual=truth_residual, wrong_residual=wrong_residual,
                             action=json.dumps(action.tolist()), nominal_gap_sigma=float(np.sqrt(nominal[0])),
                             profile_gap_sigma=float(np.sqrt(robust[0])),
                             exact_profile_gain_1=profile_gain(a, b, history, observed, action, 1),
                             exact_profile_gain_4=profile_gain(a, b, history, observed, action, 4),
                             exact_profile_gain_8=profile_gain(a, b, history, observed, action, 8),
                             exact_profile_gain_16=profile_gain(a, b, history, observed, action, 16),
                             exact_profile_gain_32=profile_gain(a, b, history, observed, action, 32)))
        batch = design_batch(a, b, history, np.vstack([candidates, nominal_action, robust_action]), 32)
        nominal, robust = discrimination_scores(a, b, history, batch[:1])
        rows.append(dict(world=int(failure['world']), policy=failure['policy'], method='diverse_profile_batch',
                         truth=repr(truth[:2]), wrong=repr(wrong[:2]), truth_residual=truth_residual,
                         wrong_residual=wrong_residual, action=json.dumps(batch.tolist()),
                         nominal_gap_sigma=float(np.sqrt(nominal[0])), profile_gap_sigma=float(np.sqrt(robust[0])),
                         exact_profile_gain_1=profile_gain_batch(a, b, history, observed, batch[:1]),
                         exact_profile_gain_4=profile_gain_batch(a, b, history, observed, batch[:4]),
                         exact_profile_gain_8=profile_gain_batch(a, b, history, observed, batch[:8]),
                         exact_profile_gain_16=profile_gain_batch(a, b, history, observed, batch[:16]),
                         exact_profile_gain_32=profile_gain_batch(a, b, history, observed, batch)))
    summary = dict(source=SOURCE, failure_histories=len(failures), new_measurements=0,
                   methods={})
    for method in ('nominal', 'profile', 'diverse_profile_batch'):
        selected = [r for r in rows if r['method'] == method]
        summary['methods'][method] = dict(mean_nominal_gap_sigma=float(np.mean([r['nominal_gap_sigma'] for r in selected])),
            mean_profile_gap_sigma=float(np.mean([r['profile_gap_sigma'] for r in selected])),
            **{f'mean_exact_profile_gain_{n}': float(np.mean([r[f'exact_profile_gain_{n}'] for r in selected])) for n in (1, 4, 8, 16, 32)},
            **{f'histories_gain_at_least_9_after_{n}': sum(r[f'exact_profile_gain_{n}'] >= 9 for r in selected) for n in (1, 4, 8, 16, 32)})
    folder = root / datetime.now().strftime('discrimination-diagnostic-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    with (folder / 'per_failure.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
