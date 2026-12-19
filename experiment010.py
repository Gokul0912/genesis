"""Compositional law synthesis with direct state-setting interventions."""

import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment006 import entropy
from experiment008 import normalize, select_action


SEED = 20261222
BUDGET = 6
SIGMA = .08
VARIABLES = ('x', 'h', 'u')
UNARY = ('sin', 'tanh')
BINARY = ('+', '*')


def expression_value(expression, values):
    if isinstance(expression, str):
        return values[expression]
    op, left, *right = expression
    a = expression_value(left, values)
    if op == 'sin':
        return np.sin(a)
    if op == 'tanh':
        return np.tanh(a)
    b = expression_value(right[0], values)
    return a + b if op == '+' else a * b


def combine(op, a, b):
    return op, *sorted((a, b), key=repr)


def grammar(max_cost):
    """Generate expression trees from primitive operators, without templates."""
    levels = {1: list(VARIABLES)}
    for cost in range(2, max_cost + 1):
        expressions = {(op, child) for op in UNARY for child in levels[cost - 1]}
        for left_cost in range(1, cost - 1):
            right_cost = cost - left_cost - 1
            expressions.update(combine(op, a, b) for op in BINARY
                               for a in levels[left_cost] for b in levels[right_cost])
        levels[cost] = sorted(expressions, key=repr)
    return [expression for level in levels.values() for expression in level]


def simulate(expression, strength, controls, state_setting=False):
    if state_setting:
        x, h, u = controls.T
        extra = expression_value(expression, dict(x=x, h=h, u=u))
        return .5 * x + .7 * h + strength * extra
    x = np.zeros(len(controls))
    h = np.zeros_like(x)
    for u in controls.T:
        extra = expression_value(expression, dict(x=x, h=h, u=u))
        x, h = .5 * x + .7 * h + strength * extra, .4 * h + u
    return x


def sensor(predictions, bins):
    centers = np.clip(predictions, bins[0], bins[-1])
    probability = np.maximum(np.exp(-.5 * ((centers[..., None] - bins) / SIGMA) ** 2), 1e-300)
    return probability / probability.sum(axis=-1, keepdims=True)


def main():
    rng = np.random.default_rng(SEED)
    shallow = list(VARIABLES) + [(op, v) for op in UNARY for v in VARIABLES]
    shallow += [combine(op, a, b) for op in BINARY for a, b in itertools.combinations_with_replacement(VARIABLES, 2)]
    composed = grammar(5)
    # Fixed known dynamics isolate the missing constitutive law. The evaluator
    # chooses target compositions independently from the search routine.
    shallow_truths = rng.choice(len(shallow), 12, replace=False)
    nested = [(op, combine(binary, a, b)) for op in UNARY for binary in BINARY
              for a, b in itertools.combinations_with_replacement(VARIABLES, 2)]
    nested += [(outer, (inner, combine(binary, a, b))) for outer in UNARY for inner in UNARY
               for binary in BINARY for a, b in itertools.combinations_with_replacement(VARIABLES, 2)]
    chosen = rng.choice(len(nested), 12, replace=False)
    truths = [('shallow', shallow[i], float(rng.choice((-.35, .35)))) for i in shallow_truths]
    truths += [('composed', nested[i], float(rng.choice((-.35, .35)))) for i in chosen]
    endpoint_actions = np.array(list(itertools.product((-1., 0., 1.), repeat=4)))
    state_actions = np.array(list(itertools.product((-1.5, -.5, .5, 1.5), repeat=3)))
    state_test = rng.uniform(-1.8, 1.8, size=(32, 3))
    endpoint_test = rng.uniform(-1.2, 1.2, size=(32, 5))
    bins = np.linspace(-6, 6, 121)

    policies = ('shallow_active', 'composed_random', 'composed_endpoint', 'composed_state')
    setups = {}
    for policy in policies:
        state_setting = policy != 'composed_endpoint'
        actions = state_actions if state_setting else endpoint_actions
        expressions = shallow if policy == 'shallow_active' else composed
        models = [(expression, strength) for expression in expressions for strength in (-.35, .35)]
        predicted = np.array([simulate(*model, actions, state_setting) for model in models])
        likelihood = sensor(predicted, bins)
        setups[policy] = (models, actions, state_setting, likelihood, entropy(likelihood))

    rows = []
    for world, (group, expression, strength) in enumerate(truths):
        # Couple sensor noise across methods that use the same intervention space.
        outcomes = {}
        for mode, actions in ((False, endpoint_actions), (True, state_actions)):
            law = sensor(simulate(expression, strength, actions, mode), bins)
            outcomes[mode] = np.array([rng.choice(len(bins), p=distribution) for distribution in law])
        truth_state = simulate(expression, strength, state_test, True)
        truth_endpoint = simulate(expression, strength, endpoint_test, False)
        for policy in policies:
            models, actions, mode, likelihood, conditional = setups[policy]
            posterior = np.full(len(models), 1 / len(models))
            available = np.ones(len(actions), dtype=bool)
            random_order = rng.permutation(len(actions))
            for _ in range(BUDGET):
                if policy == 'composed_random':
                    action = next(i for i in random_order if available[i])
                else:
                    action = select_action(posterior, likelihood, conditional, available)
                available[action] = False
                posterior = normalize(posterior * likelihood[:, action, outcomes[mode][action]])
            recovered = models[int(np.argmax(posterior))]
            state_pred = simulate(*recovered, state_test, True)
            endpoint_pred = simulate(*recovered, endpoint_test, False)
            state_rmse = float(np.sqrt(np.mean((state_pred - truth_state) ** 2)))
            endpoint_rmse = float(np.sqrt(np.mean((endpoint_pred - truth_endpoint) ** 2)))
            rows.append(dict(world=world, group=group, policy=policy, target=repr((expression, strength)),
                             recovered=repr(recovered), correct=state_rmse < 1e-8 and endpoint_rmse < 1e-8,
                             state_rmse=state_rmse, endpoint_rmse=endpoint_rmse))

    summary = dict(seed=SEED, budget=BUDGET, shallow_expressions=len(shallow), generated_expressions=len(composed),
                   endpoint_actions=len(endpoint_actions), state_actions=len(state_actions))
    for group in ('shallow', 'composed'):
        summary[group] = {}
        for policy in policies:
            selected = [r for r in rows if r['group'] == group and r['policy'] == policy]
            summary[group][policy] = dict(worlds=len(selected), correct=sum(bool(r['correct']) for r in selected),
                                          mean_state_rmse=float(np.mean([r['state_rmse'] for r in selected])),
                                          mean_endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment010-%Y%m%d-%H%M%S-%f')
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
