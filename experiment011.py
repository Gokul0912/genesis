"""Endpoint-only discovery: entropy versus decision-focused experiment design."""

import ast
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment006 import entropy
from experiment008 import normalize, select_action
from experiment010 import VARIABLES, UNARY, BINARY, combine, grammar, simulate, sensor


SEED = 20261223
WORLDS = 48
BUDGET = 12
POLICIES = ('information_gain', 'decision_gain')


def decision_action(posterior, likelihood, conditional, available):
    # Expected probability of choosing the correct function after observing a
    # new endpoint. Function-equivalent syntax has already been consolidated.
    # Break ties with standard information gain.
    joint = posterior[:, None, None] * likelihood
    accuracy = joint.max(axis=0).sum(axis=1)
    accuracy[~available] = -np.inf
    best = np.max(accuracy)
    tied = available & (accuracy >= best - 1e-12)
    return select_action(posterior, likelihood, conditional, tied)


def main():
    rng = np.random.default_rng(SEED)
    candidates = [(expr, strength) for expr in grammar(5) for strength in (-.35, .35)]
    # All experiments begin from the default zero state. Only the known input
    # sequence is controlled, and only the final observed coordinate is read.
    actions = np.array(list(dict.fromkeys(tuple(row) for row in rng.choice((-1.5, -.75, 0., .75, 1.5), size=(100, 6)))))
    design = rng.uniform(-1.3, 1.3, size=(16, 7))
    evaluation = rng.uniform(-1.3, 1.3, size=(32, 7))
    state_evaluation = rng.uniform(-1.7, 1.7, size=(32, 3))
    bins = np.linspace(-6, 6, 121)

    # Consolidate grammar aliases using only admissible design simulations.
    seen = set()
    models, predictions = [], []
    for model in candidates:
        action_values = simulate(*model, actions)
        design_values = simulate(*model, design)
        signature = np.round(np.concatenate([action_values, design_values]), 9).tobytes()
        if signature in seen:
            continue
        seen.add(signature)
        models.append(model)
        predictions.append(action_values)
    predictions = np.array(predictions)
    likelihood = sensor(predictions, bins)
    conditional = entropy(likelihood)
    prior = np.full(len(models), 1 / len(models))
    endpoint_test = np.array([simulate(*model, evaluation) for model in models])
    state_test = np.array([simulate(*model, state_evaluation, True) for model in models])

    # Exclude exact target syntax used in Experiment 010 and sample fresh nested
    # expressions with different signs and compositions using a fixed seed.
    old = Path(__file__).parent / 'results' / 'experiment010-20261218-163708-481365' / 'paired.csv'
    with old.open(newline='') as handle:
        previous = {ast.literal_eval(row['target']) for row in csv.DictReader(handle)}
    nested = [(op, combine(binary, a, b)) for op in UNARY for binary in BINARY
              for a, b in itertools.combinations_with_replacement(VARIABLES, 2)]
    nested += [(outer, (inner, combine(binary, a, b))) for outer in UNARY for inner in UNARY
               for binary in BINARY for a, b in itertools.combinations_with_replacement(VARIABLES, 2)]
    pool = [(expr, strength) for expr in nested for strength in (-.35, .35) if (expr, strength) not in previous]
    indices = rng.choice(len(pool), WORLDS, replace=False)
    rows = []
    for world, index in enumerate(indices):
        truth = pool[index]
        law = sensor(simulate(*truth, actions), bins)
        outcomes = np.array([rng.choice(len(bins), p=probabilities) for probabilities in law])
        expected_endpoint = simulate(*truth, evaluation)
        expected_state = simulate(*truth, state_evaluation, True)
        for policy in POLICIES:
            posterior = prior.copy()
            available = np.ones(len(actions), dtype=bool)
            for step in range(1, BUDGET + 1):
                if policy == 'decision_gain':
                    action = decision_action(posterior, likelihood, conditional, available)
                else:
                    action = select_action(posterior, likelihood, conditional, available)
                available[action] = False
                observed = outcomes[action]
                posterior = normalize(posterior * likelihood[:, action, observed])
                recovered = int(np.argmax(posterior))
                endpoint_rmse = float(np.sqrt(np.mean((endpoint_test[recovered] - expected_endpoint) ** 2)))
                state_rmse = float(np.sqrt(np.mean((state_test[recovered] - expected_state) ** 2)))
                rows.append(dict(world=world, policy=policy, step=step, target=repr(truth),
                                 recovered=repr(models[recovered]), correct=endpoint_rmse < 1e-8 and state_rmse < 1e-8,
                                 endpoint_rmse=endpoint_rmse, state_rmse=state_rmse,
                                 action=json.dumps(actions[action].tolist()), observation=float(bins[observed])))
    summary = dict(seed=SEED, worlds=WORLDS, budget=BUDGET, raw_candidates=len(candidates),
                   function_candidates=len(models), actions=len(actions), by_step={})
    for step in range(1, BUDGET + 1):
        summary['by_step'][step] = {}
        for policy in POLICIES:
            selected = [r for r in rows if r['policy'] == policy and r['step'] == step]
            summary['by_step'][step][policy] = dict(correct=sum(r['correct'] for r in selected),
                                                    endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])),
                                                    state_rmse=float(np.mean([r['state_rmse'] for r in selected])))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment011-%Y%m%d-%H%M%S-%f')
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
