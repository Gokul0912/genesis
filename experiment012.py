"""Repeated endpoint measurements for discriminating near-equivalent laws."""

import argparse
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


SEED = 20261224
WORLDS = 48
BUDGET = 24
CONFIDENCE = .95
POLICIES = ('information_gain', 'focused_repeat')


def choose(policy, posterior, likelihood, conditional, available):
    # Restrict acquisition computations to significant posterior mass only.
    # Bayesian updates still retain the full library for both methods.
    important = posterior > 1e-8
    top = np.argsort(-posterior)[:2]
    if policy == 'focused_repeat' and posterior[top].sum() >= .8:
        return select_action(normalize(posterior[top]), likelihood[top], conditional[top], available), 'top_two'
    return select_action(normalize(posterior[important]), likelihood[important], conditional[important], available), 'full'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--budget', type=int, default=BUDGET)
    args = parser.parse_args()
    if args.budget < BUDGET:
        parser.error(f'budget must be at least {BUDGET}')
    budget = args.budget
    rng = np.random.default_rng(SEED)
    extra_rng = np.random.default_rng(SEED + 1)
    action_rng = np.random.default_rng(20261223)
    actions = np.array(list(dict.fromkeys(tuple(row) for row in action_rng.choice((-1.5, -.75, 0., .75, 1.5), size=(100, 6)))))
    design = action_rng.uniform(-1.3, 1.3, size=(16, 7))
    evaluation = rng.uniform(-1.3, 1.3, size=(32, 7))
    state_evaluation = rng.uniform(-1.7, 1.7, size=(32, 3))
    bins = np.linspace(-6, 6, 121)

    seen = set()
    models, predictions = [], []
    for model in ((expr, strength) for expr in grammar(5) for strength in (-.35, .35)):
        action_values = simulate(*model, actions)
        signature = np.round(np.concatenate([action_values, simulate(*model, design)]), 9).tobytes()
        if signature in seen:
            continue
        seen.add(signature)
        models.append(model)
        predictions.append(action_values)
    likelihood = sensor(np.array(predictions), bins)
    conditional = entropy(likelihood)
    prior = np.full(len(models), 1 / len(models))
    endpoint_test = np.array([simulate(*model, evaluation) for model in models])
    state_test = np.array([simulate(*model, state_evaluation, True) for model in models])

    previous = set()
    for name in ('experiment010-20261218-163708-481365', 'experiment011-20261218-164224-055311'):
        old = Path(__file__).parent / 'results' / name / 'paired.csv'
        with old.open(newline='') as handle:
            previous.update(ast.literal_eval(row['target']) for row in csv.DictReader(handle))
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
        # Independent noisy repetitions; each policy sees the same observation
        # on the same action and repetition number, including repeated actions.
        outcomes = np.array([rng.choice(len(bins), size=BUDGET, p=p) for p in law])
        if budget > BUDGET:
            extra = np.array([extra_rng.choice(len(bins), size=budget - BUDGET, p=p) for p in law])
            outcomes = np.concatenate([outcomes, extra], axis=1)
        expected_endpoint = simulate(*truth, evaluation)
        expected_state = simulate(*truth, state_evaluation, True)
        for policy in POLICIES:
            posterior = prior.copy()
            counts = np.zeros(len(actions), dtype=int)
            available = np.ones(len(actions), dtype=bool)
            stopped = False
            measurements = 0
            action = None
            route = None
            repeats = 0
            for step in range(1, budget + 1):
                if not stopped:
                    action, route = choose(policy, posterior, likelihood, conditional, available)
                    observed = outcomes[action, counts[action]]
                    repeats += int(counts[action] > 0)
                    counts[action] += 1
                    measurements += 1
                    posterior = normalize(posterior * likelihood[:, action, observed])
                    stopped = posterior.max() >= CONFIDENCE
                recovered = int(np.argmax(posterior))
                endpoint_rmse = float(np.sqrt(np.mean((endpoint_test[recovered] - expected_endpoint) ** 2)))
                state_rmse = float(np.sqrt(np.mean((state_test[recovered] - expected_state) ** 2)))
                rows.append(dict(world=world, policy=policy, step=step, target=repr(truth),
                                 recovered=repr(models[recovered]), correct=endpoint_rmse < 1e-8 and state_rmse < 1e-8,
                                 endpoint_rmse=endpoint_rmse, state_rmse=state_rmse, measurements=measurements,
                                 repeats=repeats, confidence=float(posterior.max()), stopped=bool(stopped), route=route))

    summary = dict(seed=SEED, worlds=WORLDS, budget=budget, confidence=CONFIDENCE,
                   function_candidates=len(models), actions=len(actions), by_budget={}, first_reaches_90_percent={})
    for policy in POLICIES:
        summary['first_reaches_90_percent'][policy] = None
        for step in range(1, budget + 1):
            selected = [r for r in rows if r['policy'] == policy and r['step'] == step]
            if sum(r['correct'] for r in selected) >= int(np.ceil(.9 * WORLDS)):
                summary['first_reaches_90_percent'][policy] = dict(budget=step,
                    mean_measurements=float(np.mean([r['measurements'] for r in selected])))
                break
    for step in sorted(set((3, 6, 9, 12, 18, 24, *range(30, budget + 1, 6), budget))):
        summary['by_budget'][step] = {}
        for policy in POLICIES:
            selected = [r for r in rows if r['policy'] == policy and r['step'] == step]
            summary['by_budget'][step][policy] = dict(correct=sum(r['correct'] for r in selected),
                endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])),
                state_rmse=float(np.mean([r['state_rmse'] for r in selected])),
                mean_measurements=float(np.mean([r['measurements'] for r in selected])),
                mean_repeats=float(np.mean([r['repeats'] for r in selected])),
                stopped=sum(r['stopped'] for r in selected),
                wrong_when_stopped=sum(r['stopped'] and not r['correct'] for r in selected))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment012-%Y%m%d-%H%M%S-%f')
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
