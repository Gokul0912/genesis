"""Transfer experimental designs across worlds with unknown dynamical parameters."""

import argparse
import csv
import hashlib
import itertools
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment006 import entropy
from experiment008 import normalize
from experiment010 import expression_value, grammar, sensor
from experiment013 import optimize_action


SEED = 20261226
SOURCE_WORLDS = 8
SOURCE_BUDGET = 12
LIBRARY_SIZE = 32


def simulate(expression, strength, a, c, controls, state_setting=False):
    if state_setting:
        x, h, u = controls.T
        return a * x + .7 * h + strength * expression_value(expression, dict(x=x, h=h, u=u))
    x = np.zeros(len(controls))
    h = np.zeros_like(x)
    for u in controls.T:
        extra = expression_value(expression, dict(x=x, h=h, u=u))
        x, h = a * x + .7 * h + strength * extra, c * h + u
    return x


def observation(truth, action, world, repetition, bins):
    key = repr((SEED, world, tuple(float(x) for x in action), repetition)).encode()
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'little')
    law = sensor(simulate(*truth, action[None, :]), bins)[0]
    return int(np.random.default_rng(seed).choice(len(bins), p=law))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=int, default=24)
    parser.add_argument('--budget', type=int, default=24)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    menu = rng.choice((-1.5, -.75, 0., .75, 1.5), size=(100, 6))
    design = rng.uniform(-1.3, 1.3, size=(16, 7))
    evaluation = rng.uniform(-1.3, 1.3, size=(32, 7))
    state_evaluation = rng.uniform(-1.7, 1.7, size=(32, 3))
    bins = np.linspace(-6, 6, 121)
    seen = set()
    models = []
    for model in itertools.product(grammar(4), (-.35, .35), (.3, .7), (.3, .6)):
        signature = np.round(np.concatenate([simulate(*model, menu), simulate(*model, design)]), 9).tobytes()
        if signature in seen:
            continue
        seen.add(signature)
        models.append(model)
    prior = np.full(len(models), 1 / len(models))
    endpoint_test = np.array([simulate(*model, evaluation) for model in models])
    state_test = np.array([simulate(*model, state_evaluation, True) for model in models])
    pool = [model for model in models if any(op in repr(model[0]) for op in ('sin', 'tanh'))
            and any(op in repr(model[0]) for op in ("'+'", "'*'"))
            and sum(f"'{name}'" in repr(model[0]) for name in ('x', 'h', 'u')) >= 2]
    # Source and target worlds use disjoint expression syntax, and target
    # physical parameters are hidden and may differ from source parameters.
    expression_pool = sorted({model[0] for model in pool}, key=repr)
    source_expressions = {expression_pool[i] for i in rng.choice(len(expression_pool), SOURCE_WORLDS, replace=False)}
    sources = [pool[i] for i in rng.permutation(len(pool)) if pool[i][0] in source_expressions]
    sources = [next(model for model in sources if model[0] == expr) for expr in sorted(source_expressions, key=repr)]
    target_pool = [model for model in pool if model[0] not in source_expressions]
    truths = [target_pool[i] for i in rng.choice(len(target_pool), args.worlds, replace=False)]
    cache = {}

    def setup(actions):
        values = np.array([simulate(*model, actions) for model in models])
        for i, action in enumerate(actions):
            cache[tuple(action)] = values[:, i]
        likelihood = sensor(values, bins)
        return actions, likelihood, entropy(likelihood)

    def run(truth, world, setup_data, budget):
        actions, likelihood, conditional = setup_data
        posterior = prior.copy()
        counts = {}
        history = []
        stopped = False
        start = time.perf_counter()
        expected_endpoint = simulate(*truth, evaluation)
        expected_state = simulate(*truth, state_evaluation, True)
        for step in range(1, budget + 1):
            if not stopped:
                action = optimize_action('optimized_information', posterior, models, actions, likelihood, conditional, bins,
                                         simulate_model=simulate)
                key = tuple(action)
                observed = observation(truth, action, world, counts.get(key, 0), bins)
                counts[key] = counts.get(key, 0) + 1
                history.append(key)
                if key not in cache:
                    cache[key] = np.array([simulate(*model, action[None, :])[0] for model in models])
                posterior = normalize(posterior * sensor(cache[key], bins)[:, observed])
                stopped = posterior.max() >= .95
            recovered = int(np.argmax(posterior))
            endpoint_rmse = float(np.sqrt(np.mean((endpoint_test[recovered] - expected_endpoint) ** 2)))
            state_rmse = float(np.sqrt(np.mean((state_test[recovered] - expected_state) ** 2)))
            yield dict(step=step, target=repr(truth), recovered=repr(models[recovered]),
                       correct=endpoint_rmse < 1e-8 and state_rmse < 1e-8,
                       endpoint_rmse=endpoint_rmse, state_rmse=state_rmse,
                       measurements=len(history), stopped=bool(stopped), seconds=time.perf_counter() - start), history

    # Store frequent optimized interventions from earlier independently solved
    # worlds. Source experiments and their fit costs are recorded explicitly.
    source_setup = setup(menu)
    frequency = Counter()
    source_measurements = 0
    source_seconds = 0.
    source_correct = 0
    for index, truth in enumerate(sources):
        for row, history in run(truth, -1 - index, source_setup, SOURCE_BUDGET):
            pass
        source_correct += int(row['correct'])
        source_seconds += row['seconds']
        source_measurements += len(history)
        # Each source contributes a set, so repeated measurements of one action
        # do not dominate the reusable library.
        frequency.update(dict.fromkeys(history, 1))
    base_keys = set(map(tuple, menu))
    learned = [action for action, _ in frequency.most_common() if action not in base_keys][:LIBRARY_SIZE]
    if not learned:
        raise RuntimeError('No new source designs were learned')
    # Equal number of candidate input sequences and identical local optimizer.
    # Random controls use the same fine lattice reached by the optimizer.
    extra = rng.choice(np.linspace(-1.5, 1.5, 17), size=(len(learned), 6))
    setups = {'random_designs': setup(np.vstack([menu, extra])),
              'transferred_designs': setup(np.vstack([menu, np.array(learned)]))}
    rows = []
    for index, truth in enumerate(truths):
        for policy, data in setups.items():
            for row, _ in run(truth, index, data, args.budget):
                rows.append(dict(world=index, policy=policy, **row))
    summary = dict(seed=SEED, worlds=args.worlds, budget=args.budget, models=len(models),
                   source_worlds=len(sources), source_correct=source_correct, source_measurements=source_measurements,
                   source_seconds=source_seconds, transferred_actions=len(learned),
                   source_expressions=list(map(repr, sorted(source_expressions, key=repr))),
                   learned_actions=[list(map(float, action)) for action in learned],
                   first_reaches_90_percent={}, by_budget={})
    for policy in setups:
        summary['first_reaches_90_percent'][policy] = None
        for step in range(1, args.budget + 1):
            selected = [r for r in rows if r['policy'] == policy and r['step'] == step]
            if sum(r['correct'] for r in selected) >= int(np.ceil(.9 * args.worlds)):
                summary['first_reaches_90_percent'][policy] = dict(budget=step, mean_measurements=float(np.mean([r['measurements'] for r in selected])))
                break
    for step in sorted(set((*range(6, args.budget + 1, 6), args.budget))):
        summary['by_budget'][step] = {}
        for policy in setups:
            selected = [r for r in rows if r['policy'] == policy and r['step'] == step]
            summary['by_budget'][step][policy] = dict(correct=sum(r['correct'] for r in selected),
                endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])),
                mean_measurements=float(np.mean([r['measurements'] for r in selected])),
                seconds=sum(r['seconds'] for r in selected))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment014-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    with (folder / 'paired.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'learned_actions'}, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
