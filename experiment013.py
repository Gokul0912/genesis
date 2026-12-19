"""Optimize endpoint intervention sequences rather than selecting a fixed menu."""

import argparse
import ast
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment006 import entropy
from experiment008 import normalize, select_action
from experiment010 import grammar, simulate, sensor


SEED = 20261225
POLICIES = ('fixed_information', 'optimized_information', 'optimized_focused')


def score(posterior, likelihood):
    return entropy(np.einsum('h,hao->ao', posterior, likelihood)) - np.einsum('h,ha->a', posterior, entropy(likelihood))


def acquisition_indices(policy, posterior):
    order = np.argsort(-posterior)
    if policy == 'optimized_focused' and posterior[order[:2]].sum() >= .8:
        return order[:2]
    return order[posterior[order] > 1e-8]


def optimize_action(policy, posterior, models, menu, menu_likelihood, menu_entropy, bins, simulate_model=simulate):
    indices = acquisition_indices(policy, posterior)
    weights = normalize(posterior[indices])
    initial = select_action(weights, menu_likelihood[indices], menu_entropy[indices], np.ones(len(menu), dtype=bool))
    current = menu[initial].copy()
    if policy == 'fixed_information':
        return current
    # Equal search budget: two coordinate sweeps, 12 neighbors per sweep.
    # A posterior shortlist bounds the cost of locally optimizing each input.
    # The final choice is rechecked under the full acquisition distribution.
    shortlist = indices[:64]
    short_weights = normalize(posterior[shortlist])
    for delta in (.375, .1875):
        neighbors = [current.copy()]
        for coordinate in range(len(current)):
            for direction in (-1, 1):
                candidate = current.copy()
                candidate[coordinate] = np.clip(candidate[coordinate] + direction * delta, -1.5, 1.5)
                neighbors.append(candidate)
        neighbors = np.array(neighbors)
        predictions = np.array([simulate_model(*models[i], neighbors) for i in shortlist])
        current = neighbors[int(np.argmax(score(short_weights, sensor(predictions, bins))))]
    finalists = np.array([menu[initial], current])
    predictions = np.array([simulate_model(*models[i], finalists) for i in indices])
    return finalists[int(np.argmax(score(weights, sensor(predictions, bins))))]


def observation(truth, action, world, repetition, bins):
    # Key the independent sensor draw by the actual intervention. Policies
    # that choose the same input for the same repetition see the same outcome.
    key = repr((SEED, world, tuple(float(x) for x in action), repetition)).encode()
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'little')
    law = sensor(simulate(*truth, action[None, :]), bins)[0]
    return int(np.random.default_rng(seed).choice(len(bins), p=law))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=int, default=48)
    parser.add_argument('--budget', type=int, default=24)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    action_rng = np.random.default_rng(20261223)
    menu = action_rng.choice((-1.5, -.75, 0., .75, 1.5), size=(100, 6))
    design = action_rng.uniform(-1.3, 1.3, size=(16, 7))
    evaluation = rng.uniform(-1.3, 1.3, size=(32, 7))
    state_evaluation = rng.uniform(-1.7, 1.7, size=(32, 3))
    bins = np.linspace(-6, 6, 121)
    seen = set()
    models, values = [], []
    for model in ((expr, strength) for expr in grammar(5) for strength in (-.35, .35)):
        prediction = simulate(*model, menu)
        signature = np.round(np.concatenate([prediction, simulate(*model, design)]), 9).tobytes()
        if signature in seen:
            continue
        seen.add(signature)
        models.append(model)
        values.append(prediction)
    menu_likelihood = sensor(np.array(values), bins)
    menu_entropy = entropy(menu_likelihood)
    prior = np.full(len(models), 1 / len(models))
    endpoint_test = np.array([simulate(*model, evaluation) for model in models])
    state_test = np.array([simulate(*model, state_evaluation, True) for model in models])

    previous = set()
    for name in ('experiment010-20261218-163708-481365', 'experiment011-20261218-164224-055311',
                 'experiment012-20261218-164618-175544'):
        path = Path(__file__).parent / 'results' / name / 'paired.csv'
        with path.open(newline='') as handle:
            previous.update(ast.literal_eval(row['target']) for row in csv.DictReader(handle))
    # Fresh expressions need both a nonlinear and a binary operation, and
    # depend on at least two distinct variables. The candidate grammar is shared.
    pool = [model for model in models if model not in previous
            and any(op in repr(model[0]) for op in ('sin', 'tanh'))
            and any(op in repr(model[0]) for op in ("'+'", "'*'"))
            and sum(f"'{name}'" in repr(model[0]) for name in ('x', 'h', 'u')) >= 2]
    truths = [pool[i] for i in rng.choice(len(pool), args.worlds, replace=False)]
    # Cache endpoint predictions, rather than whole sensor matrices, for new inputs.
    cache = {tuple(row): np.array(values)[:, i] for i, row in enumerate(menu)}
    rows = []
    for world, truth in enumerate(truths):
        expected_endpoint = simulate(*truth, evaluation)
        expected_state = simulate(*truth, state_evaluation, True)
        for policy in POLICIES:
            start = time.perf_counter()
            posterior = prior.copy()
            counts = {}
            stopped = False
            measurements = 0
            novel = 0
            for step in range(1, args.budget + 1):
                if not stopped:
                    action = optimize_action(policy, posterior, models, menu, menu_likelihood, menu_entropy, bins)
                    key = tuple(action)
                    novel += int(not np.any(np.all(menu == action, axis=1)))
                    observed = observation(truth, action, world, counts.get(key, 0), bins)
                    counts[key] = counts.get(key, 0) + 1
                    measurements += 1
                    if key not in cache:
                        cache[key] = np.array([simulate(*model, action[None, :])[0] for model in models])
                    likelihood = sensor(cache[key], bins)
                    posterior = normalize(posterior * likelihood[:, observed])
                    stopped = posterior.max() >= .95
                recovered = int(np.argmax(posterior))
                endpoint_rmse = float(np.sqrt(np.mean((endpoint_test[recovered] - expected_endpoint) ** 2)))
                state_rmse = float(np.sqrt(np.mean((state_test[recovered] - expected_state) ** 2)))
                rows.append(dict(world=world, policy=policy, step=step, target=repr(truth), recovered=repr(models[recovered]),
                                 correct=endpoint_rmse < 1e-8 and state_rmse < 1e-8, endpoint_rmse=endpoint_rmse,
                                 state_rmse=state_rmse, measurements=measurements, novel_measurements=novel,
                                 stopped=bool(stopped), seconds=time.perf_counter() - start))
    summary = dict(seed=SEED, worlds=args.worlds, budget=args.budget, function_candidates=len(models),
                   first_reaches_90_percent={}, by_budget={})
    for policy in POLICIES:
        summary['first_reaches_90_percent'][policy] = None
        for step in range(1, args.budget + 1):
            subset = [r for r in rows if r['policy'] == policy and r['step'] == step]
            if sum(r['correct'] for r in subset) >= int(np.ceil(.9 * args.worlds)):
                summary['first_reaches_90_percent'][policy] = dict(budget=step, mean_measurements=float(np.mean([r['measurements'] for r in subset])))
                break
    for step in sorted(set((*range(6, args.budget + 1, 6), args.budget))):
        summary['by_budget'][step] = {}
        for policy in POLICIES:
            selected = [r for r in rows if r['policy'] == policy and r['step'] == step]
            summary['by_budget'][step][policy] = dict(correct=sum(r['correct'] for r in selected),
                endpoint_rmse=float(np.mean([r['endpoint_rmse'] for r in selected])),
                mean_measurements=float(np.mean([r['measurements'] for r in selected])),
                mean_novel_measurements=float(np.mean([r['novel_measurements'] for r in selected])),
                seconds=sum(r['seconds'] for r in selected))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment013-%Y%m%d-%H%M%S-%f')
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
