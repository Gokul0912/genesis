"""Residual-conditioned model expansion beyond quadratic interaction laws."""

import csv
import itertools
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment006 import MECHANISMS, entropy
from experiment008 import normalize, select_action, infer


SEED = 20261221
BUDGET = 8
SIGMA = .2
KEEP = 32
VARIABLES = ('x', 'h', 'u')
QUADRATIC = [('product', a, b) for a, b in itertools.combinations_with_replacement(VARIABLES, 2)]
OTHER = [(op, name) for op in ('cube', 'sin', 'tanh') for name in VARIABLES]
GRAMMAR = QUADRATIC + OTHER


def simulate(hypothesis, controls):
    mechanism, a, b, c, term, strength = hypothesis
    x = np.zeros(len(controls))
    h = np.zeros_like(x)
    for u in controls.T:
        direct = b * u if mechanism in ('direct', 'parallel') else 0
        indirect = b * h if mechanism != 'direct' else 0
        feedback = .35 * x if mechanism == 'feedback' else 0
        extra = 0
        if term is not None:
            values = {'x': x, 'h': h, 'u': u}
            op, first, *rest = term
            v = values[first]
            if op == 'product':
                extra = v * values[rest[0]]
            elif op == 'cube':
                extra = v ** 3
            elif op == 'sin':
                extra = np.sin(v)
            elif op == 'tanh':
                extra = np.tanh(v)
            else:
                extra = np.sin(v + values[rest[0]])
            extra *= strength
        x, h = a * x + direct + indirect + extra, c * h + u + feedback
    return x


def sensor(predictions, bins):
    centers = np.clip(predictions, bins[0], bins[-1])
    likelihood = np.maximum(np.exp(-.5 * ((centers[..., None] - bins) / SIGMA) ** 2), 1e-300)
    return likelihood / likelihood.sum(axis=-1, keepdims=True)


def structure(hypothesis):
    return hypothesis[0], hypothesis[4]


def classify(models, posterior):
    masses = {}
    for model, probability in zip(models, posterior):
        key = structure(model)
        masses[key] = masses.get(key, 0.) + probability
    return max(masses, key=masses.get)


def main():
    rng = np.random.default_rng(SEED)
    known = [(mechanism, a, b, c, None, 0.) for mechanism in MECHANISMS
             for a, b, c in itertools.product((.2, .5, .8), (.5, 1.), (.2, .6))
             if mechanism != 'direct' or c == .2]
    expanded = [(*model[:4], term, strength) for model in known
                for term, strength in itertools.product(GRAMMAR, (-.35, .35))]
    all_models = known + expanded
    actions = np.array(list(itertools.product((-1., 0., 1.), repeat=4)))
    bins = np.linspace(-12, 12, 97)
    known_predictions = np.array([simulate(model, actions) for model in known])
    known_likelihood = sensor(known_predictions, bins)
    known_entropy = entropy(known_likelihood)
    known_prior = np.full(len(known), 1 / len(known))
    start = time.perf_counter()
    full_likelihood = sensor(np.array([simulate(model, actions) for model in all_models]), bins)
    full_entropy = entropy(full_likelihood)
    full_setup_seconds = time.perf_counter() - start
    full_prior = np.concatenate([.5 * known_prior, np.full(len(expanded), .5 / len(expanded))])
    test = rng.uniform(-1.1, 1.1, size=(20, 5))

    def residual(history):
        indices, observed = zip(*history)
        expected = np.clip(known_predictions[:, list(indices)], bins[0], bins[-1])
        return np.min(np.sum(((expected - bins[list(observed)]) / SIGMA) ** 2, axis=1))

    def observations(model):
        likelihood = sensor(simulate(model, actions), bins)
        return np.array([rng.choice(len(bins), p=law) for law in likelihood])

    calibration = []
    for index in rng.integers(0, len(known), size=32):
        outcome = observations(known[index])
        available = np.ones(len(actions), dtype=bool)
        posterior = known_prior.copy()
        history = []
        for _ in range(BUDGET):
            action = select_action(posterior, known_likelihood, known_entropy, available)
            available[action] = False
            observed = outcome[action]
            history.append((action, observed))
            posterior = normalize(posterior * known_likelihood[:, action, observed])
        calibration.append(residual(history))
    threshold = float(np.quantile(calibration, .95, method='higher'))

    def choose_models(history):
        # Evaluate proposed equations only on experiments that have actually
        # occurred; materialize predictions for all actions only for the retained
        # hypotheses. Count both screening and full-action simulations.
        indices, observed = zip(*history)
        history_actions = actions[list(indices)]
        expected = np.array([simulate(model, history_actions) for model in expanded])
        likelihood = sensor(expected, bins)
        scores = np.sum(np.log(likelihood[:, np.arange(len(history)), list(observed)]), axis=1)
        top = np.argsort(-scores, kind='stable')[:KEEP]
        models = known + [expanded[i] for i in top]
        predictions = np.array([simulate(expanded[i], actions) for i in top])
        probability = np.concatenate([known_likelihood, sensor(predictions, bins)])
        initial = np.concatenate([.5 * known_prior, np.full(KEEP, .5 / KEEP)])
        return models, probability, entropy(probability), infer(initial, probability, history), len(expanded) * len(history) + KEEP * len(actions)

    quadratic = [model for model in expanded if model[4] in QUADRATIC]
    broader = [model for model in expanded if model[4] in OTHER]
    # This final group has a composed nonlinear operator absent from the grammar.
    outside = [(*model[:4], ('sin_sum', a, b), .35) for model in known for a, b in itertools.combinations(VARIABLES, 2)]
    worlds = [(group, pool[i]) for group, pool in (('known', known), ('quadratic', quadratic),
                                                   ('nonquadratic', broader), ('outside_grammar', outside))
              for i in rng.choice(len(pool), 12, replace=False)]
    rows = []
    for world, (group, truth) in enumerate(worlds):
        outcome = observations(truth)
        expected = simulate(truth, test)
        for policy in ('fixed', 'always_expanded', 'residual_expansion'):
            start = time.perf_counter()
            models = all_models if policy == 'always_expanded' else known
            likelihood = full_likelihood if policy == 'always_expanded' else known_likelihood
            likelihood_entropy = full_entropy if policy == 'always_expanded' else known_entropy
            posterior = full_prior.copy() if policy == 'always_expanded' else known_prior.copy()
            available = np.ones(len(actions), dtype=bool)
            history = []
            trigger = None
            work = len(models) * len(actions)
            for step in range(1, BUDGET + 1):
                action = select_action(posterior, likelihood, likelihood_entropy, available)
                available[action] = False
                observed = outcome[action]
                history.append((action, observed))
                posterior = normalize(posterior * likelihood[:, action, observed])
                if policy == 'residual_expansion' and (trigger is not None or residual(history) > threshold):
                    trigger = step if trigger is None else trigger
                    models, likelihood, likelihood_entropy, posterior, spent = choose_models(history)
                    work += spent
            prediction = posterior @ np.array([simulate(model, test) for model in models])
            work += len(models) * len(test)
            estimate = classify(models, posterior)
            rows.append(dict(world=world, group=group, policy=policy, true_structure=repr(structure(truth)),
                             predicted_structure=repr(estimate), correct=estimate == structure(truth),
                             trigger=trigger, predicted_new=estimate[1] is not None,
                             rmse=float(np.sqrt(np.mean((prediction - expected) ** 2))),
                             endpoint_simulations=work, seconds=time.perf_counter() - start))
    summary = dict(seed=SEED, known_models=len(known), expanded_models=len(expanded), retained=KEEP,
                   budget=BUDGET, threshold=threshold, full_setup_seconds=full_setup_seconds)
    for group in ('known', 'quadratic', 'nonquadratic', 'outside_grammar'):
        summary[group] = {}
        for policy in ('fixed', 'always_expanded', 'residual_expansion'):
            selected = [r for r in rows if r['group'] == group and r['policy'] == policy]
            summary[group][policy] = dict(worlds=len(selected), correct=sum(r['correct'] for r in selected),
                                          predicted_new=sum(r['predicted_new'] for r in selected),
                                          triggered=sum(r['trigger'] is not None for r in selected),
                                          mean_rmse=float(np.mean([r['rmse'] for r in selected])),
                                          mean_endpoint_simulations=float(np.mean([r['endpoint_simulations'] for r in selected])),
                                          seconds=sum(r['seconds'] for r in selected))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment009-%Y%m%d-%H%M%S-%f')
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
