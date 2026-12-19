"""Detect model failure and synthesize new candidate dynamical mechanisms."""

import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment006 import MECHANISMS, entropy


SEED = 20261220
BUDGET = 8
SIGMA = .2
WORLDS_PER_GROUP = 24
TERMS = tuple(itertools.combinations_with_replacement(('x', 'h', 'u'), 2))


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
            extra = strength * values[term[0]] * values[term[1]]
        x, h = a * x + direct + indirect + extra, c * h + u + feedback
    return x


def normalize(weights):
    return weights / weights.sum()


def select_action(posterior, likelihood, likelihood_entropy, available):
    predictive = np.einsum('h,hao->ao', posterior, likelihood)
    scores = entropy(predictive) - posterior @ likelihood_entropy
    scores[~available] = -np.inf
    return int(np.argmax(scores))


def infer(initial, likelihood, history):
    posterior = initial.copy()
    for action, observation in history:
        posterior = normalize(posterior * likelihood[:, action, observation])
    return posterior


def main():
    rng = np.random.default_rng(SEED)
    known = [(mechanism, a, b, c, None, 0.) for mechanism in MECHANISMS
             for a, b, c in itertools.product((.2, .5, .8), (.5, 1.), (.2, .6))
             if mechanism != 'direct' or c == .2]
    # Model synthesis applies the same generic quadratic-interaction grammar to
    # each existing model. No ground-truth term is selected using evaluation data.
    expanded = [(*hypothesis[:4], term, strength) for hypothesis in known
                for term, strength in itertools.product(TERMS, (-.35, .35))]
    hypotheses = known + expanded
    count = len(known)
    actions = np.array(list(itertools.product((-1., 0., 1.), repeat=4)))
    predictions = np.array([simulate(h, actions) for h in hypotheses])
    # The sensor is noisy and quantized. Extreme values saturate at the boundary.
    bins = np.linspace(-12, 12, 97)
    centers = np.clip(predictions, bins[0], bins[-1])
    likelihood = np.maximum(np.exp(-.5 * ((centers[:, :, None] - bins) / SIGMA) ** 2), 1e-300)
    likelihood /= likelihood.sum(axis=-1, keepdims=True)
    likelihood_entropy = entropy(likelihood)
    known_prior = np.full(count, 1 / count)
    expanded_prior = np.concatenate([.5 * known_prior, np.full(len(expanded), .5 / len(expanded))])
    test = rng.uniform(-1.1, 1.1, size=(20, 5))
    test_predictions = np.array([simulate(h, test) for h in hypotheses])

    def observations(truth):
        return np.array([rng.choice(len(bins), p=law) for law in likelihood[truth]])

    def residual_score(history):
        indices, observed = zip(*history)
        expected = centers[:count, list(indices)]
        return float(np.min(np.sum(((expected - bins[list(observed)]) / SIGMA) ** 2, axis=1)))

    # Calibrate the maximum discrepancy across the entire sequential test on
    # independent known-model observations before looking at the target worlds.
    calibration = []
    for truth in rng.integers(0, count, size=32):
        outcome = observations(truth)
        posterior = known_prior.copy()
        available = np.ones(len(actions), dtype=bool)
        history = []
        max_score = 0.
        for _ in range(BUDGET):
            action = select_action(posterior, likelihood[:count], likelihood_entropy[:count], available)
            available[action] = False
            history.append((action, outcome[action]))
            posterior = normalize(posterior * likelihood[:count, action, outcome[action]])
            max_score = max(max_score, residual_score(history))
        calibration.append(max_score)
    threshold = float(np.quantile(calibration, .95, method='higher'))

    rows = []
    truths = [(group, int(index)) for group, indices in (
        ('known', rng.choice(count, WORLDS_PER_GROUP, replace=False)),
        ('new', rng.choice(np.arange(count, len(hypotheses)), WORLDS_PER_GROUP, replace=False)))
        for index in indices]
    structures = [(h[0], h[4]) for h in hypotheses]
    structure_types = list(dict.fromkeys(structures))
    structure_membership = np.array([[structure == candidate for candidate in structure_types] for structure in structures], dtype=float)
    for world, (group, truth) in enumerate(truths):
        outcome = observations(truth)
        for policy in ('fixed', 'always_expanded', 'adaptive_expansion'):
            active = policy == 'always_expanded'
            posterior = expanded_prior.copy() if active else known_prior.copy()
            history = []
            available = np.ones(len(actions), dtype=bool)
            trigger = None
            for step in range(1, BUDGET + 1):
                n = len(posterior)
                action = select_action(posterior, likelihood[:n], likelihood_entropy[:n], available)
                available[action] = False
                observed = outcome[action]
                history.append((action, observed))
                posterior = normalize(posterior * likelihood[:n, action, observed])
                if policy == 'adaptive_expansion' and not active and residual_score(history) > threshold:
                    active = True
                    trigger = step
                    posterior = infer(expanded_prior, likelihood, history)
                n = len(posterior)
                predicted_structure = structure_types[int(np.argmax(posterior @ structure_membership[:n]))]
                predicted = posterior @ test_predictions[:n]
                rmse = float(np.sqrt(np.mean((predicted - test_predictions[truth]) ** 2)))
                rows.append(dict(world=world, group=group, policy=policy, step=step,
                                 true_structure=repr(structures[truth]), predicted_structure=repr(predicted_structure),
                                 structure_correct=bool(predicted_structure == structures[truth]),
                                 predicts_new=predicted_structure[1] is not None, trigger=trigger, rmse=rmse,
                                 action=json.dumps(actions[action].tolist()), observed=float(bins[observed])))
    summary = dict(seed=SEED, known_hypotheses=count, generated_hypotheses=len(expanded),
                   calibration_worlds=len(calibration), threshold=threshold, budget=BUDGET)
    for group in ('known', 'new'):
        summary[group] = {}
        for policy in ('fixed', 'always_expanded', 'adaptive_expansion'):
            selected = [r for r in rows if r['group'] == group and r['policy'] == policy and r['step'] == BUDGET]
            summary[group][policy] = dict(worlds=len(selected), correct=sum(r['structure_correct'] for r in selected),
                                          predicts_new=sum(r['predicts_new'] for r in selected),
                                          triggered=sum(r['trigger'] is not None for r in selected),
                                          mean_rmse=float(np.mean([r['rmse'] for r in selected])))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment008-%Y%m%d-%H%M%S-%f')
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
