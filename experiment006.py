"""Active identification of hidden dynamical mechanisms with a finite Bayesian model."""

import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np


SEED = 4905
WORLDS = 48
BUDGET = 6
MECHANISMS = ('direct', 'indirect', 'parallel', 'feedback')
SIGMA = .25


def simulate(hypothesis, controls):
    """A controlled system with one observed and one hidden state."""
    mechanism, a, b, c = hypothesis
    x = np.zeros(controls.shape[0])
    h = np.zeros_like(x)
    for u in controls.T:
        direct = b * u if mechanism in ('direct', 'parallel') else 0
        indirect = b * h if mechanism != 'direct' else 0
        feedback = .35 * x if mechanism == 'feedback' else 0
        x, h = a * x + direct + indirect, c * h + u + feedback
    return x


def entropy(probabilities, axis=-1):
    return -np.sum(probabilities * np.log2(np.maximum(probabilities, 1e-300)), axis=axis)


def choose_action(policy, posterior, likelihood, membership, random_order, available):
    if policy == 'random':
        return next(action for action in random_order if available[action])
    predictive = np.einsum('h,hao->ao', posterior, likelihood)
    if policy == 'parameter_information':
        conditional = np.einsum('h,ha->a', posterior, entropy(likelihood))
    else:
        # Expected information about mechanism identity, marginalizing nuisance
        # parameters rather than seeking to distinguish every individual model.
        joint = np.einsum('h,hk,hao->kao', posterior, membership, likelihood)
        mass = posterior @ membership
        conditional = np.einsum('k,ka->a', mass, entropy(joint / np.maximum(mass[:, None, None], 1e-300)))
    scores = entropy(predictive) - conditional
    scores[~available] = -np.inf
    return int(np.argmax(scores))


def main():
    rng = np.random.default_rng(SEED)
    hypotheses = [(mechanism, a, b, c) for mechanism in MECHANISMS
                  for a, b, c in itertools.product((.2, .5, .8), (.5, 1.0), (.2, .6))
                  if mechanism != 'direct' or c == .2]
    membership = np.array([[h[0] == mechanism for mechanism in MECHANISMS] for h in hypotheses], dtype=float)
    actions = np.array(list(itertools.product((-1., 0., 1.), repeat=4)))
    predictions = np.array([simulate(h, actions) for h in hypotheses])
    # All methods share the same noisy, discrete sensor model.
    bins = np.linspace(-5, 5, 41)
    likelihood = np.exp(-.5 * ((predictions[:, :, None] - bins) / SIGMA) ** 2)
    likelihood /= likelihood.sum(axis=-1, keepdims=True)
    heldout = rng.uniform(-1.5, 1.5, size=(20, 5))
    heldout_predictions = np.array([simulate(h, heldout) for h in hypotheses])
    # Equal prior probability for each graph; uniform within graph.
    prior = np.sum(membership / membership.sum(axis=0), axis=1) / len(MECHANISMS)
    true_indices = [int(rng.choice(np.flatnonzero(membership[:, k]))) for k in range(len(MECHANISMS)) for _ in range(WORLDS // len(MECHANISMS))]
    rows = []
    for world, truth in enumerate(true_indices):
        # Predraw each action's sensor outcome; this couples observations across
        # policies while leaving their intervention choices independent.
        outcomes = np.array([rng.choice(len(bins), p=law) for law in likelihood[truth]])
        random_order = rng.permutation(len(actions))
        for policy in ('random', 'parameter_information', 'mechanism_information'):
            posterior = prior.copy()
            available = np.ones(len(actions), dtype=bool)
            for step in range(1, BUDGET + 1):
                action = choose_action(policy, posterior, likelihood, membership, random_order, available)
                available[action] = False
                observed = outcomes[action]
                posterior *= likelihood[:, action, observed]
                posterior /= posterior.sum()
                mechanism_posterior = posterior @ membership
                predicted = posterior @ heldout_predictions
                rmse = float(np.sqrt(np.mean((predicted - heldout_predictions[truth]) ** 2)))
                rows.append(dict(world=world, policy=policy, step=step, true_mechanism=hypotheses[truth][0],
                                 predicted_mechanism=MECHANISMS[int(np.argmax(mechanism_posterior))],
                                 correct=bool(np.argmax(mechanism_posterior) == np.argmax(membership[truth])),
                                 confidence=float(mechanism_posterior.max()), rmse=rmse,
                                 action=json.dumps(actions[action].tolist()), observed=float(bins[observed])))
    summary = dict(seed=SEED, worlds=WORLDS, hypotheses=len(hypotheses), action_count=len(actions), budget=BUDGET,
                   sensor_sigma=SIGMA, by_step={})
    for step in range(1, BUDGET + 1):
        summary['by_step'][step] = {}
        for policy in ('random', 'parameter_information', 'mechanism_information'):
            selected = [r for r in rows if r['step'] == step and r['policy'] == policy]
            summary['by_step'][step][policy] = dict(correct=sum(r['correct'] for r in selected),
                                                  mean_rmse=float(np.mean([r['rmse'] for r in selected])))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment006-%Y%m%d-%H%M%S-%f')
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
