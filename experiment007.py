"""Joint Bayesian experimental design for causal identification and prediction."""

import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment006 import MECHANISMS, SIGMA, simulate, choose_action


SEED = 20261219
WORLDS = 96
BUDGET = 6
POLICIES = ('random', 'parameter_information', 'mechanism_information', 'prediction_only', 'joint')


def decision_scores(posterior, likelihood, membership, design_predictions):
    """Expected relative reduction in graph error and predictive squared error."""
    joint = posterior[:, None, None] * likelihood
    predictive = joint.sum(axis=0)
    graph_mass = posterior @ membership
    graph_joint = np.einsum('hao,hk->kao', joint, membership)
    current_graph_accuracy = graph_mass.max()
    expected_graph_accuracy = graph_joint.max(axis=0).sum(axis=1)
    graph_gain = (expected_graph_accuracy - current_graph_accuracy) / max(1e-12, 1 - current_graph_accuracy)

    # Expected variance reduction under posterior-mean prediction. Design cases
    # are fixed before evaluation and distinct from held-out evaluation cases.
    flat = joint.reshape(len(posterior), -1)
    weighted_prediction = (flat.T @ design_predictions).reshape(*predictive.shape, -1)
    expected_squared_mean = np.sum(weighted_prediction ** 2 / np.maximum(predictive[:, :, None], 1e-300), axis=1).mean(axis=1)
    current_mean = posterior @ design_predictions
    current_variance = np.mean(posterior @ (design_predictions ** 2) - current_mean ** 2)
    prediction_gain = (expected_squared_mean - np.mean(current_mean ** 2)) / max(1e-12, current_variance)
    return graph_gain, prediction_gain


def main():
    rng = np.random.default_rng(SEED)
    hypotheses = [(mechanism, a, b, c) for mechanism in MECHANISMS
                  for a, b, c in itertools.product((.2, .5, .8), (.5, 1.), (.2, .6))
                  if mechanism != 'direct' or c == .2]
    membership = np.array([[h[0] == mechanism for mechanism in MECHANISMS] for h in hypotheses], dtype=float)
    actions = np.array(list(itertools.product((-1., 0., 1.), repeat=4)))
    predictions = np.array([simulate(h, actions) for h in hypotheses])
    bins = np.linspace(-5, 5, 41)
    likelihood = np.exp(-.5 * ((predictions[:, :, None] - bins) / SIGMA) ** 2)
    likelihood /= likelihood.sum(axis=-1, keepdims=True)
    design = rng.uniform(-1.5, 1.5, size=(20, 5))
    evaluation = rng.uniform(-1.5, 1.5, size=(20, 5))
    design_predictions = np.array([simulate(h, design) for h in hypotheses])
    heldout_predictions = np.array([simulate(h, evaluation) for h in hypotheses])
    prior = np.sum(membership / membership.sum(axis=0), axis=1) / len(MECHANISMS)
    truths = [int(rng.choice(np.flatnonzero(membership[:, k]))) for k in range(len(MECHANISMS))
              for _ in range(WORLDS // len(MECHANISMS))]

    rows = []
    for world, truth in enumerate(truths):
        outcomes = np.array([rng.choice(len(bins), p=law) for law in likelihood[truth]])
        random_order = rng.permutation(len(actions))
        for policy in POLICIES:
            posterior = prior.copy()
            available = np.ones(len(actions), dtype=bool)
            for step in range(1, BUDGET + 1):
                if policy in ('joint', 'prediction_only'):
                    graph, prediction = decision_scores(posterior, likelihood, membership, design_predictions)
                    scores = .5 * (graph + prediction) if policy == 'joint' else prediction
                    scores[~available] = -np.inf
                    action = int(np.argmax(scores))
                else:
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
                                 rmse=rmse, action=json.dumps(actions[action].tolist()), observed=float(bins[observed])))

    summary = dict(seed=SEED, worlds=WORLDS, hypotheses=len(hypotheses), actions=len(actions), budget=BUDGET,
                   design_cases=len(design), heldout_cases=len(evaluation), by_step={})
    for step in range(1, BUDGET + 1):
        summary['by_step'][step] = {}
        for policy in POLICIES:
            selected = [r for r in rows if r['policy'] == policy and r['step'] == step]
            summary['by_step'][step][policy] = dict(correct=sum(r['correct'] for r in selected),
                                                    mean_rmse=float(np.mean([r['rmse'] for r in selected])))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment007-%Y%m%d-%H%M%S-%f')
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
