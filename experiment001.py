"""Active, exact identification of small hidden polynomial laws."""

import argparse
import csv
import itertools
import json
from pathlib import Path
from datetime import datetime

import numpy as np


def candidate_library():
    powers = [(a, b) for a in range(4) for b in range(4 - a)]
    laws = []
    supports = []
    for size in (1, 2):
        for support in itertools.combinations(range(len(powers)), size):
            for coefficients in itertools.product((-2, -1, 1, 2), repeat=size):
                row = np.zeros(len(powers), dtype=np.int64)
                row[list(support)] = coefficients
                laws.append(row)
                supports.append(support)
    return powers, np.array(laws), supports


def features(points, powers):
    return np.column_stack([points[:, 0] ** a * points[:, 1] ** b for a, b in powers])


class World:
    """The learner can query the world; its coefficients stay in the evaluator."""

    def __init__(self, coefficients, powers):
        self._coefficients = coefficients
        self._powers = powers

    def observe(self, point):
        return int(features(np.asarray([point]), self._powers)[0] @ self._coefficients)


def discover(world, candidates, points, weights):
    remaining = np.arange(len(weights))
    available = list(range(len(points)))
    queries = []
    while len(remaining) > 1 and available:
        posterior = weights[remaining] / weights[remaining].sum()
        scores = []
        for point_index in available:
            outcomes = candidates[remaining, point_index]
            _, inverse = np.unique(outcomes, return_inverse=True)
            masses = np.bincount(inverse, weights=posterior)
            scores.append(-np.sum(masses * np.log2(masses)))
        index = available.pop(int(np.argmax(scores)))
        observation = world.observe(points[index])
        queries.append((points[index].tolist(), observation))
        remaining = remaining[candidates[remaining, index] == observation]
    if len(remaining) != 1:
        raise RuntimeError("The query grid did not identify a unique law")
    return int(remaining[0]), queries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=4905)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    powers, laws, supports = candidate_library()
    points = np.array(list(itertools.product(range(-2, 3), repeat=2)))
    checks = np.array(list(itertools.product((-4, -3, 3, 4), repeat=2)))
    predictions = laws @ features(points, powers).T
    uniform = np.ones(len(laws))

    # The evaluator creates related worlds with a shared, hidden distribution
    # over reusable terms. Neither learner receives that distribution.
    favored = rng.choice(len(powers), size=3, replace=False)
    environment_weights = np.array([8.0 if i in favored else 1.0 for i in range(len(powers))])
    law_weights = np.array([np.prod(environment_weights[list(s)]) for s in supports])
    sampled = rng.choice(len(laws), size=48, replace=False, p=law_weights / law_weights.sum())
    source, holdout = sampled[:24], sampled[24:]
    counts = np.ones(len(powers))
    for index in source:
        recovered, _ = discover(World(laws[index], powers), predictions, points, uniform)
        if recovered != index:
            raise RuntimeError("Source law recovery failed")
        counts[list(supports[recovered])] += 1
    learned = np.array([np.prod(counts[list(s)] / counts.mean()) for s in supports])

    results = []
    traces = []
    for index in holdout:
        for name, weights in (("uniform_active", uniform), ("concept_prior_active", learned)):
            recovered, queries = discover(World(laws[index], powers), predictions, points, weights)
            expected = features(checks, powers) @ laws[index]
            actual = features(checks, powers) @ laws[recovered]
            results.append(dict(world=int(index), method=name, queries=len(queries),
                                exact_law=bool(recovered == index), heldout_exact=bool(np.array_equal(actual, expected))))
            traces.append(dict(world=int(index), method=name, recovered=recovered, observations=queries))

    summary = {}
    for name in ("uniform_active", "concept_prior_active"):
        rows = [row for row in results if row["method"] == name]
        summary[name] = dict(worlds=len(rows), mean_queries=float(np.mean([r["queries"] for r in rows])),
                             exact_laws=sum(r["exact_law"] for r in rows), heldout_exact=sum(r["heldout_exact"] for r in rows))
    summary["query_saving_factor"] = summary["uniform_active"]["mean_queries"] / summary["concept_prior_active"]["mean_queries"]
    folder = Path(__file__).parent / "results" / datetime.now().strftime("experiment001-%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    with (folder / "paired.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    (folder / "worlds.json").write_text(json.dumps(dict(seed=args.seed, powers=powers, laws=laws.tolist(), source=source.tolist(), holdout=holdout.tolist(), learned_counts=counts.tolist(), traces=traces), indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == "__main__":
    main()
