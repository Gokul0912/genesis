"""Discover and reuse expression subtrees using observations only (CPU)."""

import csv
import itertools
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np


PRIMITIVES = ('x', 'y', 1, 2, -1)
TRAIN = np.array(list(itertools.product((-3, -1, 0, 2, 4), repeat=2)))
TEST = np.array(list(itertools.product((-5, -2, 1, 3, 5), repeat=2)))
BUDGET = 50_000


def evaluate(expression, points):
    if expression == 'x':
        return points[:, 0]
    if expression == 'y':
        return points[:, 1]
    if isinstance(expression, int):
        return np.full(len(points), expression)
    operator, left, right = expression
    a, b = evaluate(left, points), evaluate(right, points)
    return a + b if operator == '+' else a * b


def combine(operator, left, right):
    return (operator, *sorted((left, right), key=repr))


def subexpressions(expression):
    if isinstance(expression, tuple):
        yield expression
        yield from subexpressions(expression[1])
        yield from subexpressions(expression[2])


def search(atoms, observations, budget=BUDGET):
    """Enumerate by leaf count; reuse semantically equivalent intermediate forms."""
    seen = set()
    levels = {}
    tested = 0
    for size in itertools.count(1):
        level = []
        levels[size] = level
        if size == 1:
            candidates = ((atom, evaluate(atom, TRAIN)) for atom in atoms)
        else:
            candidates = (
                (combine(op, left, right), a + b if op == '+' else a * b)
                for split in range(1, size // 2 + 1)
                for left, a in levels[split]
                for right, b in levels[size - split]
                for op in ('+', '*')
            )
        for expression, values in candidates:
            tested += 1
            if np.array_equal(values, observations):
                return expression, tested
            # Dedup only by training observations. The unseen test points are
            # never consulted by the search, including its deduplication.
            key = values.tobytes()
            if key not in seen:
                seen.add(key)
                level.append((expression, values))
            if tested >= budget:
                return None, tested
        if not level:
            return None, tested


def main():
    # Worlds are authored by the evaluator. Search receives only x/y values.
    a = combine('+', 'x', 'y')
    b = combine('*', a, a)
    c = combine('+', combine('*', 'x', 'y'), 1)
    sources = [combine(op, concept, modifier)
               for concept in (b, c) for op, modifier in (('+', 1), ('+', 2), ('*', 2), ('+', -1))]
    targets = [combine(op, concept, modifier)
               for concept in (b, c) for op, modifier in (('+', 'x'), ('+', 'y'), ('*', 'x'), ('*', 'y'))]
    targets += [combine(op, b, c) for op in ('+', '*')]
    # Include unrelated laws to detect negative transfer.
    targets += [combine('*', 'x', 'x'), combine('+', combine('*', 'y', 'y'), 2)]

    counts = Counter()
    source_results = []
    for world in sources:
        observations = evaluate(world, TRAIN)
        recovered, tested = search(PRIMITIVES, observations)
        if recovered is None or not np.array_equal(evaluate(recovered, TEST), evaluate(world, TEST)):
            raise RuntimeError(f'Source discovery failed: {world}')
        counts.update(set(subexpressions(recovered)))
        source_results.append(dict(world=repr(world), recovered=repr(recovered), candidates=tested))
    # Learn only repeated expressions; the selection is made before any target queries.
    concepts = tuple(expr for expr in sorted(counts, key=lambda expr: (-counts[expr], repr(expr)))
                     if counts[expr] >= 2)
    rows = []
    for index, world in enumerate(targets):
        observations = evaluate(world, TRAIN)
        for name, atoms in (('baseline', PRIMITIVES), ('genesis', (*PRIMITIVES, *concepts))):
            start = time.perf_counter()
            recovered, tested = search(atoms, observations)
            elapsed = time.perf_counter() - start
            exact = recovered is not None and np.array_equal(evaluate(recovered, TEST), evaluate(world, TEST))
            rows.append(dict(world=index, method=name, target=repr(world), recovered=repr(recovered),
                             candidates=tested, seconds=elapsed, heldout_exact=bool(exact)))

    summary = {}
    for name in ('baseline', 'genesis'):
        selected = [r for r in rows if r['method'] == name]
        summary[name] = dict(exact=sum(r['heldout_exact'] for r in selected), worlds=len(selected),
                             candidates=sum(r['candidates'] for r in selected), seconds=sum(r['seconds'] for r in selected))
    both_solved = [i for i in range(len(targets)) if all(r['heldout_exact'] for r in rows if r['world'] == i)]
    paired = [sum(r['candidates'] for r in rows if r['method'] == name and r['world'] in both_solved)
              for name in ('baseline', 'genesis')]
    summary.update(concepts=[repr(expr) for expr in concepts], source_candidates=sum(r['candidates'] for r in source_results), both_solved=len(both_solved),
                   paired_candidate_saving=paired[0] / paired[1] if paired[1] else None)
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment002-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    with (folder / 'paired.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2))
    (folder / 'sources.json').write_text(json.dumps(source_results, indent=2))
    print(json.dumps(summary, indent=2))
    print(folder)


if __name__ == '__main__':
    main()
