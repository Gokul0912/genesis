"""Small nonpolynomial discovery screen with a competitive residual-fit search."""

import csv
import itertools
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment002 import combine


ATOMS = ('x', 'y', 1, 2, -1)
UNARY = ('sin', 'exp', 'inv')
TRAIN = np.array(list(itertools.product((-.8, -.25, .2, .75), repeat=2)))
TEST = np.array(list(itertools.product((-1.1, -.55, .05, .48, 1.05), repeat=2)))
BUDGET = 25_000
TOLERANCE = 1e-8


def apply(op, a, b=None):
    with np.errstate(all='ignore'):
        if op == '+':
            return a + b
        if op == '*':
            return a * b
        if op == 'sin':
            return np.sin(a)
        if op == 'exp':
            return np.exp(a)
        return 1 / a


def evaluate(expression, points):
    if expression == 'x':
        return points[:, 0]
    if expression == 'y':
        return points[:, 1]
    if isinstance(expression, int):
        return np.full(len(points), expression, dtype=float)
    op, left, *right = expression
    return apply(op, evaluate(left, points), evaluate(right[0], points) if right else None)


def subtrees(expression):
    if isinstance(expression, tuple):
        yield expression
        for child in expression[1:]:
            yield from subtrees(child)


def valid(values):
    return np.all(np.isfinite(values)) and np.max(np.abs(values)) < 1e8


def error(values, observations):
    return float(np.max(np.abs(values - observations)) / max(1, np.max(np.abs(observations))))


def search(atoms, observations, beam=None, budget=BUDGET):
    """Enumerate by expression cost; optionally retain the best-fitting beam."""
    seen = set()
    levels = {}
    tested = 0
    for size in itertools.count(1):
        level = []
        if size == 1:
            candidates = ((atom, evaluate(atom, TRAIN)) for atom in atoms)
        else:
            unary = (((op, expr), apply(op, values)) for expr, values in levels[size - 1] for op in UNARY)
            binary = ((combine(op, left, right), apply(op, a, b))
                      for split in range(1, size // 2 + 1)
                      for left, a in levels[split] for right, b in levels[size - split]
                      for op in ('+', '*'))
            candidates = itertools.chain(unary, binary)
        for expr, values in candidates:
            tested += 1
            if valid(values):
                if error(values, observations) <= TOLERANCE:
                    return expr, tested
                key = np.round(values, 10).tobytes()
                if key not in seen:
                    seen.add(key)
                    level.append((expr, values))
            if tested >= budget:
                return None, tested
        if not level:
            return None, tested
        if beam is not None:
            level.sort(key=lambda pair: error(pair[1], observations))
            level = level[:beam]
        levels[size] = level


def main():
    rng = random.Random(4905)
    # Evaluator-only hidden reusable mechanisms. The search gets observations.
    mechanisms = [('sin', combine('+', 'x', 'y')),
                  ('exp', combine('*', 'x', 'y')),
                  ('inv', combine('+', 2, combine('*', 'x', 'x')))]
    sources = [combine(op, concept, modifier) for concept in mechanisms
               for op, modifier in (('+', 1), ('+', 2), ('*', 2))]
    counts = Counter()
    source_candidates = 0
    source_success = 0
    start = time.perf_counter()
    for world in sources:
        recovered, tested = search(ATOMS, evaluate(world, TRAIN))
        source_candidates += tested
        if recovered is not None and error(evaluate(recovered, TEST), evaluate(world, TEST)) <= TOLERANCE:
            counts.update(set(subtrees(recovered)))
            source_success += 1
    concepts = tuple(expr for expr in sorted(counts, key=lambda expr: (-counts[expr], repr(expr)))
                     if counts[expr] >= 2)
    source_seconds = time.perf_counter() - start

    targets = []
    seen = {np.round(evaluate(world, TRAIN), 10).tobytes() for world in sources}
    for group in ('related', 'unseen_mechanism'):
        while sum(g == group for g, _ in targets) < 9:
            mechanism = rng.choice(mechanisms) if group == 'related' else (
                rng.choice(UNARY), combine(rng.choice(('+', '*')), 'y', rng.choice((1, 2, 'x', 'y'))))
            world = combine(rng.choice(('+', '*')), mechanism, rng.choice(('x', 'y', -1, 2)))
            data = evaluate(world, TRAIN)
            future = evaluate(world, TEST)
            key = np.round(data, 10).tobytes()
            if not valid(data) or not valid(future) or key in seen:
                continue
            seen.add(key)
            targets.append((group, world))

    rows = []
    for index, (group, world) in enumerate(targets):
        observations = evaluate(world, TRAIN)
        expected = evaluate(world, TEST)
        for name, atoms, beam in (('enumeration', ATOMS, None), ('beam48', ATOMS, 48),
                                  ('genesis', (*ATOMS, *concepts), None)):
            start = time.perf_counter()
            recovered, tested = search(atoms, observations, beam)
            elapsed = time.perf_counter() - start
            exact = recovered is not None and error(evaluate(recovered, TEST), expected) <= TOLERANCE
            rows.append(dict(world=index, group=group, method=name, target=repr(world), recovered=repr(recovered),
                             candidates=tested, seconds=elapsed, heldout_exact=bool(exact)))

    summary = dict(source_success=source_success, source_worlds=len(sources), source_candidates=source_candidates,
                   source_seconds=source_seconds, concepts=list(map(repr, concepts)), budget=BUDGET)
    for group in ('all', 'related', 'unseen_mechanism'):
        summary[group] = {}
        for method in ('enumeration', 'beam48', 'genesis'):
            selected = [r for r in rows if r['method'] == method and (group == 'all' or r['group'] == group)]
            summary[group][method] = dict(exact=sum(r['heldout_exact'] for r in selected), worlds=len(selected),
                                          candidates=sum(r['candidates'] for r in selected), seconds=sum(r['seconds'] for r in selected))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment004-%Y%m%d-%H%M%S-%f')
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
