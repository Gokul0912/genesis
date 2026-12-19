"""Random expression transfer compared with direct polynomial reconstruction."""

import csv
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import sympy as sp

from experiment002 import PRIMITIVES, TRAIN, TEST, BUDGET, combine, evaluate, search, subexpressions


x, y = sp.symbols('x y')


def symbolic(expression):
    if not isinstance(expression, tuple):
        return sp.sympify(expression, locals={'x': x, 'y': y})
    op, left, right = expression
    a, b = symbolic(left), symbolic(right)
    return a + b if op == '+' else a * b


def random_expression(rng, atoms, leaves):
    if leaves == 1:
        return rng.choice(atoms)
    split = rng.randrange(1, leaves)
    return combine(rng.choice(('+', '*')), random_expression(rng, atoms, split),
                   random_expression(rng, atoms, leaves - split))


def polynomial_solver():
    """Fit all bivariate terms up to degree four in each variable exactly."""
    powers = [(a, b) for a in range(5) for b in range(5)]
    matrix = sp.Matrix([[int(i) ** a * int(j) ** b for a, b in powers] for i, j in TRAIN])
    inverse = matrix.inv()

    def solve(observations):
        coefficients = inverse * sp.Matrix([int(value) for value in observations])
        polynomial = sum(c * x ** a * y ** b for c, (a, b) in zip(coefficients, powers))
        return sp.factor(polynomial)

    return solve


def main():
    rng = random.Random(4905)
    a = combine('+', 'x', 'y')
    b = combine('*', a, a)
    c = combine('+', combine('*', 'x', 'y'), 1)
    sources = [combine(op, concept, modifier)
               for concept in (b, c) for op, modifier in (('+', 1), ('+', 2), ('*', 2), ('+', -1))]
    start = time.perf_counter()
    counts = Counter()
    source_cost = 0
    for world in sources:
        recovered, tested = search(PRIMITIVES, evaluate(world, TRAIN))
        if recovered is None or sp.expand(symbolic(recovered) - symbolic(world)) != 0:
            raise RuntimeError('Source law was not recovered')
        counts.update(set(subexpressions(recovered)))
        source_cost += tested
    concepts = tuple(expr for expr in sorted(counts, key=lambda expr: (-counts[expr], repr(expr)))
                     if counts[expr] >= 2)
    source_seconds = time.perf_counter() - start

    # Generate distinct equations with a fixed seed, before running either search.
    # Related worlds explicitly contain a source-family concept. Unrelated
    # worlds come from primitive expressions without intentional reuse.
    seen = {sp.expand(symbolic(world)) for world in (*sources, *concepts)}
    targets = []
    for group in ('related', 'primitive_random'):
        accepted = 0
        while accepted < 12:
            world = random_expression(rng, PRIMITIVES, rng.randint(4, 7))
            if group == 'related':
                world = combine(rng.choice(('+', '*')), rng.choice((b, c)), world)
            polynomial = sp.expand(symbolic(world))
            if polynomial in seen or not polynomial.has(x, y):
                continue
            # Keep the task representable by the interpolation baseline.
            if any(degree > 4 for degree in sp.Poly(polynomial, x, y).degree_list()):
                continue
            seen.add(polynomial)
            targets.append((group, world, polynomial))
            accepted += 1

    start = time.perf_counter()
    solve = polynomial_solver()
    polynomial_setup_seconds = time.perf_counter() - start
    rows = []
    for index, (group, world, truth) in enumerate(targets):
        observations = evaluate(world, TRAIN)
        for method in ('enumeration', 'genesis', 'polynomial_factor'):
            start = time.perf_counter()
            if method == 'polynomial_factor':
                recovered = solve(observations)
                candidates = None
                predicted = recovered
            else:
                atoms = PRIMITIVES if method == 'enumeration' else (*PRIMITIVES, *concepts)
                expression, candidates = search(atoms, observations, BUDGET)
                recovered = expression
                predicted = symbolic(expression) if expression is not None else None
            elapsed = time.perf_counter() - start
            exact = predicted is not None and sp.expand(predicted - truth) == 0
            heldout_exact = predicted is not None and all(
                predicted.subs({x: int(i), y: int(j)}) == int(value)
                for (i, j), value in zip(TEST, evaluate(world, TEST))
            )
            rows.append(dict(world=index, group=group, method=method, target=str(truth),
                             recovered=str(recovered), candidates=candidates, seconds=elapsed,
                             exact=bool(exact), heldout_exact=bool(heldout_exact)))

    summary = dict(seed=4905, source_candidates=source_cost, source_seconds=source_seconds,
                   polynomial_setup_seconds=polynomial_setup_seconds, concepts=list(map(repr, concepts)))
    for group in ('all', 'related', 'primitive_random'):
        summary[group] = {}
        for method in ('enumeration', 'genesis', 'polynomial_factor'):
            selected = [r for r in rows if r['method'] == method and (group == 'all' or r['group'] == group)]
            summary[group][method] = dict(exact=sum(r['exact'] for r in selected), worlds=len(selected),
                                          heldout_exact=sum(r['heldout_exact'] for r in selected),
                                          seconds=sum(r['seconds'] for r in selected),
                                          candidates=sum(r['candidates'] for r in selected) if method != 'polynomial_factor' else None)
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment003-%Y%m%d-%H%M%S-%f')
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
