"""Budgeted concept reuse: probe relevance, then fall back to primitive search."""

import ast
import csv
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment002 import combine
from experiment004 import (ATOMS, BUDGET, TRAIN, TEST, TOLERANCE, apply, error,
                           evaluate, search, subtrees, valid)


def adaptive_search(concepts, observations):
    """Screen small concept neighborhoods within the same total candidate budget."""
    scores = []
    tested = 0
    # Test whether a concept, or a simple transformation of it, explains the data.
    # Every scored prediction counts, including retrieval overhead.
    for concept in concepts:
        values = evaluate(concept, TRAIN)
        neighborhood = [(concept, values)]
        for atom in ATOMS:
            atom_values = evaluate(atom, TRAIN)
            for op in ('+', '*'):
                neighborhood.append((combine(op, concept, atom), apply(op, values, atom_values)))
        best = float('inf')
        for expression, prediction in neighborhood:
            tested += 1
            if valid(prediction):
                residual = error(prediction, observations)
                if residual <= TOLERANCE:
                    return expression, tested, 'direct_reuse'
                best = min(best, residual)
        scores.append((best, concept))

    # Only a close concept earns a bounded additional search. The primitive
    # fallback spends the remaining budget, including failed retrieval work.
    route = 'primitive_fallback'
    if scores:
        residual, concept = min(scores, key=lambda item: item[0])
        if residual <= .15:
            expression, spent = search((*ATOMS, concept), observations, budget=512)
            tested += spent
            if expression is not None:
                return expression, tested, 'guided_reuse'
            route = 'guided_then_fallback'
    expression, spent = search(ATOMS, observations, budget=BUDGET - tested)
    return expression, tested + spent, route


def main():
    rng = random.Random(20261218)
    mechanisms = [('sin', combine('+', 'x', 'y')),
                  ('exp', combine('*', 'x', 'y')),
                  ('inv', combine('+', 2, combine('*', 'x', 'x')))]
    sources = [combine(op, concept, modifier) for concept in mechanisms
               for op, modifier in (('+', 1), ('+', 2), ('*', 2))]
    start = time.perf_counter()
    counts = Counter()
    source_candidates = 0
    for world in sources:
        recovered, tested = search(ATOMS, evaluate(world, TRAIN))
        source_candidates += tested
        if recovered is not None and error(evaluate(recovered, TEST), evaluate(world, TEST)) <= TOLERANCE:
            counts.update(set(subtrees(recovered)))
    concepts = tuple(expr for expr in sorted(counts, key=lambda expr: (-counts[expr], repr(expr))) if counts[expr] >= 2)
    source_seconds = time.perf_counter() - start

    # Exclude prior targets and source functions using their training signatures.
    old = Path(__file__).parent / 'results' / 'experiment004-20261218-161341-706550' / 'paired.csv'
    with old.open(newline='') as handle:
        previous = [ast.literal_eval(row['target']) for row in csv.DictReader(handle)]
    seen = {np.round(evaluate(world, TRAIN), 10).tobytes() for world in (*sources, *previous)}
    targets = []
    for group in ('related', 'unrelated'):
        while sum(g == group for g, _ in targets) < 12:
            if group == 'related':
                concept = rng.choice(mechanisms)
            else:
                concept = (rng.choice(('sin', 'exp', 'inv')), combine(rng.choice(('+', '*')), 'y', rng.choice((1, 2, 'x', 'y'))))
                if concept in mechanisms:
                    continue
            modifier = rng.choice(('x', 'y', -1, 1, 2))
            if rng.random() < .45:
                modifier = combine(rng.choice(('+', '*')), modifier, rng.choice(ATOMS))
            world = combine(rng.choice(('+', '*')), concept, modifier)
            values = evaluate(world, TRAIN)
            future = evaluate(world, TEST)
            key = np.round(values, 10).tobytes()
            if not valid(values) or not valid(future) or key in seen or np.std(values) < 1e-7:
                continue
            seen.add(key)
            targets.append((group, world))

    rows = []
    for index, (group, world) in enumerate(targets):
        observations = evaluate(world, TRAIN)
        expected = evaluate(world, TEST)
        for name in ('primitive', 'unconditional', 'adaptive'):
            start = time.perf_counter()
            if name == 'adaptive':
                recovered, tested, route = adaptive_search(concepts, observations)
            else:
                atoms = ATOMS if name == 'primitive' else (*ATOMS, *concepts)
                recovered, tested = search(atoms, observations)
                route = name
            elapsed = time.perf_counter() - start
            exact = recovered is not None and error(evaluate(recovered, TEST), expected) <= TOLERANCE
            rows.append(dict(world=index, group=group, method=name, target=repr(world), recovered=repr(recovered),
                             route=route, candidates=tested, seconds=elapsed, heldout_exact=bool(exact)))

    summary = dict(seed=20261218, source_candidates=source_candidates, source_seconds=source_seconds,
                   concepts=list(map(repr, concepts)), budget=BUDGET)
    for group in ('all', 'related', 'unrelated'):
        summary[group] = {}
        for method in ('primitive', 'unconditional', 'adaptive'):
            selected = [r for r in rows if r['method'] == method and (group == 'all' or r['group'] == group)]
            summary[group][method] = dict(exact=sum(r['heldout_exact'] for r in selected), worlds=len(selected),
                                          candidates=sum(r['candidates'] for r in selected), seconds=sum(r['seconds'] for r in selected))
    paired = [(row, next(r for r in rows if r['world'] == row['world'] and r['method'] == 'adaptive'))
              for row in rows if row['method'] == 'primitive']
    common = [(base, adaptive) for base, adaptive in paired if base['heldout_exact'] and adaptive['heldout_exact']]
    summary['paired_common_solved'] = len(common)
    summary['paired_candidate_ratio'] = sum(b['candidates'] for b, _ in common) / sum(a['candidates'] for _, a in common)
    summary['adaptive_routes'] = dict(Counter(r['route'] for r in rows if r['method'] == 'adaptive'))
    folder = Path(__file__).parent / 'results' / datetime.now().strftime('experiment005-%Y%m%d-%H%M%S-%f')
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
