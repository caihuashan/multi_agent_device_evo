"""Compile and retrieve the four internal knowledge types as a single C4 treatment."""
from collections import defaultdict
import hashlib
import json

from .profiles import CONTRACTS, by_revision, model_stats, observe
from .proposal_wiki import _terms

KINDS = ('task', 'model', 'harness', 'intervention')
SCHEMA = 'dsh.c4/v1'


def _id(kind, key):
    return kind + '_' + hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def _card(kind, key, title, conditions, knowledge, limits, evidence, *, problems=(),
          counter=(), status='hypothesis', **more):
    return dict(id=_id(kind, key), type=kind, source='internal', title=title,
                conditions=conditions, knowledge=knowledge, limits=limits, status=status,
                evidence=list(dict.fromkeys(evidence)), counterevidence=list(dict.fromkeys(counter)),
                problem_ids=list(problems), **more)


def _task_cards(report):
    wiki = report['wiki']
    patterns = wiki['failure_patterns']
    for key, page in wiki['pages'].items():
        clues = [wiki['clues'][cid] for cid in page.get('members', []) if cid in wiki.get('clues', {})]
        refs = [r for c in clues for r in c['evidence']]
        counters = [*page.get('counterexample_refs', []), *(r for c in clues for r in c['counterevidence'])]
        if not refs:
            continue
        yield _card('task', key, page['title'], page['applicable_conditions'], page['observed_approaches'],
                    page['limits'], refs, counter=counters, status=page['status'], topic_id=key,
                    verification=page['acceptance_conditions'], support_tasks=len(set(page['task_ids'])),
                    problems=[p['problem_id'] for p in patterns if key in p['topic_ids']])
    runs = {r['task_id']: r['run_id'] for r in report['overview']}
    for pattern in patterns:
        # A single symptom is a lead, never a verified general rule.
        analyses = pattern['analyses']
        controls = {t for a in analyses for t in a['controls']}
        refs = [runs[t] for t in pattern['task_ids']] + [runs[t] for t in sorted(controls)]
        def merge(field):
            return ' '.join(dict.fromkeys(a[field] for a in analyses))[:450]
        yield _card('task', [report['round_id'], pattern['problem_id']], pattern['mechanism'],
                    merge('trigger') or 'Current training failures only',
                    merge('difference') or 'Observed symptom only. The underlying cause is unresolved.',
                    merge('limits') or 'No grounded behavioral contrast.', refs,
                    problems=[pattern['problem_id']], support_tasks=len(pattern['task_ids']),
                    matched_successes=len(controls))


def _model_cards(report, profiles, rows):
    current = profiles[-1]
    revision = current['revision']
    grouped = by_revision(profiles)
    stats = current['model']
    yield _card('model', 'executor', 'Observed executor behavior', 'Training sweeps by revision',
                f"{stats['passed']} of {stats['tasks']} passed this round. "
                f"{stats['failed_without_tool_error']} failed without a recorded tool error.",
                'Counts are task runs. A later successful call is not proof of task recovery. '
                'Task difficulty and the active harness confound model attribution.',
                [r for p in profiles for r in p['evidence']], statistics=stats, by_revision=grouped,
                revision=revision, examples=current['examples'])
    for p in report['wiki']['failure_patterns']:
        subset = [rows[t] for t in p['task_ids'] if t in rows]
        if not subset:
            continue
        stats = model_stats(subset)
        yield _card('model', [current['round'], p['problem_id']], p['mechanism'],
                    'Current failures in this group only',
                    f"{stats['with_tool_errors']} of {len(subset)} had a tool error. "
                    f"{stats['same_tool_succeeded_later']} later completed a call to the same tool.",
                    'This failure-only subset does not measure general model ability.',
                    [r['run'] for r in subset], problems=[p['problem_id']], revision=revision, statistics=stats)


def _harness_cards(report, profiles):
    current = profiles[-1]
    hints = defaultdict(set)
    for g in report['groups']:
        if g['dimension'] in ('task', 'task_id'):
            for f in g['llm_summary'].get('findings', []):
                hints[f.get('target_component')].add(g['value'])
    for name, stats in current['harness'].items():
        capability, limits = CONTRACTS[name]
        relevant = [p['problem_id'] for p in report['wiki']['failure_patterns']
                    if hints[name].intersection(p['task_ids'])]
        history = [dict(round=p['round'], revision=p['revision'], **p['harness'][name])
                   for p in profiles if name in p['harness']]
        yield _card('harness', name, name, 'Native resource contract and observed training use',
                    capability, limits, ['resource/' + name, *current['evidence']], component=name,
                    problems=relevant, revision=current['revision'], statistics=stats,
                    usage_history=history, status='documented')


def _intervention_cards(report, history):
    links = defaultdict(list)
    for pattern in report['wiki']['failure_patterns']:
        for analysis in pattern['analyses']:
            for ref, lesson in analysis['lessons'].items():
                links[ref].append((pattern['problem_id'], pattern['mechanism'], lesson))
    groups = defaultdict(list)
    for rec in history:
        if not rec.get('n') or not rec.get('delta_id'):
            continue
        ref = rec['delta_id']
        # Group related strategies by the target problem. Never combine the two populations.
        target = (links[ref][0][1] if links[ref] else rec.get('direction') or rec.get('mechanism')
                  or rec['component'])
        groups[' '.join(target.casefold().split()), rec['source']].append(rec)
    for (target, source), comparisons in groups.items():
        observations = []
        for r in comparisons:
            obs = {k: r[k] for k in ('delta_id', 'round', 'component', 'n', 'gains', 'losses', 'net',
                                    'changed_failure', 'unchanged_failure', 'token_pairs', 'token_delta') if k in r}
            obs.update(strategy=r.get('mechanism', '')[:220], paths=r.get('paths', []),
                       co_changed=len(r.get('paths', [])) > 1,
                       activation=[dict(path=m['path'], op=m.get('op'), counts=m.get('activation'))
                                   for m in r.get('module_effects', [])],
                       behavior=r.get('behavior_change', {}), interpretation=r.get('llm_summary', {}).get('summary', '')[:280])
            observations.append(obs)
        refs = [r['delta_id'] for r in comparisons]
        negatives = [r['delta_id'] for r in comparisons if r['losses']]
        wins = sum(r['net'] > 0 for r in comparisons)
        yield _card('intervention', [target, source], target[:220], source,
                    f'{wins} of {len(comparisons)} comparisons had net gains. '
                    f'{len(negatives)} included regressions.',
                    'Paired associations only. Overlapping tasks, co-edits and selection may confound effects.',
                    refs, counter=negatives, status='contested' if negatives else 'hypothesis',
                    problems=sorted({p for ref in refs for p, _, _ in links[ref]}),
                    components=sorted({r['component'] for r in comparisons}),
                    population=source, comparisons=observations,
                    statistics=dict(comparisons=len(comparisons), net_positive=wins,
                                    with_regressions=len(negatives)))


def _compact(card):
    """Bound each knowledge entry. Complete references and counts live in the snapshot."""
    item = {k: card[k] for k in ('id', 'title', 'conditions', 'knowledge', 'limits', 'status',
            'component', 'statistics', 'support_tasks', 'matched_successes', 'verification', 'population',
            'components', 'interpretation') if k in card}
    item['evidence'] = card['evidence'][:3]
    item['counterevidence'] = card['counterevidence'][:3]
    if card.get('by_revision'):
        revisions = card['by_revision']
        item['revisions'] = ([revisions[0]] if len(revisions) > 2 else []) + revisions[-2:]
    if 'comparisons' in card:
        rows = card['comparisons']
        chosen = [max(rows, key=lambda r: r['net']), min(rows, key=lambda r: r['net']), rows[-1]]
        item['observations'] = []
        for row in {r['delta_id']: r for r in chosen}.values():
            view = {k: v for k, v in row.items() if k not in ('activation', 'behavior', 'paths', 'interpretation')}
            view['activation'] = []
            for a in row['activation'][:3]:
                counts = a['counts'] or {}
                activation = dict(path=a['path'], op=a['op'], tasks=None)
                if counts.get('observed_tasks'):
                    activation.update({k: counts[k] for k in ('side', 'observed_tasks', 'tasks', 'gains',
                                       'losses', 'successful_calls_on_tasks') if k in counts})
                view['activation'].append(activation)
            view['behavior_change'] = {
                k: dict(sorted(changes.items(), key=lambda pair: -abs(pair[1]))[:3])
                for k, changes in row['behavior'].items() if changes}
            item['observations'].append(view)
    return item


def _score(card, text):
    return len(_terms(text) & _terms([card['title'], card['knowledge'], card['conditions'],
                                       card.get('components', [])]))


def retrieve(knowledge, routed, pages):
    """Assign each selected card once, locally when possible, globally when shared."""
    result = {'global': {}, 'problems': {}}
    patterns = routed['failure_patterns']
    ids = {p['problem_id'] for p in patterns}
    query = ' '.join(p['mechanism'] for p in patterns)
    topics = {p.get('topic_id') for p in pages}
    for kind in KINDS:
        def rank(card):
            return (bool(ids.intersection(card['problem_ids'])), card.get('topic_id') in topics,
                    _score(card, query), bool(card.get('statistics', {}).get('installed')),
                    card.get('comparisons', [{}])[-1].get('round', 0))
        cards = sorted(knowledge[kind], key=rank, reverse=True)
        if kind == 'intervention':
            cards = [c for c in cards if not c['problem_ids'] or ids.intersection(c['problem_ids'])
                     or _score(c, query)]
            # Retain the best match from each population even after many rejected edits.
            first = {}
            for c in cards:
                first.setdefault(c['population'], c)
            cards = (list(first.values()) + [c for c in cards if c is not first[c['population']]])[:4]
        for card in cards:
            matches = ids.intersection(card['problem_ids'])
            if kind == 'task' and card.get('topic_id') and card['topic_id'] not in topics:
                continue
            if kind in ('task', 'model') and card['problem_ids'] and not matches and not card.get('topic_id'):
                continue
            group = (result['problems'].setdefault(next(iter(matches)), {}) if len(matches) == 1
                     else result['global'])
            group.setdefault(kind, []).append(_compact(card))
    return result


def compile_knowledge(home, report, history, rows, parent, scope, previous, analyzer, *, interpretation=True):
    """Refresh one snapshot from cumulative C3 evidence and the current training cutoff."""
    from .knowledge_synthesis import interpret

    number = report['round_id']
    profiles = list(previous.get('profiles', []))
    if previous and (previous.get('scope') != scope or previous.get('round') != number - 1):
        raise ValueError('C4 requires consecutive rounds for the same executor and domain')
    if rows:
        expected = {r['task_id']: r['run_id'] for r in report['overview']}
        if ({tid: r['run'] for tid, r in rows.items()} != expected
                or any(r['round'] != number for r in rows.values())):
            raise ValueError('C4 evidence and training sweep differ')
    profiles.append(observe(rows, parent.draft.parts, parent.bundle_digest, number, scope['retrieval_mode']))
    result = dict(schema=SCHEMA, scope=scope, round=number, profiles=profiles,
                  task=list(_task_cards(report)), model=list(_model_cards(report, profiles, rows)),
                  harness=list(_harness_cards(report, profiles)),
                  intervention=list(_intervention_cards(report, history)))
    audit = dict(counts={k: len(result[k]) for k in KINDS}, mode='statistics',
                 interpretation_enabled=interpretation, requested=0, interpreted=0)
    if not interpretation:
        audit['reason'] = 'disabled'
    elif rows and analyzer:
        recent = sorted(result['intervention'], key=lambda c: c['comparisons'][-1]['round'], reverse=True)
        snapshots = result['model'][:4] + result['harness'] + recent[:6]
        cards = {c['id']: c for c in snapshots}
        payload = dict(scope=scope, round=number,
                       tasks=[_compact(c) for c in sorted(result['task'], key=lambda c: -c['support_tasks'])[:6]],
                       cards=[dict(type=c['type'], **_compact(c)) for c in snapshots],
                       context=[dict(dimension=g['dimension'], summary=g['llm_summary']['summary'][:360])
                                for g in report['groups'] if (g['dimension'] == 'round' and g['value'] == number) or
                                (g['dimension'] == 'harness' and g['value'] == parent.bundle_digest)])
        for view in payload['cards']:
            card = cards[view['id']]
            if card.get('usage_history'):
                view['usage_history'] = card['usage_history'][-3:]
            if card.get('examples'):
                view['examples'] = card['examples']
        audit.update(interpret(home, analyzer, payload, cards))
    else:
        audit['reason'] = 'no_rows' if not rows else 'no_analyzer'
    result['audit'] = audit
    return result
