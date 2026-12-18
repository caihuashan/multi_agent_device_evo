"""Route current training cases through compiled domain pages and observable failures."""
from collections import Counter, defaultdict
import re


def _terms(text):
    words = re.findall(r'[a-z][a-z0-9_]{2,}|[\u4e00-\u9fff]', str(text).lower())
    return set(words) - {'the', 'with', 'and', 'for', 'from', 'task', 'that', 'this', 'use', 'not'}


def _signal(row):
    step = row.get('key_step') or {}
    feedback = row.get('verifier') or ''
    error = re.search(r'\b[A-Za-z]+(?:Error|Exception)\b', feedback)
    if error:
        return error.group()
    if feedback and not feedback.startswith('Exact final answer'):
        # Normalize varying paths, values and IDs so comparable failures can meet.
        label = re.sub(r'[\d.]+|/[^ ]+|["\x27][^"\x27]*["\x27]', ' ', feedback.splitlines()[0])
        label = ' '.join(label.split()[:7]).strip(' :;')
        if len(label) >= 5:
            return label
    observation = step.get('observation') or ''
    error = re.search(r'\b[A-Za-z]+(?:Error|Exception)\b', observation)
    return error.group() if error else (step.get('tool') or 'unclassified') + ' / failed evaluation'


def intervention_pages(history):
    by_path = defaultdict(list)
    for rec in history:
        for path in rec['paths'] or [rec['component']]:
            by_path[rec.get('source', 'D_pareto'), path].append(rec)
    pages = []
    for (source, path), records in by_path.items():
        best = max(records, key=lambda r: r['net'])
        worst = min(records, key=lambda r: r['net'])
        outcomes = Counter('gain' if r['net'] > 0 else 'loss' if r['net'] < 0 else 'tie' for r in records)
        active = [r['activation']['by_path'][path] for r in records
                  if path in (r.get('activation') or {}).get('by_path', {})
                  and r['activation']['by_path'][path].get('observed_tasks', 1)]
        effect = 'mixed or inconclusive'
        if active and not any(a['tasks'] for a in active):
            effect = 'no activation observed'
        elif active and not any(a['gains'] for a in active):
            effect = 'activation observed without a recovered task'
        elif outcomes['gain'] == len(records):
            effect = 'net gains on every observed comparison'
        elif outcomes['loss'] == len(records):
            effect = 'net losses on every observed comparison'
        pages.append(dict(
            page_type='intervention', source=source, path=path, trials=len(records),
            effect=effect, outcomes=dict(outcomes), gains=sum(r['gains'] for r in records), losses=sum(r['losses'] for r in records),
            examples=[dict(candidate_id=r['candidate_id'], delta_id=r.get('delta_id', r['candidate_id']),
                           mechanism=r['mechanism'][:280], summary=r.get('llm_summary', {}).get('summary', '')[:320],
                           net=r['net'])
                      for r in (best, worst)][:1 if best is worst else 2],
            limits='Paired observations only. Edits, parents and execution randomness may differ.'))
    return pages


def build_routes(report, history, limit, proposer=None):
    """Partition failures once. Reserve alternative and shared evidence for larger budgets."""
    from .wiki_synthesis import synthesis
    rows = {r['task_id']: r for r in report['overview']}
    wiki = report['wiki']
    pages = wiki['pages']
    topics = defaultdict(set)
    for key, page in pages.items():
        for tid in page['task_ids']:
            topics[tid].add(key)
    groups = defaultdict(list)
    success = sorted(t for t, row in rows.items() if row['outcome'] == 'success')
    words = {t: _terms(r.get('goal', '')) for t, r in rows.items()}

    def match(t, s):
        return (bool(topics[t] & topics[s]),
                bool(rows[t].get('group')) and rows[t]['group'] == rows[s].get('group'),
                len(words[t] & words[s]) / max(1, len(words[t] | words[s])))

    for tid, row in rows.items():
        if row['outcome'] != 'failure':
            continue
        symptom = _signal(row)
        observed = _terms(symptom + ' ' + str(row.get('verifier', '')))
        def relevance(key):
            page = pages[key]
            terms = _terms(page.get('problem_signature', '') + ' ' + page.get('title', ''))
            return (len(observed & terms), page.get('status') == 'verified', -len(page['task_ids']), key)
        key = max(topics[tid], key=relevance, default=None)
        if key and relevance(key)[0] == 0:
            key = None
        groups[(key, None if key else symptom)].append(tid)

    analyses = synthesis(report, history, proposer, groups, success, match) if proposer and groups else []
    assigned = set()
    buckets = {}
    for item in analyses:
        ids = item['task_ids']
        assigned.update(ids)
        key = item['mechanism'].casefold()
        bucket = buckets.setdefault(key, dict(mechanism=item['mechanism'], status='hypothesis',
                                              task_ids=[], analyses=[]))
        bucket['task_ids'].extend(ids)
        bucket['analyses'].append(item)
    patterns = list(buckets.values())
    for (topic, symptom), tasks in groups.items():
        remaining = sorted(set(tasks) - assigned)
        if remaining:
            patterns.append(dict(mechanism=pages[topic]['problem_signature'] if topic else symptom,
                                 status=pages[topic]['status'] if topic else 'observed_symptom',
                                 task_ids=remaining, analyses=[]))
    patterns.sort(key=lambda p: (-len(p['task_ids']), p['mechanism'], min(p['task_ids'])))
    contrasts, batches = [], []
    for i, pattern in enumerate(patterns, 1):
        ids = sorted(pattern['task_ids'])
        pattern.update(problem_id=f'P{i}', count=len(ids), page_type='failure_pattern',
                       topic_ids=sorted(set().union(*(topics[t] for t in ids))))
        offset = (report['round_id'] - 1) * 6 % len(ids)
        ordered = ids[offset:] + ids[:offset]
        batches.append([ordered[j:j+6] for j in range(0, len(ids), 6)])
        for tid in ids:
            if not success:
                break
            preferred = next((a['controls'] for a in pattern['analyses'] if tid in a['task_ids']), [])
            control = max(preferred or success, key=lambda s: match(tid,s))
            contrasts.append(dict(failure=tid, success=control, shared_topic=match(tid,control)[0],
                                  same_group=match(tid,control)[1]))
    wiki.update(failure_patterns=patterns, contrastive_cases=contrasts,
                intervention_lessons=intervention_pages(history))
    windows = []
    def add(indices, batch, mode):
        preferred = [c['success'] for c in contrasts if c['failure'] in batch]
        controls = sorted(success, key=lambda s: (preferred.count(s), max(match(t,s) for t in batch)), reverse=True)
        windows.append(dict(title=f"Training evidence {report['round_id']}.{len(windows)+1}",
                            rationale=' | '.join(patterns[i]['mechanism'] for i in indices),
                            task_ids=batch, protect_task_ids=controls[:3], route=mode))
    if not patterns or not limit:
        return []
    shared = limit >= 3 and len(patterns) >= 2
    alternate = limit >= 5
    focus = min(len(patterns), limit - int(shared) - int(alternate))
    for i in range(focus):
        add([i], batches[i][0], 'focus')
    # Exhaust additional examples before reusing a window for a different intervention.
    spare = limit - len(windows) - int(shared)
    choices = [(i,b) for j in range(1, max(map(len,batches)))
               for i, group in enumerate(batches[:focus]) for b in group[j:j+1]]
    for slot in range(spare):
        i, batch = choices[slot] if slot < len(choices) else (slot % focus, batches[slot % focus][0])
        add([i], batch, 'alternative')
    if shared:
        indices = list(range(min(6,len(patterns))))
        add(indices, [batches[i][0][0] for i in indices], 'cross_problem')
    return windows


def routed_evidence(wiki, selection):
    tasks = set(selection['task_ids'])
    patterns = []
    for p in wiki['failure_patterns']:
        if tasks.intersection(p['task_ids']):
            item = {k:v for k,v in p.items() if k != 'analyses'}
            item['analyses'] = [a for a in p['analyses'] if tasks.intersection(a['task_ids'])]
            patterns.append(item)
    contrasts = [c for c in wiki['contrastive_cases'] if c['failure'] in tasks
                 and c['success'] in selection['protect_task_ids']]
    words = _terms(selection['rationale'])
    lessons = sorted(wiki['intervention_lessons'],
                     key=lambda p: len(words & _terms(p['examples'])), reverse=True)
    return dict(failure_patterns=patterns, contrastive_cases=contrasts, intervention_lessons=lessons[:4])
