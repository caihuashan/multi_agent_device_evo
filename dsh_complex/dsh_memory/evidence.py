"""Join C3 and Wiki evidence by problem, preserving source-qualified identities."""
import json


def _json(value):
    return json.dumps(value, ensure_ascii=False)


def _attempt(record):
    item = {k: record[k] for k in ('delta_id', 'dimension', 'candidate_id', 'round', 'source', 'component', 'paths',
            'stable_success', 'changed_failure', 'unchanged_failure', 'unmatched_parent', 'unmatched_child',
            'mechanism', 'activation', 'n', 'gains', 'losses', 'net', 'behavior_change') if k in record}
    if 'llm_summary' in record:
        item['summary'] = record['llm_summary']['summary']
    if record.get('module_effects'):
        item['modules'] = record['module_effects']
        item.pop('activation', None)  # The per-module view already contains the trigger counts.
    if 'change' in record:
        change = record['change']
        item['change'] = change if len(_json(change)) <= 650 else _json(change)[:645] + ' […]'
    if 'behavior_change' not in record:
        item.update({k:record[k] for k in ('before','after') if k in record})
    return item


def organize(packet):
    """Turn native reader material into one per-problem view. Never copy raw failure rows."""
    if 'problems' in packet:
        return packet
    wiki = packet.get('c4_wiki') or {}
    summary = dict(packet.get('round_statistics', {}))
    for key in ('domain', 'round_id', 'route'):
        if key in packet:
            summary[key] = packet[key]
    if 'top_failure_patterns' in summary:
        summary['failure_distribution'] = summary.pop('top_failure_patterns')
    knowledge = wiki.get('knowledge') or {}
    common = {}
    if knowledge.get('global'):
        common['wiki'] = knowledge['global']
    problems = []
    result = dict(round_summary=summary, problems=problems, global_lessons=common)
    if packet.get('paired_windows'):
        for key in ('paired_windows', 'preferred_module', 'training_trace_selection'):
            if key in packet:
                result[key] = packet[key]
    task_notes = {}
    for g in packet.get('c3_summaries', []):
        if g['dimension'] in ('task', 'task_id'):
            task_notes[g['value']] = g['summary']
        else:
            common.setdefault('summaries', []).append(g)
    # Older snapshots may have only an unattributed aggregate rather than member IDs.
    patterns = [p for p in wiki.get('failure_patterns', []) if p.get('task_ids')]
    failure_ids = [c.get('task_id') for c in packet['comparison'] if c['outcome'] == 'failure']
    if not patterns:
        patterns = [dict(problem_id='P1', task_ids=failure_ids)]
    owners = {}
    controls = {}
    assigned = {}
    for i, pattern in enumerate(patterns, 1):
        p = dict(problem_id=pattern.get('problem_id', f'P{i}'))
        local = knowledge.get('problems', {}).get(p['problem_id'])
        if local:
            p['wiki'] = local
        retrieved = packet.get('retrieved_knowledge', {}).get(p['problem_id'])
        if retrieved:
            p['retrieved_knowledge'] = retrieved
        problems.append(p)
        ids = pattern['task_ids']
        for t in ids:
            owners[t] = p
        if 'mechanism' in pattern:
            p['failure_mechanism'] = {k:pattern[k] for k in ('mechanism','status') if k in pattern}
            p['affected_tasks'] = dict(count=len(ids), task_ids=ids)
        p.update(failure_cases=[], success_cases=[])
        for analysis in pattern.get('analyses', []):
            examples = [t for t in analysis['task_ids'] if t in failure_ids]
            if not examples:
                continue
            p.setdefault('behavioral_difference', []).append(dict(
                failures=examples, trigger=analysis['trigger'], observation=analysis['difference'],
                limits=analysis['limits']))
            for candidate, lesson in analysis['lessons'].items():
                assigned.setdefault(candidate, []).append((p,lesson))
    for pair in wiki.get('contrastive_cases', []):
        p = owners.get(pair['failure'], problems[0])
        p.setdefault('matched_controls', []).append(pair)
        controls.setdefault(pair['success'], p)
    seen = set()
    for case in packet['comparison']:
        t = case.get('task_id')
        owner = owners.get(t) or controls.get(t) or problems[0]
        run = case.get('run_id')
        if run and run in seen:
            continue
        seen.add(run)
        if t in task_notes:
            case['task_summary'] = task_notes.pop(t)
        key = 'failure_cases' if case['outcome'] == 'failure' else 'success_cases'
        owner[key].append(case)
    for page in ([] if knowledge else packet.get('wiki_pages', [])):
        matches = [p for pat,p in zip(patterns,problems) if page.get('topic_id') in pat.get('topic_ids', [])]
        dest = matches[0] if len(matches)==1 else problems[0] if len(problems)==1 else common
        dest.setdefault('domain_knowledge', []).append(page)
    for hit in packet.get('cross_domain_pages', []):
        owners.get(hit.get('target_task_id'), problems[0]).setdefault('transferable_patterns', []).append(hit)
    for name in ('web_content_clues', 'web_structural_patterns'):
        if packet.get(name):
            dest = problems[0] if len(problems) == 1 else common
            dest.setdefault('external_knowledge', {})[name] = packet[name]
    shown = {obs['delta_id'] for group in [common, *problems]
             for card in group.get('wiki', {}).get('intervention', []) for obs in card['observations']}
    history = packet.get('stream_delta', []) + packet.get('pareto_delta', [])
    for rec in sorted(history or packet.get('c3_interventions', []), key=lambda r: r.get('round', 0)):
        candidate = rec.get('delta_id', rec['candidate_id'])
        matches = assigned.get(candidate, [])
        dest = matches[0][0] if len(matches) == 1 else common
        item = _attempt(rec)
        if candidate in shown:
            # Keep the original edit and C3 analysis next to the aggregated K4 evidence.
            item = {k: item[k] for k in ('delta_id', 'source', 'dimension', 'change', 'summary') if k in item}
        if matches:
            item['interpretations'] = [dict(problem_id=p['problem_id'], lesson=lesson) for p,lesson in matches]
        dest.setdefault('historical_attempts', []).append(item)
    if not knowledge and wiki.get('intervention_lessons'):
        common['intervention_trends'] = [{k:v for k,v in page.items() if k not in ('examples','limits','page_type')}
                                         for page in wiki['intervention_lessons']]
    return result
