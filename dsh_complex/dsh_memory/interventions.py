"""Shared parent/child comparisons for stream_delta and pareto_delta."""
from collections import Counter
import hashlib
import json
import re
from pathlib import Path
import tempfile


def _activity(row, parts):
    """Count observable actions separately from the outcome and resource installation."""
    guards = (parts.get('hooks') or {}).get('preToolGuards', {})
    calls = Counter()
    events = Counter()
    for step in row['parsed']['steps']:
        tool = step.get('tool') or step.get('tool_name')
        if not tool:
            continue
        calls[tool] += 1
        if tool in guards and step.get('is_error') and guards[tool]['message'] in step.get('output_excerpt', ''):
            events['hooks/guard/' + tool] += 1
        ok = not step.get('is_error') and step.get('result_seq', True) is not None
        if ok:
            events['success/' + tool] += 1
        if tool in ('skill', 'res_memory'):
            args = step.get('target_hint') or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if isinstance(args, dict):
                if tool == 'skill' and isinstance(args.get('name'), str) and args['name'] in (parts.get('skill') or {}):
                    events['attempt/skill/' + args['name']] += 1
                    if ok:
                        events['skill/' + args['name']] += 1
                if tool == 'res_memory' and isinstance(args.get('id'), str) and args['id'] in (parts.get('memory') or {}):
                    events['attempt/memory/' + str(args['id'])] += 1
                    if ok:
                        events['memory/' + str(args['id'])] += 1
        path = None
        if tool.startswith('diag_'):
            path = 'tool/diagnostic/' + tool
        elif tool.startswith('res_') and tool not in ('res_memory', 'res_search'):
            path = 'tool/lookup/' + tool
        elif tool.startswith('subagent_'):
            path = 'subagents/' + tool[9:]
        if path:
            events['attempt/' + path] += 1
            if ok:
                events[path] += 1
        if step.get('workflow_blocked'):
            events['workflow/block'] += 1
    raw_rows = row.get('raw_trajectory') or []
    children = {r.get('session_id', r.get('session')) for r in raw_rows
                if (r.get('event') or {}).get('type') == 'subagent/descriptor'}
    workflow = parts.get('workflow') or {}
    start = workflow.get('start') or workflow.get('initial')
    phase, pending = None, {}
    for raw in raw_rows:
        if raw.get('session_id', raw.get('session')) in children:
            continue
        event = raw.get('event') or {}
        data = event.get('data') or {}
        if event.get('type') == 'turn/start':
            phase = start
            pending.clear()
            if phase:
                events['workflow/phase/' + phase] += 1
        elif phase and event.get('type') == 'tool/call':
            pending[data['callId']] = data['name']
        elif phase and event.get('type') == 'tool/result' and event.get('surfaceOp') in (None, 'append'):
            for result in data.get('message', {}).get('content', []):
                tool = pending.pop(result.get('toolCallId'), None)
                dest = workflow['phases'][phase].get('onSuccess', {}).get(tool)
                if dest and not result.get('isError'):
                    phase = dest
                    events['workflow/phase/' + phase] += 1
        if event.get('type') == 'compaction/prune':
            events['policy/pruning'] += 1
        if event.get('type') != 'user/message':
            continue
        plugin = (data.get('source') or {}).get('plugin') or ''
        if plugin.startswith('hook-trigger:'):
            events['hooks/trigger/' + plugin.split(':', 1)[1]] += 1
        elif plugin == 'hook-stop-gate':
            events['hooks/stopGate'] += 1
        elif plugin == 'resource-recall':
            events['policy/retrieval'] += 1
    return calls, events


def _signals(steps):
    """Score only observable tool behavior. A retry is not proof of task recovery."""
    failed, seen = set(), set()
    repeated = recovered = False
    for step in steps:
        tool = step.get('tool') or step.get('tool_name')
        if not tool:
            continue
        if step.get('is_error'):
            failed.add(tool)
            args = step.get('target_hint', step.get('tool_args'))
            if args is not None:
                signature = (tool, json.dumps(args, sort_keys=True))
                repeated |= signature in seen
                seen.add(signature)
        elif tool in failed and step.get('result_seq') is not None:
            recovered = True
    return dict(error=bool(failed), retried_successfully=recovered, repeated_failed_call=repeated,
                blocked=any(s.get('workflow_blocked') for s in steps))


def _read(candidate, phase, archive):
    expected = None
    if phase == 'pareto':
        results = candidate.pareto_summary.results
        expected = {r.task_id: r for r in results}
        if len(expected) != len(results):
            raise ValueError('Duplicate D_pareto task')
    rows = {}
    with Path(archive).open() as data:
        for line in data:
            row = json.loads(line)
            result = row['eval_result']
            tid = row['task']['task_id']
            split = row['task'].get('split')
            if (row['phase'] != phase or split not in (('train',) if phase == 'stream' else ('val', 'train'))
                    or tid in rows or result['task_id'] != tid or type(result['passed']) is not bool
                    or row['candidate_id'] != candidate.candidate_id or row['bundle_digest'] != candidate.bundle_digest
                    or (expected is not None and (tid not in expected or result['run_id'] != expected[tid].run_id
                                                  or result['passed'] is not expected[tid].passed))):
                raise ValueError(f'D_{phase} trajectory does not match its completed sweep')
            calls, events = _activity(row, candidate.draft.parts)
            steps = row['parsed']['steps']
            # Compare normalized failure signatures locally. Never export verifier strings to the model.
            errors = [(s.get('tool') or s.get('tool_name'), s.get('output_excerpt', ''))
                      for s in steps if s.get('is_error')]
            signature = json.dumps([errors, row['parsed'].get('verifier_summary'), result.get('error')])
            signature = re.sub(r'0x[0-9a-fA-F]+|\b\d+(?:\.\d+)?\s*(?:ms|seconds?)\b', '#', signature)
            actions = [dict(tool=s.get('tool') or s.get('tool_name'), error=bool(s.get('is_error')),
                            blocked=bool(s.get('workflow_blocked'))) for s in steps if s.get('tool') or s.get('tool_name')]
            rows[tid] = dict(run=result['run_id'], passed=result['passed'], calls=calls, events=events,
                             round=row['round_idx'], signature=hashlib.sha256(signature.encode()).digest(), actions=actions[-8:],
                             captured=any(r.get('event') for r in row.get('raw_trajectory') or []),
                             signals=_signals(steps),
                             tokens=result.get('total_tokens') if result.get('usage_known') else None)
    if not rows or (expected is not None and rows.keys() != expected.keys()) or len({r['round'] for r in rows.values()}) != 1:
        raise ValueError(f'Incomplete or mixed-round D_{phase} sweep')
    return rows


def _behavior(rows):
    calls, successes, activations = Counter(), Counter(), Counter()
    for item in rows.values():
        calls.update(item['calls'])
        for key in item['events']:
            if key.startswith('success/'):
                successes[key[8:]] += 1
            else:
                activations[key] += 1
    return dict(tool_calls=dict(calls), tasks_with_successful_call=dict(successes),
                tasks_with_event=dict(activations))


def _outcome(a, b):
    if a['passed']:
        return 'stable_success' if b['passed'] else 'losses'
    if b['passed']:
        return 'gains'
    return 'changed_failure' if a['signature'] != b['signature'] else 'unchanged_failure'


def _behavior_change(before, after):
    changes = {}
    for name, old in before.items():
        new = after[name]
        changes[name] = {key: new.get(key, 0) - old.get(key, 0) for key in sorted(old.keys() | new.keys())
                         if new.get(key, 0) != old.get(key, 0)}
    return changes


def _module_effects(changes, pairs):
    def tally(active):
        counts = Counter(p['outcome'] for p in active)
        return dict(tasks=len(active), gains=counts['gains'], losses=counts['losses'],
                    stable_success=counts['stable_success'], changed_failure=counts['changed_failure'],
                    unchanged_failure=counts['unchanged_failure'])

    modules, by_path, active_tasks = [], {}, set()
    for change in changes:
        path = change['path']
        removed = change.get('op') == 'removed'
        side = 'parent_events' if removed else 'events'
        callable_path = path.startswith(('skill/', 'memory/', 'tool/diagnostic/', 'tool/lookup/', 'subagents/'))
        observable = callable_path or path.startswith(('hooks/guard/', 'hooks/trigger/', 'workflow/phase/')) or path in (
            'hooks/stopGate', 'policy/pruning', 'policy/retrieval')
        activation = None
        if observable:
            key = 'attempt/' + path if callable_path else path
            requires_raw = not callable_path and not path.startswith('hooks/guard/')
            capture = 'parent_captured' if removed else 'captured'
            observed = [p for p in pairs if not requires_raw or p[capture]]
            active = [p for p in observed if p[side][key]]
            active_tasks.update(p['task_id'] for p in active)
            activation = dict(**tally(active), observed_tasks=len(observed), side='parent' if removed else 'child',
                              successful_calls_on_tasks=sum(bool(p[side][path]) for p in active) if callable_path else None,
                              parent_tasks=sum(bool(p['parent_events'][key]) for p in pairs),
                              child_tasks=sum(bool(p['events'][key]) for p in pairs))
            by_path[path] = activation
        modules.append(dict(path=path, op=change.get('op'), installed=not removed, activation=activation,
                            attribution='co_changed' if len(changes) > 1 else 'observational'))
    total = dict(observed_paths=list(by_path), by_path=by_path,
                 **tally([p for p in pairs if p['task_id'] in active_tasks])) if by_path else None
    return modules, total


def _compare(phase, number, baseline, current, parent, child, proposal):
    if (any(r['round'] != number for r in current.values())
            or any(r['round'] >= number for r in baseline.values())
            or (phase == 'stream' and any(r['round'] != number - 1 for r in baseline.values()))
            or (phase == 'pareto' and baseline.keys() != current.keys())):
        raise ValueError(f'D_{phase} parent/child cutoffs or task sets differ')
    shared = sorted(baseline.keys() & current.keys())
    pairs = []
    for tid in shared:
        a, b = baseline[tid], current[tid]
        pairs.append(dict(task_id=tid, parent_run=a['run'], candidate_run=b['run'],
                          before=a['passed'], after=b['passed'], outcome=_outcome(a, b),
                          events=b['events'], calls=b['calls'], parent_events=a['events'], parent_calls=a['calls'],
                          parent_actions=a['actions'], actions=b['actions'],
                          parent_captured=a['captured'], captured=b['captured']))
    counts = Counter(p['outcome'] for p in pairs)
    outcomes = {key: counts[key] for key in ('gains', 'losses', 'stable_success', 'changed_failure', 'unchanged_failure')}
    outcomes.update(n=len(pairs), net=counts['gains'] - counts['losses'])
    costs = [current[t]['tokens'] - baseline[t]['tokens'] for t in shared
             if baseline[t]['tokens'] is not None and current[t]['tokens'] is not None]
    changes = child.changed_modules
    modules, activation = _module_effects(changes, pairs)
    before = _behavior({t: baseline[t] for t in shared})
    after = _behavior({t: current[t] for t in shared})
    change = {k: proposal[k] for k in ('component', 'path', 'value', 'remove', 'enable_in_phases') if k in proposal}
    dimension = phase + '_delta'
    delta_id = f'{dimension}:{number}:{child.candidate_id}'
    return dict(dimension=dimension, delta_id=delta_id, value=delta_id, source='D_' + phase, round=number,
                parent=parent.bundle_digest, candidate=child.bundle_digest, candidate_id=child.candidate_id,
                component=proposal.get('component', 'unknown'), paths=[m['path'] for m in changes],
                module_effects=modules, activation=activation, direction=proposal.get('direction', ''),
                mechanism=proposal.get('mechanism', proposal.get('rationale', '')), change=change,
                unmatched_parent=len(baseline)-len(shared), unmatched_child=len(current)-len(shared),
                token_pairs=len(costs), token_delta=sum(costs) if costs else None,
                behavior_change=_behavior_change(before, after), before=before, after=after, pairs=pairs, **outcomes)


def _commit(home, phase, number, records, proposer):
    from .delta_analysis import INSTRUCTION, summarize
    directory = home / (phase + '_delta')
    directory.mkdir(exist_ok=True)
    target = directory / f'round_{number:02d}.json'
    previous = json.loads(target.read_text()) if target.exists() else []
    cached = {r['fingerprint']: r for r in previous if 'fingerprint' in r}
    for record in records:
        fingerprint = hashlib.sha256(json.dumps([record, INSTRUCTION, getattr(proposer, 'model', None)],
                                                sort_keys=True).encode()).hexdigest()
        old = cached.get(fingerprint)
        if old:
            record.update(old)
        else:
            summarize(record, proposer)
            record['fingerprint'] = fingerprint
    with tempfile.NamedTemporaryFile(dir=directory, delete=False, mode='w') as temp:
        json.dump(records, temp, ensure_ascii=False)
    Path(temp.name).replace(target)


def record_round(home, number, parent, evaluated, proposer=None):
    """All completed screens, including rejected candidates. Visible from the next round."""
    baseline = _read(parent, 'pareto', parent.pareto_archive) if evaluated else {}
    records = [_compare('pareto', number, baseline, _read(child, 'pareto', child.pareto_archive),
                        parent, child, proposal) for child, proposal in evaluated]
    _commit(home, 'pareto', number, records, proposer)


def record_stream(home, number, previous_archive, archive, parent, child, proposal, proposer=None):
    """One promoted child, after it has run on the training stream."""
    if number <= 1 or parent.bundle_digest == child.bundle_digest:
        return
    baseline = _read(parent, 'stream', previous_archive)
    current = _read(child, 'stream', archive)
    record = _compare('stream', number, baseline, current, parent, child, proposal)
    _commit(home, 'stream', number, [record], proposer)
    return current


def recall(home, number, *, pareto_feedback=True):
    history = []
    for i in range(1, number + 1):
        for phase in ('stream', 'pareto'):
            if phase == 'pareto' and (i >= number or not pareto_feedback):
                continue
            dimension = phase + '_delta'
            path = home / dimension / f'round_{i:02d}.json'
            if phase == 'pareto' and not path.exists():
                path = home / 'pareto_interventions' / path.name
            if not path.exists():
                continue
            for record in json.loads(path.read_text()):
                if record['source'] != 'D_' + phase or record['round'] != i:
                    raise ValueError('Unexpected intervention source or round')
                item = {k: v for k, v in record.items() if k not in ('pairs', 'fingerprint')}
                delta_id = f"{dimension}:{i}:{item['candidate_id']}"
                item.update(dimension=dimension, value=delta_id, delta_id=delta_id)
                item.setdefault('llm_summary', dict(id=delta_id, summary=item.get('mechanism', ''), mode='legacy'))
                pairs = record.get('pairs', []) if phase == 'stream' else []
                item['run_ids'] = [p['candidate_run'] for p in pairs]
                item['baseline_run_ids'] = [p['parent_run'] for p in pairs]
                if 'change' in item:
                    text = json.dumps(item['change'], ensure_ascii=False)
                    if len(text) > 650:
                        item['change'] = text[:645] + ' […]'
                history.append(item)
    return history
