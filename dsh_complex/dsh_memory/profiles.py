"""C4 observations from training runs. Never infer compliance from installation."""
from collections import Counter


# Capability and activation contracts of the native eight-part bundle.
CONTRACTS = {
    'prompt': ('Persistent instructions are included in the root context.',
               'Reading and compliance cannot be inferred from injection.'),
    'skill': ('The skill tool loads a named procedure on demand.',
              'The tool must be accessible and the requested name must exist.'),
    'memory': ('res_memory retrieves a named note. A wildcard lists note IDs.',
               'Listing a catalog does not establish that a note was read.'),
    'tool': ('Tool guidance describes an operation. Lookups and diagnostics execute on explicit calls.',
             'A successful return does not establish that the output was used.'),
    'workflow': ('The start phase and onSuccess transitions govern tool access and stopping.',
                 'Phase visits show reachability, not compliance with phase instructions.'),
    'hooks': ('Guards can block a call, triggers can inject feedback, and stop gates can reject a stop.',
              'Only observed blocks or injections are counted, not silent evaluations.'),
    'subagents': ('Named roles run separate spawn or fork sessions with restricted tools.',
                  'A successful call does not establish a correct or independent review.'),
    'policy': ('Pruning limits long outputs. Retrieval controls recall when enabled at runtime.',
               'Counts cover prune events and automatic recall injections only.'),
}


def model_stats(rows):
    """All rates retain their relevant denominators, including zero opportunities."""
    errors = [r for r in rows if r['signals']['error']]
    return dict(
        tasks=len(rows), passed=sum(r['passed'] for r in rows),
        with_tool_calls=sum(bool(r['calls']) for r in rows),
        blocked=sum(r['signals']['blocked'] for r in rows),
        with_tool_errors=len(errors),
        same_tool_succeeded_later=sum(r['signals']['retried_successfully'] for r in errors),
        passed_after_error=sum(r['passed'] for r in errors),
        repeated_failed_call=sum(r['signals']['repeated_failed_call'] for r in errors),
        failed_without_tool_error=sum(not r['passed'] and not r['signals']['error'] for r in rows),
    )


def _active(component, row):
    events = row['events']
    if component == 'prompt':
        return None
    if component == 'tool':
        return any(k.startswith(('attempt/tool/diagnostic/', 'attempt/tool/lookup/')) for k in events)
    if component in ('skill', 'memory', 'subagents'):
        return any(k.startswith('attempt/' + component + '/') for k in events)
    if not row['captured']:
        return True if component == 'hooks' and any(k.startswith('hooks/guard/') for k in events) else None
    prefix = 'workflow/phase/' if component == 'workflow' else component + '/'
    return any(k.startswith(prefix) for k in events)


def _tools(component, parts):
    if component == 'skill':
        return ['skill']
    if component == 'memory':
        return ['res_memory']
    if component == 'tool':
        tool = parts.get('tool') or {}
        return list(tool.get('diagnostics', {})) + list(tool.get('lookups', {}))
    if component == 'subagents':
        return ['subagent_' + role for role in (parts.get(component) or {})]
    return []


def harness_stats(component, parts, rows, retrieval_mode):
    definition = parts.get(component)
    if component in ('hooks', 'tool'):
        installed = any((definition or {}).values())
    else:
        installed = bool(definition)
    names = _tools(component, parts) if installed else []
    result = dict(installed=installed, observed_tasks=0, activated_tasks=None)
    if component == 'policy':
        result.update(retrieval_mode=retrieval_mode,
                      pruning_enabled=bool(((definition or {}).get('pruning') or {}).get('enabled')),
                      auto_recall_configured=bool(((definition or {}).get('retrieval') or {}).get('autoStepRecall')))
    if not installed:
        return result
    if names:
        phases = (parts.get('workflow') or {}).get('phases') or {}
        result['callable_names'] = len(names)
        result['allowed_in_some_phase'] = sum(
            not phases or any('allow' not in p or name in p['allow'] for p in phases.values()) for name in names)
    if component == 'tool' and not names:
        return result
    observed = [(r, _active(component, r)) for r in rows]
    active = [r for r, used in observed if used]
    result['observed_tasks'] = sum(used is not None for _, used in observed)
    if result['observed_tasks']:
        result.update(activated_tasks=len(active), passed_when_active=sum(r['passed'] for r in active))
        if names:
            result['successful_call_tasks'] = sum(
                any(k.startswith(component + '/') for k in r['events']) for r in active)
    return result


def observe(rows, parts, revision, number, retrieval_mode):
    values = list(rows.values())
    return dict(round=number, revision=revision, model=model_stats(values),
                harness={k: harness_stats(k, parts, values, retrieval_mode) for k in CONTRACTS if k in parts},
                evidence=[r['run'] for r in values],
                examples={side: [r['run'] for r in values if r['passed'] == passed][:3]
                          for side, passed in (('success', True), ('failure', False))})


def by_revision(profiles):
    grouped = {}
    for profile in profiles:
        key = profile['revision']
        group = grouped.setdefault(key, dict(revision=key, rounds=[], counts=Counter()))
        group['rounds'].append(profile['round'])
        group['counts'].update(profile['model'])
    return list(grouped.values())
