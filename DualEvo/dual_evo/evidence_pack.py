"""Budget the final serialized proposal request, preserving intact step references."""
from copy import deepcopy
import json
import re


def _json(value):
    return json.dumps(value, ensure_ascii=False)


def _tokens(text):
    # Offline estimate for mixed JSON, source code and prose. No tokenizer downloads on workers.
    return sum((len(word) + 4) // 5 if word[0].isascii() else len(word)
               for word in re.findall(r"[A-Za-z]+|[0-9]{1,3}|[^\x00-\x7f]+|[^\s\w]|_|\n", text))


def _steps(row, limit):
    steps = row.get("steps", [])
    if len(steps) <= limit:
        return steps
    # Keep the first error/blocked decision, its context, and the final action.
    focus = next((i for i, s in enumerate(steps) if s.get("error") or s.get("blocked")), len(steps)-1)
    # A successful submission acknowledgment alone says little about persisted results.
    if focus == len(steps)-1 and steps[focus].get('tool') == 'submit_program' and not (
            steps[focus].get('error') or steps[focus].get('blocked')):
        focus = next((i for i in range(focus-1,-1,-1) if steps[i].get('tool') == 'run_python'), focus)
    order = [focus, len(steps)-1, focus-1, focus+1, 0, *range(len(steps)-1, -1, -1)]
    keep = list(dict.fromkeys(i for i in order if 0 <= i < len(steps)))[:limit]
    return [steps[i] for i in sorted(keep)]


def cases(packet):
    """The single source of citable steps, including replay of earlier checkpoints."""
    if 'problems' not in packet:
        yield from packet.get('comparison', [])
    for problem in packet.get('problems', []):
        for side in ('failure_cases', 'success_cases'):
            yield from problem[side]


def organize(packet, *, dsh_repo=None):
    from dual_evo.dsh_bridge import load_memory
    return load_memory(dsh_repo).organize(packet)


def _reduce_cases(packet, limit, side):
    for row in cases(packet):
        if row['outcome'] != side:
            continue
        row['steps'] = _steps(row, limit)
        if limit <= 3:
            for key in ('goal','grade','final_answer'):
                if isinstance(row.get(key), str):
                    row[key] = row[key][:240]
            row.pop('official_checks', None)


def _rank_wiki(groups):
    """Keep a grounded example of each kind before spending space on more hits."""
    ranked = [(kind, rank, cards, card)
              for group in groups for kind, cards in group.get('wiki', {}).items()
              for rank, card in enumerate(cards)]
    # Keep annotations with their measurements, limits and citations. Within
    # each tier, alternate groups by rank and preserve the upstream list order.
    ranked.sort(key=lambda item: ('interpretation' not in item[3], item[1]))
    primary, additional = [], []
    represented = set()
    for kind, _, cards, card in ranked:
        target = additional if kind in represented else primary
        target.append((cards, card))
        represented.add(kind)
    return primary, additional


def _restore_steps(packet, traces, remaining):
    """Spend spare tokens on whole steps, one per case per pass."""
    live = {id(row) for row in cases(packet)}
    pending = [(row, steps) for row, steps in traces if id(row) in live]
    while pending and remaining > 0:
        todo = []
        for row, steps in pending:
            current = row['steps']
            if len(current) >= len(steps):
                continue
            expanded = _steps({'steps': steps}, len(current) + 1)
            delta = _tokens(_json(expanded)) - _tokens(_json(current))
            if delta <= remaining and all(step in expanded for step in current):
                row['steps'] = expanded
                remaining -= delta
                todo.append((row, steps))
        pending = todo


def build_pack(system, evidence, budget, *, dsh_repo=None):
    """Share the input budget across sections. Never truncate an ID or a parent resource."""
    data = deepcopy(evidence)
    packet = data['evidence'] = organize(data['evidence'], dsh_repo=dsh_repo)
    system_cost = _tokens(system) + 16
    def cost():
        return system_cost + _tokens(_json(data))

    original = cost()
    groups = [packet['global_lessons'], *packet['problems']]
    # Keep counterexamples, applicability and verification intact even in a shorter view.
    compacted = set()
    ranked = [g.pop('retrieved_knowledge', []) for g in groups]
    if any(ranked):
        remaining = min(3000, budget // 8)
        for rank in range(max(map(len, ranked))):
            for group, cards in zip(groups, ranked):
                if rank < len(cards):
                    card = cards[rank]
                    size = _tokens(_json(card)) + 10
                    if size > remaining and all(card.get(k) for k in (
                            'principle', 'mechanism', 'verification', 'limitations', 'applicability', 'sources')):
                        # Omit a whole explanatory field, never slice prose or references.
                        card = {k: v for k, v in card.items() if k != 'mechanism'}
                        size = _tokens(_json(card)) + 10
                        if size <= remaining:
                            compacted.add(card['id'])
                    if size <= remaining:
                        group.setdefault('retrieved_knowledge', []).append(card)
                        remaining -= size
    primary, additional = _rank_wiki(groups)
    interpreted_ids = [card['id'] for _, card in primary + additional if 'interpretation' in card]
    retrieval_ids = [c['id'] for cards in ranked for c in cards]
    admitted_ids = {c['id'] for g in groups for c in g.get('retrieved_knowledge', [])}
    protected = bool(interpreted_ids or admitted_ids)
    # Soft shares. Spare capacity stays available to every field until the total exceeds budget.
    allowances = dict(historical_attempts=2000, domain_knowledge=2000, transferable_patterns=1000,
                      external_knowledge=1000, summaries=1000, intervention_trends=600)
    if cost() > budget:
        if 'earlier_candidates' in data:
            data['earlier_candidates'] = [
                {k: a[k] for k in ('component','path','direction','mechanism') if k in a}
                for a in data['earlier_candidates']]
        if 'repair_feedback' in data:
            data['repair_feedback'].pop('proposal', None)
        for key, cap in allowances.items():
            lists = [g[key] for g in groups if key in g and isinstance(g[key], list)]
            if key == 'external_knowledge':
                lists = [lst for g in groups for lst in g.get(key, {}).values()]
            # Keep recent history, top ranked retrieval hits, and one item per active source.
            while lists and _tokens(_json(lists)) > cap * budget / 24000:
                largest = max(lists, key=len)
                if len(largest) <= 1:
                    break
                if key == 'historical_attempts':
                    # A round can have many more screened candidates than promoted ones.
                    # Preserve the latest comparison from both sources when space allows.
                    sources = [r.get('source') for r in largest]
                    index = next((i for i, source in enumerate(sources) if source in sources[i+1:]), None)
                    if index is None:
                        lists.remove(largest)
                        continue
                    largest.pop(index)
                else:
                    largest.pop()
        # Soft quarter for C4. Never remove a lone interpretation just to
        # keep several lower-ranked statistics cards of another kind.
        wiki_cost = sum(_tokens(_json(c)) + 1 for _, c in primary + additional)
        while (additional and 'interpretation' not in additional[-1][1]
               and wiki_cost > budget // 4 and cost() > budget):
            cards, card = additional.pop()
            cards.remove(card)
            wiki_cost -= _tokens(_json(card)) + 1
        for p in packet['problems']:
            if 'affected_tasks' in p:
                affected = p['affected_tasks']
                if len(affected['task_ids']) > 16:
                    selected = [case['task_id'] for case in p['failure_cases']]
                    affected['sample_task_ids'] = list(dict.fromkeys(selected + affected.pop('task_ids')))[:16]
        for row in cases(packet):
            if not row.get('official_checks'):
                row.pop('official_checks', None)
    traces = [(row, row['steps']) for row in cases(packet) if protected and row.get('steps')]
    # Protect small sections when long traces from just one outcome dominate the request.
    for limit in (8, 5, 3, 2, 1):
        if cost() <= budget:
            break
        if limit == 3 and protected:
            # Retain observable actions, the grade and C3 summaries ahead of
            # the executor's own claim of success.
            for row in cases(packet):
                row.pop('final_answer', None)
        rates = {}
        for outcome, share in (('failure',5000), ('success',3000)):
            rows = [r for r in cases(packet) if r['outcome'] == outcome]
            rates[outcome] = _tokens(_json(rows)) / share
        for side in sorted(rates, key=rates.get, reverse=True):
            if cost() <= budget:
                break
            _reduce_cases(packet, limit, side)
    # Do not evict reviewed retrieval to make room for duplicate history.
    for key in ('summaries','intervention_trends','external_knowledge','transferable_patterns',
                'domain_knowledge','historical_attempts','behavioral_difference'):
        for group in groups:
            if cost() <= budget:
                break
            group.pop(key, None)
    if protected and cost() > budget:
        # Keep as many C3 summaries as fit, without removing the cited steps.
        for row in sorted(cases(packet), key=lambda r: len(r.get('task_summary') or ''), reverse=True):
            if cost() <= budget:
                break
            row.pop('task_summary', None)
    if cost() > budget:
        for p in packet['problems']:
            for key in ('failure_cases','success_cases'):
                choices = p[key]
                p[key] = next(([c] for c in choices if c.get('steps')), choices[:1])
            p.pop('matched_controls', None)
    # If the protected evidence itself cannot fit, remove secondary
    # matches first. Keep the measured card when its annotation alone is too large.
    while additional and cost() > budget:
        cards, card = additional.pop()
        cards.remove(card)
    for _, card in sorted(primary, key=lambda pair: _tokens(_json(pair[1].get('interpretation'))),
                          reverse=True):
        if cost() <= budget:
            break
        card.pop('interpretation', None)
    while cost() > budget:
        choices = [g for g in groups if g.get('retrieved_knowledge')]
        if not choices:
            break
        group = max(choices, key=lambda g: len(g['retrieved_knowledge']))
        group['retrieved_knowledge'].pop()
        if not group['retrieved_knowledge']:
            del group['retrieved_knowledge']
    while primary and cost() > budget:
        cards, card = primary.pop()
        cards.remove(card)
    for group in groups:
        if 'wiki' in group:
            group['wiki'] = {k: v for k, v in group['wiki'].items() if v}
            if not group['wiki']:
                del group['wiki']
    if traces:
        _restore_steps(packet, traces, budget - cost())
    actual = cost()
    counts = {k: _tokens(_json(v)) for k,v in packet.items()}
    for key in ('failure_cases','success_cases','behavioral_difference', *allowances):
        counts[key] = sum(_tokens(_json(g[key])) for g in groups if key in g)
    web = {key: [card['id'] for g in groups for card in g.get('external_knowledge', {}).get(key, [])]
           for key in ('web_content_clues', 'web_structural_patterns')}
    audit = dict(budget=budget, estimate=actual, original=original, over_budget=actual > budget,
                 estimator='offline_text_v1', fields=counts, visible_web_ids=web)
    audit['packing_policy'] = 'grounded_evidence_v2'
    audit['input_interpreted_c4_ids'] = interpreted_ids
    audit['input_retrieval_ids'] = retrieval_ids
    audit['retrieval_over_cap_ids'] = [cid for cid in retrieval_ids if cid not in admitted_ids]
    if interpreted_ids or any('wiki' in g for g in groups):
        audit['visible_interpreted_c4_ids'] = [
            c['id'] for g in groups for items in g.get('wiki', {}).values()
            for c in items if 'interpretation' in c]
        counts['wiki'] = sum(_tokens(_json(g['wiki'])) for g in groups if 'wiki' in g)
        audit['visible_c4_ids'] = {
            k: [card['id'] for g in groups for card in g.get('wiki', {}).get(k, [])]
            for k in ('task', 'model', 'harness', 'intervention')}
    if any(ranked):
        counts['retrieved_knowledge'] = sum(_tokens(_json(g['retrieved_knowledge'])) for g in groups
                                            if 'retrieved_knowledge' in g)
        audit['visible_r1_sources'] = [
            {k: src[k] for k in ('id', 'source_kind', 'card_id', 'snapshot') if k in src}
            for g in groups for c in g.get('retrieved_knowledge', [])
            for src in c.get('sources', []) if src.get('route') == 'R1']
        audit['visible_retrieval_ids'] = [c['id'] for g in groups for c in g.get('retrieved_knowledge', [])]
        audit['compacted_retrieval_ids'] = sorted(compacted.intersection(audit['visible_retrieval_ids']))
    for name, ids in (('interpreted_c4', interpreted_ids), ('retrieval', retrieval_ids)):
        visible = set(audit.get(f'visible_{name}_ids', []))
        audit[f'dropped_{name}_ids'] = [cid for cid in ids if cid not in visible]
    return data, audit
