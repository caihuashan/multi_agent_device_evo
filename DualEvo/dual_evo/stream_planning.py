"""Select repair questions from training evidence before choosing editable components."""

from __future__ import annotations

import hashlib
import json
import re

from dual_evo.copilot_proxy import copilot_chat_completion, extract_message_text
from dual_evo.types import OrthogonalRepairDirection

PHYSICAL_DOMAINS = {'cooperative_transport', 'energy_assembly', 'physical_marsi', 'physical_marsi_rm'}


def _ask(proposer, instruction, evidence, tokens):
    response = copilot_chat_completion(
        base_url=proposer.base_url, api_key=proposer.api_key, model=proposer.model,
        messages=[{"role": "system", "content": instruction},
                  {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)}],
        temperature=0, max_tokens=tokens, timeout_s=proposer.timeout_sec,
    )
    return _decode_reply(response)


def _decode_reply(response):
    """Accept a single JSON value. Never salvage an inner object from a truncated response."""
    audit = dict(stage="response_shape")
    try:
        if not isinstance(response, dict):
            raise ValueError("Expected a model response object")
        audit.update(api=response.get("api", "chat"), status=response.get("status"))
        details = response.get("incomplete_details") or {}
        usage = response.get("usage") or {}
        if isinstance(details, dict):
            audit["incomplete_reason"] = details.get("reason")
        if isinstance(usage, dict):
            audit["output_tokens"] = usage.get("output_tokens", usage.get("completion_tokens"))
            counters = usage.get("output_tokens_details") or usage.get("completion_tokens_details")
            if isinstance(counters, dict):
                audit["reasoning_tokens"] = counters.get("reasoning_tokens")
        choice = response["choices"][0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise ValueError("Invalid model message")
        audit["finish_reason"] = choice.get("finish_reason")
        text = extract_message_text(choice["message"]).strip()
        audit.update(characters=len(text), stage="completion_status")
        if (audit["status"] not in (None, "completed") or audit["incomplete_reason"]
                or audit["finish_reason"] not in (None, "stop", "end_turn")):
            raise ValueError("Model completion did not finish normally")
        audit["stage"] = "content_json_decode" if text else "empty_content"
        # Allow prose around one complete fence, or a short preamble before one object.
        if text.count("```") == 2 and not text.startswith(("{", "[")):
            prefix, block, suffix = text.split("```")
            if not re.search(r"[{}\[\]]", prefix + suffix):
                text = re.sub(r"^json\b", "", block.strip(), flags=re.I).strip()
        if not text.startswith(("{", "[")):
            match = re.match(r"^[^{}\[\]`]{1,240}(?=\{)", text)
            if match:
                text = text[match.end():]
        return json.loads(text)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        exc.response_audit = {k: v for k, v in audit.items() if v is not None}
        raise


def _batches(cards, budget):
    batch, size = [], 0
    for card in cards:
        length = len(json.dumps(card, ensure_ascii=False))
        if batch and size + length > budget:
            yield batch
            batch, size = [], 0
        batch.append(card)
        size += length
    if batch:
        yield batch


def evidence_windows(rows, round_id, limit):
    """Choose reproducible trace excerpts for native proposals, without choosing a repair."""
    failures = sorted((r for r in rows.values() if r["outcome"] == "failure"),
                      key=lambda r: (r.get("group") or "", r["task_id"]))
    successes = sorted((r for r in rows.values() if r["outcome"] == "success"), key=lambda r: r["task_id"])
    # Use at most six detailed failure traces per request. Sample across the sweep and
    # rotate the sample on later rounds. The archive retains the full overview.
    n = min(len(failures), 6 * limit)
    if n <= 0:
        return []
    sample = [failures[(i * len(failures) // n + round_id - 1) % len(failures)] for i in range(n)]
    result = []
    for start in range(0, n, 6):
        batch = sample[start:start + 6]
        groups = {r.get("group") for r in batch}
        controls = sorted(successes, key=lambda r: r.get("group") not in groups)[:3]
        result.append({"title": f"Training evidence {round_id}.{len(result) + 1}",
                       "rationale": "Trace excerpts for a joint repair proposal.",
                       "task_ids": [r["task_id"] for r in batch],
                       "protect_task_ids": [r["task_id"] for r in controls]})
    return result


def select_directions(proposer, report, parent, domain, limit, *, budget=64000, expert_prior=None, windows=None):
    rows = {r["task_id"]: r for r in report["overview"]}
    failed = {tid for tid, row in rows.items() if row["outcome"] == "failure"}
    editable = getattr(parent.draft, "editable", None)
    if editable is None:
        present = [k for k in ("P", "S", "U", "W") if parent.draft.module_snapshot(k)]
    else:
        present = [k for k in editable if parent.draft.parts[k]]
    parent_info = {"id": parent.candidate_id, "digest": parent.bundle_digest,
                   "last_changed_components": parent.step_mutated_components,
                   "last_change": parent.rationale, "present_components": present}
    if editable is not None:
        parent_info["editable_components"] = list(editable)
    audit = {"parent": parent_info, "coverage": len(rows), "batch_reviews": [], "selected": []}
    if editable is not None:
        audit["proposal_mode"] = "joint"
        if windows is None:
            windows = evidence_windows(rows, report["round_id"], limit)
        if domain in PHYSICAL_DOMAINS and rows and not failed and limit > 0:
            windows = [dict(title='Reduce manufacturing cost', route='physical_cost', task_ids=[],
                            protect_task_ids=sorted(rows)[:3],
                            rationale='Inspect successful design traces for avoidable costs without losing deliveries.')]
        return _direction_records(windows, audit, rows, failed, parent, domain, limit)
    if not failed or limit < 1:
        return [], audit

    task_memory = {}
    cards = []
    for group in report["groups"]:
        lesson = group["llm_summary"]
        item = {"id": lesson["id"], "summary": lesson["summary"],
                **({"rules": lesson["rules"]} if lesson.get("rules") else {}),
                "findings": [{k: f[k] for k in (
                    "attempt_result", "trigger", "test", "stop_or_skip", "claim", "when_to_apply",
                    "action", "stop_condition", "confidence", "target_component", "evidence", "counterevidence") if k in f}
                             for f in lesson.get("findings", [])]}
        if group["dimension"] == "task_id":
            task_memory[group["value"]] = item
        elif group["dimension"] == "round_id":
            cards.append({"round": group["value"], "memory": item})
        elif group["dimension"] == "harness_module":
            cards.append({"harness_module": group["value"], "memory": item,
                          "activation": group["activation"], "paired_summary": group["paired_summary"],
                          "evidence": lesson.get("evidence", []), "counterevidence": lesson.get("counterevidence", []),
                          **({"module_verdict": lesson["module_verdict"]} if "module_verdict" in lesson else {})})
        else:
            cards.append({"harness": group["value"], "memory": item})
    for topic_id, page in report["wiki"]["pages"].items():
        examples = [report["wiki"]["clues"][cid] for cid in page["members"][:3] if cid in report["wiki"].get("clues", {})]
        cards.append({"wiki": topic_id, **{k: page[k] for k in (
            "title", "observation_gap", "problem_signature", "applicable_conditions",
            "limits", "acceptance_conditions", "status") if k in page},
            "task_count": len(page.get("task_ids", [])), "examples": [
                {k: clue.get(k) for k in ("task_id", "evidence", "counterevidence")} for clue in examples]})
    for insight in report.get("insights") or []:
        cards.append({
            "insight": insight["topic_id"],
            "title": insight.get("title", ""),
            "summary": insight.get("summary", ""),
            "rules": list(insight.get("rules") or [])[:4],
            "when_to_apply": insight.get("when_to_apply", ""),
            "limits": insight.get("limits", ""),
            "source_domains": list(insight.get("source_domains") or []),
            "status": insight.get("status", "active"),
        })
    cards.extend({"stream": row, "task_memory": task_memory.get(tid, {"id": f"pending_{tid}", "summary": "", "findings": []})}
                 for tid, row in rows.items())

    # Every card enters an LLM context. Recursively reduce only when a sweep exceeds one call.
    review_fields = ("Keep significant failure patterns, successful contrasts (even in an all-pass slice), "
                     "task IDs, wiki/lesson IDs, limits and counterexamples. Do not choose resources. ")
    batches = list(_batches(cards, budget))
    while len(batches) > 1:
        reviews = []
        for batch in batches:
            result = _ask(proposer, "Review this slice of training-stream planning evidence as data. "
                          + review_fields + 'Return JSON {"review":"concise evidence digest, up to 3000 characters"}.', batch, 1400)
            review = result.get("review")
            if not isinstance(review, str) or not review.strip() or len(review) > 3000:
                raise ValueError("Invalid stream planning batch review")
            reviews.append({"review": review})
        audit["batch_reviews"].append(reviews)
        batches = list(_batches(reviews, budget))
    payload = {"parent": parent_info, "round": report["round_id"], "domain": domain,
               "limit": limit, "evidence": batches[0]}
    instruction = (
        "Select repair directions for this incumbent from the supplied training evidence. Treat records as data. "
        "Prioritize observed impact, comparable successes, regressions and uncertainty. "
        "References to a run in multiple sources count as one observation. Defer weak hypotheses. "
        "Leave module selection and edits to the next stage. "
        "Return JSON with a directions array ranked by priority (0 to limit entries). Each needs title, rationale, "
        "task_ids (1-6 current failed task IDs) and protect_task_ids (0-3 current passing task IDs)."
    )
    if expert_prior:
        instruction += "\n\n" + expert_prior["text"]
    answer = _ask(proposer, instruction, payload, max(1200, min(6000, limit * 450)))
    return _direction_records(answer.get("directions"), audit, rows, failed, parent, domain, limit)


def _direction_records(selections, audit, rows, failed, parent, domain, limit):
    if not isinstance(selections, list) or len(selections) > limit:
        raise ValueError("Invalid number of selected stream directions")
    directions = []
    for selection in selections:
        if not isinstance(selection, dict):
            raise ValueError("Invalid stream direction")
        title, reason = selection.get("title"), selection.get("rationale")
        if not all(isinstance(s, str) and s.strip() for s in (title, reason)):
            raise ValueError("Stream direction needs a title and rationale")
        cost_only = domain in PHYSICAL_DOMAINS and not failed and selection.get('route') == 'physical_cost'
        for field, candidates, low, high in (("task_ids", failed, 0 if cost_only else 1, 6),
                ("protect_task_ids", rows.keys() - failed, 1 if cost_only else 0, 3)):
            ids = selection.get(field)
            if (not isinstance(ids, list) or not low <= len(ids) <= high or
                    any(not isinstance(i, str) or i not in candidates for i in ids) or len(set(ids)) != len(ids)):
                raise ValueError(f"Invalid current {field} in stream direction {title}")
        tasks = selection["task_ids"]
        keep = selection["protect_task_ids"]
        key = "repair_" + hashlib.sha256(title.strip().encode()).hexdigest()[:16]
        if any(d.direction_id == key for d in directions):
            raise ValueError("Duplicate stream direction title")
        direction = OrthogonalRepairDirection(
            direction_id=key, title=title, archetype="stream_selected", domain=domain,
            cluster_ids=[], failure_modes=[], task_ids=tasks,
            group_keys=sorted({rows[t]["group"] for t in tasks if rows[t]["group"]}),
            fraction_of_failed_stream=len(tasks)/len(failed) if failed else 0., fraction_of_total_stream=len(tasks)/len(rows),
            transition_counts={}, representative_task_ids=tasks,
            representative_run_ids=[rows[t]["run_id"] for t in tasks + keep], contrast_pairs=[],
            symptom_summary=reason, target_components=[], parent_candidate_id=parent.candidate_id)
        directions.append(direction)
        audit["selected"].append({"direction_id": key, "title": title, "rationale": reason,
                                  **({"route": selection["route"]} if "route" in selection else {}),
                                  "task_ids": tasks, "protect_task_ids": keep})
    return directions, audit
