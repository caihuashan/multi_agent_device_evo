"""Tests for the 4x4 Epistemic Ablation Switch (`--internal-memory-mode` x `--proposer-web-search`)
and Point-3 zero-LLM-cost audit telemetry in DualEvo + dsh_complex.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from dual_evo.cli import build_parser, main
from dual_evo.dsh_backend import (
    COMPLEX_PARTS,
    DshRuntime,
    NativeResources,
    aggregate_sweep_telemetry,
    apply_resource_edit,
    summarize_runtime_row,
)
from dual_evo.pareto import compute_eval_transitions
from dual_evo.types import BundleEvalSummary, TaskEvalResult


def _find_dsh_complex_repo() -> Path:
    env_repo = os.environ.get("DSH_COMPLEX_REPO")
    if env_repo and (Path(env_repo) / "examples/h0/policy.json").is_file():
        return Path(env_repo)
    for candidate in (
        Path(__file__).resolve().parents[2] / "dsh_complex",
        Path(__file__).resolve().parents[3] / "harness_v/dsh_complex",
    ):
        if (candidate / "examples/h0/policy.json").is_file():
            return candidate
    raise unittest.SkipTest("dsh_complex checkout not found")


class EpistemicAblationAndAuditTest(unittest.TestCase):
    def _run_ablation_arm(
        self,
        *,
        internal_memory_mode: str,
        web_search_mode: str,
        cross_domain_index_payload: dict | None = None,
        rounds: int = 2,
        native_exec: bool = False,
    ) -> tuple[dict, list[dict], list[str], dict[str, int]]:
        repo = _find_dsh_complex_repo()
        proposer_packets: list[dict] = []
        web_queries: list[str] = []
        call_counts = {
            "summary_task_id": 0,
            "summary_round_id": 0,
            "summary_harness_version": 0,
            "summary_harness_module": 0, "delta_D_stream": 0, "delta_D_pareto": 0,
            "wiki_compile": 0,
            "structure_profile": 0,
            "web_query_gen": 0,
            "web_distill": 0,
        }
        run_seq = {"n": 0}

        def fake_execute(rt_self, task, phase, round_id, candidate, domain, work):
            run_seq["n"] += 1
            rid = f"run-{round_id}-{phase}-{run_seq['n']}"
            raw_text = next(iter(task.get("files", {}).values()), "")
            value = re.search(r"VALUE=([A-Za-z0-9]+)", raw_text).group(1)
            prompt_text = str(candidate.draft.parts.get("prompt", "")).lower()
            diag_map = (candidate.draft.parts.get("tool") or {}).get("diagnostics") or {}
            has_diag = "diag_identifier" in diag_map
            if value.isdigit() and value.startswith("0") and not has_diag:
                emitted = str(int(value))
            elif value.isalpha() and "case" not in prompt_text:
                emitted = value.lower()
            else:
                emitted = value
            passed = emitted == task["expected"]
            score = 1.0 if passed else 0.0
            steps = [
                {
                    "step_index": 0,
                    "tool": "diag_identifier" if has_diag else "read",
                    "target_hint": {"path": "record.txt"},
                    "output_excerpt": raw_text.strip(),
                    "is_error": False,
                    "workflow_blocked": False,
                },
                {
                    "step_index": 1,
                    "tool": "res_search",
                    "target_hint": {"query": "preserve identifier"},
                    "output_excerpt": json.dumps(
                        [
                            {"id": "mem-1", "source": "memory", "role": "verified_internal", "snippet": "keep verbatim"},
                            {"id": "ext-1", "source": "external", "role": "external_hypothesis", "snippet": "RFC 4180"},
                        ]
                    ),
                    "is_error": False,
                    "workflow_blocked": False,
                },
            ]
            raw_traj = [
                {
                    "kind": "event",
                    "event": {
                        "type": "compaction/prune",
                        "seq": 3,
                        "data": {"shadowedSeqs": [1, 2]},
                    },
                },
                {
                    "kind": "event",
                    "event": {
                        "type": "user/message",
                        "seq": 4,
                        "data": {
                            "source": {"plugin": "hook-trigger:post_read_verify"},
                            "content": [{"type": "text", "text": "Verify extracted token."}],
                        },
                    },
                },
            ]
            result = TaskEvalResult(
                task_id=task["task_id"],
                run_id=rid,
                bundle_digest=candidate.bundle_digest,
                passed=passed,
                score=score,
                total_tokens=40,
                domain=domain,
            )
            record = {
                "schema": "dualevo.trajectory_record/v1",
                "phase": phase,
                "round_idx": round_id,
                "candidate_id": candidate.candidate_id,
                "bundle_digest": candidate.bundle_digest,
                "backend": "dsh",
                "experiment": f"exp:{rt_self.output}",
                "task": {
                    "task_id": task["task_id"],
                    "group_key": task["group_key"],
                    "prompt": task["prompt"],
                    "domain": domain,
                    "split": "train",
                },
                "eval_result": {**vars(result), "usage_known": True},
                "parsed": {
                    "steps": steps,
                    "final_assistant_text": emitted,
                    "verifier_summary": "Exact final answer matched" if passed else "Exact final answer mismatch",
                },
                "raw_trajectory": raw_traj,
            }
            return record, result

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/v1/responses" and "tools" in body:
                    q = body["input"][-1]["content"] if isinstance(body["input"], list) else body["input"]
                    web_queries.append(q)
                    payload = {
                        "output": [
                            {
                                "type": "web_search_call",
                                "action": {
                                    "sources": [
                                        {
                                            "url": "https://docs.example.test/identifiers",
                                            "title": "Opaque String Identifiers",
                                            "snippet": "Preserve case and leading zeroes verbatim.",
                                        }
                                    ]
                                },
                            },
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "Preserve case and leading zeroes verbatim.",
                                        "annotations": [
                                            {
                                                "type": "url_citation",
                                                "url": "https://docs.example.test/identifiers",
                                                "title": "Opaque String Identifiers",
                                            }
                                        ],
                                    }
                                ],
                            },
                        ]
                    }
                    raw = json.dumps(payload).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                messages = body["messages"]
                if body.get("stream"):
                    system = "\n".join(m["content"] for m in messages if m["role"] == "system" and isinstance(m["content"], str)).lower()
                    tools = [t["function"]["name"] for t in body.get("tools", [])]
                    tool_msgs = [m for m in messages if m["role"] == "tool"]
                    if not tool_msgs:
                        tool = "diag_identifier" if "diag_identifier" in tools else "read"
                        args = {} if tool == "diag_identifier" else {"file_path": "record.txt"}
                        delta = {"tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]}
                    else:
                        val = re.search(r"VALUE=([A-Za-z0-9]+)", json.dumps(tool_msgs[-1])).group(1)
                        if val.isdigit() and val.startswith("0") and "diag_identifier" not in tools:
                            val = str(int(val))
                        elif val.isalpha() and "case" not in system:
                            val = val.lower()
                        delta = {"content": val}
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for part, reason in [(dict(role="assistant", **delta), None), ({}, "tool_calls" if "tool_calls" in delta else "stop")]:
                        pkt = {"id": "fix", "model": body["model"], "object": "chat.completion.chunk", "created": 1, "choices": [{"index": 0, "delta": part, "finish_reason": reason}]}
                        self.wfile.write(("data: " + json.dumps(pkt) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                sys_prompt = messages[0]["content"]
                user_payload = json.loads(messages[1]["content"])

                if "Encode a decision description" in sys_prompt:
                    call_counts["structure_profile"] += 1
                    reply = {
                        "roles": ["source_record"],
                        "goals": ["preserve_representation"],
                        "observations": ["leading_zero_loss"],
                        "operations": ["compare_values"],
                        "failures": ["lossy_conversion"],
                        "acceptance": ["verbatim_match"],
                    }
                elif "search query" in sys_prompt:
                    call_counts["web_query_gen"] += 1
                    reply = {"query": "preserve string case leading zeroes identifier"}
                elif "technical clue" in sys_prompt:
                    call_counts["web_distill"] += 1
                    reply = {
                        "claim": "Keep string identifiers verbatim without case/int coercion.",
                        "precondition": "Reading literal VALUE= tokens.",
                        "verification": "Exact string match against source.",
                        "source_urls": ["https://docs.example.test/identifiers"],
                    }
                elif "verification mechanism" in sys_prompt:
                    call_counts["web_distill"] += 1
                    reply = {
                        "mechanism": "Verify byte-for-byte string identity before stopping.",
                        "observable_trigger": "Extracted identifier token.",
                        "closure_check": "Compare emitted token to raw line.",
                        "source_urls": ["https://docs.example.test/identifiers"],
                    }
                elif "Analyze paired harness runs" in messages[0]["content"]:
                    call_counts["delta_" + user_payload["source"]] += 1
                    reply = dict(summary="Observed the paired changes.",
                                 modules=[dict(path=m["path"], summary="Observed module effect.") for m in user_payload["modules"]],
                                 evidence=["E1"], counterevidence=[])
                elif "Interpret C4 profiles" in messages[0]["content"]:
                    card = user_payload["cards"][0]
                    reply = dict(interpretations=[dict(id=card["id"], finding="Observed behavior.",
                        limit="Training cases only.", evidence=card["evidence"][:1], counterevidence=[])])
                elif "Compile failure mechanisms" in messages[0]["content"]:
                    reply = {"patterns": [dict(failures=[r["id"] for r in user_payload["failures"]],
                                                controls=[r["id"] for r in user_payload["successes"]],
                                                mechanism="Representation loss", trigger="Reading an identifier",
                                                difference="A literal copy preserved formatting.", limits="Text values only",
                                                attempts=[])]}
                elif "resources" in user_payload:
                    proposer_packets.append(user_payload["evidence"])
                    parent = user_payload["resources"]
                    refs = [r["steps"][0]["ref"] for p in user_payload["evidence"]["problems"] for r in p["failure_cases"] + p["success_cases"]]
                    if not parent.get("prompt"):
                        reply = {
                            "component": "prompt",
                            "value": "Preserve exact case when copying identifiers.",
                            "evidence_refs": refs,
                            "rationale": "Fix case loss.",
                        }
                    else:
                        reply = {
                            "component": "tool",
                            "path": ["diagnostics", "diag_identifier"],
                            "enable_in_phases": {"copy": ["diag_identifier"]},
                            "value": {
                                "description": "Inspect literal identifier",
                                "parameters": {},
                                "timeoutSec": 5,
                                "pythonCode": "print(open('record.txt').read())",
                            },
                            "evidence_refs": refs,
                            "rationale": "Add diagnostic tool to preserve leading zeroes.",
                        }
                    reply["direction"] = "Preserve literal representation"
                elif "parent" in user_payload:
                    cases = [c["stream"] for c in user_payload["evidence"] if "stream" in c]
                    fails = [c["task_id"] for c in cases if c["outcome"] == "failure"]
                    passes = [c["task_id"] for c in cases if c["outcome"] == "success"]
                    reply = {
                        "directions": (
                            [
                                {
                                    "title": "Preserve identifiers",
                                    "rationale": "Representation loss",
                                    "task_ids": fails[:1],
                                    "protect_task_ids": passes[:1],
                                }
                            ]
                            if fails
                            else []
                        )
                    }
                elif "round_context" in user_payload or "cards" in user_payload:
                    call_counts["wiki_compile"] += 1
                    cards = user_payload.get("cards", user_payload.get("items", []))
                    reply = {"pages" if "cards" in user_payload else "topics": [], "pending": [c["id"] for c in cards]}
                else:
                    dim = user_payload.get("dimension")
                    if f"summary_{dim}" in call_counts:
                        call_counts[f"summary_{dim}"] += 1
                    items = user_payload.get("items", [])
                    first_run = items[0].get("run") if items and isinstance(items[0], dict) else None
                    ref = first_run if isinstance(first_run, str) else (first_run.get("ref") if isinstance(first_run, dict) else None)
                    if dim == "harness_module":
                        reply = {
                            "summary": "Module improved representation fidelity.",
                            "evidence": [ref] if ref else [],
                            "counterevidence": [],
                        }
                    elif dim == "task_id" and ref:
                        reply = {
                            "summary": "Preserve literal identifier.",
                            "findings": [
                                {
                                    "claim": "Preserve the observed identifier.",
                                    "when_to_apply": "Reading VALUE= token",
                                    "action": "Copy verbatim characters.",
                                    "stop_condition": "Exact source match",
                                    "confidence": "medium",
                                    "target_component": "prompt",
                                    "evidence": [ref],
                                    "counterevidence": [],
                                }
                            ],
                        }
                    else:
                        reply = {"summary": "Round summary.", "findings": []}

                encoded = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(encoded)

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.shutdown)
            work = Path(tmp)
            output = work / "exp"
            endpoint = f"http://127.0.0.1:{server.server_port}/v1"

            seed = work / "seed"
            shutil.copytree(repo / "examples/h0", seed)
            for name, value in {
                "prompt": "",
                "hooks": None,
                "workflow": {
                    "start": "copy",
                    "maxContinuations": 1,
                    "phases": {"copy": {"instruction": "Read the record", "canStop": True, "allow": ["read"]}},
                },
            }.items():
                (seed / f"{name}.json").write_text(json.dumps(value))

            tasks = {
                "domain": "records",
                "stream": [
                    {"task_id": "s-0", "group_key": "records", "expected": "ready", "files": {"record.txt": "VALUE=ready\n"}, "prompt": "Read VALUE="},
                    {"task_id": "s-1", "group_key": "records", "expected": "MkQ", "files": {"record.txt": "VALUE=MkQ\n"}, "prompt": "Read VALUE="},
                    {"task_id": "s-2", "group_key": "records", "expected": "007", "files": {"record.txt": "VALUE=007\n"}, "prompt": "Read VALUE="},
                ],
                "pareto": [
                    {"task_id": "p-0", "group_key": "records", "expected": "open", "files": {"record.txt": "VALUE=open\n"}, "prompt": "Read VALUE="},
                    {"task_id": "p-1", "group_key": "records", "expected": "YrA", "files": {"record.txt": "VALUE=YrA\n"}, "prompt": "Read VALUE="},
                    {"task_id": "p-2", "group_key": "records", "expected": "003", "files": {"record.txt": "VALUE=003\n"}, "prompt": "Read VALUE="},
                ],
            }
            (work / "tasks.json").write_text(json.dumps(tasks))

            extra_cli: list[str] = []
            if cross_domain_index_payload is not None:
                xidx_path = work / "cross_domain_index.json"
                xidx_path.write_text(json.dumps(cross_domain_index_payload))
                extra_cli.extend(["--cross-domain-index", str(xidx_path)])

            env = {
                "DSH_COMPLEX_REPO": str(repo),
                "DSH_TEST_TOKEN": "offline-test",
                "DSH_SUMMARY_BASE_URL": endpoint,
                "DSH_SUMMARY_MODEL": "summary-fixture",
                "DSH_SUMMARY_API": "chat/completions",
            }
            if native_exec:
                model = "native-executor-fixture"
                config = [
                    {"id": "agent-default-model", "config": {"provider": "localtest", "model": model}},
                    {"id": "llm-pi-ai", "config": {"providers": {"localtest": {"displayName": "test", "apiKeyEnv": "DSH_TEST_TOKEN", "api": "openai-completions", "baseURL": endpoint, "models": [{"id": model, "name": model, "contextWindow": 65536, "maxTokens": 256}]}}}},
                    {"id": "session-title-llm", "disabled": True},
                    {"id": "agent-instructions", "disabled": True},
                ]
                (work / "model.yml").write_text(json.dumps(config))
                extra_cli.extend(["--executor-patch", str(work / "model.yml")])

            ctx_mgr = patch.dict(os.environ, env, clear=False)
            with ctx_mgr:
                if native_exec:
                    main(
                        [
                            "evolve-dsh",
                            "--dsh-repo",
                            str(repo),
                            "--dsh-tasks",
                            str(work / "tasks.json"),
                            "--seed-bundle",
                            str(seed),
                            "--output-dir",
                            str(output),
                            "--rounds",
                            str(rounds),
                            "--proposals-per-round",
                            "1",
                            "--proposer-base-url",
                            endpoint,
                            "--proposer-model",
                            "repair-fixture",
                            "--internal-memory-mode",
                            internal_memory_mode,
                            "--proposer-web-search",
                            web_search_mode,
                            "--proposer-web-search-provider",
                            "responses-web",
                            "--proposer-web-search-url",
                            endpoint,
                            *extra_cli,
                        ]
                    )
                else:
                    with patch.object(DshRuntime, "execute", fake_execute):
                        main(
                            [
                                "evolve-dsh",
                                "--dsh-repo",
                                str(repo),
                                "--dsh-tasks",
                                str(work / "tasks.json"),
                                "--seed-bundle",
                                str(seed),
                                "--output-dir",
                                str(output),
                                "--rounds",
                                str(rounds),
                                "--proposals-per-round",
                                "1",
                                "--proposer-base-url",
                                endpoint,
                                "--proposer-model",
                                "repair-fixture",
                                "--internal-memory-mode",
                                internal_memory_mode,
                                "--proposer-web-search",
                                web_search_mode,
                                "--proposer-web-search-provider",
                                "responses-web",
                                "--proposer-web-search-url",
                                endpoint,
                                *extra_cli,
                            ]
                        )
            report = json.loads((output / "dualevo_report.json").read_text())
            return report, proposer_packets, web_queries, call_counts

    def test_external_only_zero_internal_memory_runs_web_evidence_and_strips_audit_from_prompt(self):
        report, packets, web_queries, counts = self._run_ablation_arm(
            internal_memory_mode="none",
            web_search_mode="dual",
            rounds=2,
        )
        # Zero internal memory induction calls across all dimensions and wiki
        self.assertEqual(counts["summary_task_id"], 0)
        self.assertEqual(counts["summary_round_id"], 0)
        self.assertEqual(counts["summary_harness_version"], 0)
        self.assertEqual(counts["summary_harness_module"], 0)
        self.assertEqual(counts["wiki_compile"], 0)

        # Yet external web search (both content + structure via rawFallbackDecision) succeeded!
        self.assertGreaterEqual(len(web_queries), 2)
        self.assertEqual(len(packets), 2)
        for pkt in packets:
            self.assertNotIn("_audit", pkt)
            self.assertEqual(pkt["global_lessons"], {})
            problem, = pkt["problems"]
            self.assertNotIn("domain_knowledge", problem)
            self.assertNotIn("failure_mechanism", problem)
            self.assertTrue(all("task_summary" not in r and r["match"] != "same_task_history"
                                for r in problem["failure_cases"] + problem["success_cases"]))
            pkt = problem["external_knowledge"]
            self.assertEqual(len(pkt["web_content_clues"]), 1)
            self.assertEqual(pkt["web_content_clues"][0]["anchor_kind"], "decision")
            self.assertEqual(len(pkt["web_structural_patterns"]), 1)

        # Verify Point-3 audit telemetry in dualevo_report.json
        self.assertEqual(
            report["epistemic_config"]["internal_memory_mode"],
            "none",
        )
        self.assertEqual(report["epistemic_config"]["proposer_web_search"], "dual")
        r1 = report["rounds"][0]
        self.assertEqual(r1["web_audit"]["content_clues_accepted"], 1)
        self.assertEqual(r1["web_audit"]["structural_patterns_accepted"], 1)
        self.assertEqual(r1["stream_runtime_telemetry"]["res_search_calls"], 3)
        self.assertEqual(r1["stream_runtime_telemetry"]["res_search_internal_hits"], 3)
        self.assertEqual(r1["stream_runtime_telemetry"]["res_search_external_hits"], 3)
        self.assertEqual(r1["stream_runtime_telemetry"]["hook_trigger_firings"], 3)
        self.assertEqual(r1["stream_runtime_telemetry"]["pruned_tool_results"], 6)

        # Round 2 mutates `tool/diagnostic/diag_identifier` + `workflow/phase/copy` and reaches 3/3 on pareto
        r2_cand = report["rounds"][1]["candidates"][0]
        self.assertIn("tool/diagnostic/diag_identifier", r2_cand["changed_module_paths"])
        self.assertIn("workflow/phase/copy", r2_cand["changed_module_paths"])
        self.assertEqual(report["final_vs_seed_transitions"]["fail_to_pass"], ["p-1", "p-2"])
        self.assertEqual(report["final_vs_seed_transitions"]["pass_to_fail"], [])
        self.assertEqual(report["final_vs_seed_transitions"]["net_pass_delta"], 2)

    def test_task_contrast_vs_in_domain_full_vs_cross_domain_modes(self):
        cross_index = {
            "schema": "wiki-structure/v1",
            "domain": "clinical_ehr",
            "usage": "training_only",
            "entries": [
                {
                    "topic_id": "xdom-page-1",
                    "task_ids": ["ehr-1", "ehr-2"],
                    "families": ["ehr"],
                    "title": "Opaque String Token Handling",
                    "problem_signature": "Leading zero stripped during string coercion.",
                    "applicable_conditions": "Extracting zero-padded string codes.",
                    "observed_approaches": "Copy raw substring verbatim.",
                    "acceptance_conditions": "Exact string match against source.",
                    "limits": "Only for opaque string identifiers.",
                    "example_refs": ["trace/ehr-1/1"],
                    "counterevidence_refs": [],
                    "signature": {
                        "roles": ["source_record"],
                        "goals": ["preserve_representation"],
                        "observations": ["leading_zero_loss"],
                        "operations": ["compare_values"],
                        "failures": ["lossy_conversion"],
                        "acceptance": ["verbatim_match"],
                    },
                }
            ],
        }

        # 1) task_contrast: induces task_id only, keeps same_task_history, suppresses round/harness/module/wiki/cross_domain
        rep_tc, pkts_tc, _, counts_tc = self._run_ablation_arm(
            internal_memory_mode="task_contrast",
            web_search_mode="none",
            cross_domain_index_payload=cross_index,
            rounds=2,
        )
        self.assertGreater(counts_tc["summary_task_id"], 0)
        self.assertEqual(counts_tc["summary_round_id"], 0)
        self.assertEqual(counts_tc["summary_harness_version"], 0)
        self.assertEqual(counts_tc["summary_harness_module"], 0)
        self.assertEqual(counts_tc["wiki_compile"], 0)
        tc, = pkts_tc[0]["problems"]
        self.assertTrue(tc["failure_cases"][0]["task_summary"])
        self.assertEqual(pkts_tc[0]["global_lessons"], {})
        self.assertNotIn("domain_knowledge", tc)
        self.assertNotIn("transferable_patterns", tc)
        # Round 2 has longitudinal history or current contrast; verify mode recorded
        self.assertEqual(rep_tc["rounds"][0]["memory_audit"]["mode"], "task_contrast")

        # 2) in_domain_full: induces task + round + harness + stream_delta + pareto_delta + wiki, but suppresses cross_domain_pages
        _, pkts_in, _, counts_in = self._run_ablation_arm(
            internal_memory_mode="in_domain_full",
            web_search_mode="none",
            cross_domain_index_payload=cross_index,
            rounds=2,
            native_exec=True,
        )
        self.assertGreater(counts_in["summary_round_id"], 0)
        self.assertGreater(counts_in["summary_harness_version"], 0)
        self.assertEqual(counts_in["summary_harness_module"], 0)
        self.assertGreater(counts_in["delta_D_stream"], 0)
        self.assertGreater(counts_in["delta_D_pareto"], 0)
        self.assertGreater(counts_in["wiki_compile"], 0)
        self.assertNotIn("transferable_patterns", pkts_in[0]["problems"][0])

        # 3) cross_domain: populates cross_domain_pages from cross_domain_index.json
        rep_xd, pkts_xd, _, counts_xd = self._run_ablation_arm(
            internal_memory_mode="cross_domain",
            web_search_mode="none",
            cross_domain_index_payload=cross_index,
            rounds=1,
        )
        self.assertGreater(counts_xd["structure_profile"], 0)
        self.assertIn("transferable_patterns", pkts_xd[0]["problems"][0])
        self.assertEqual(pkts_xd[0]["problems"][0]["transferable_patterns"][0]["topic_id"], "xdom-page-1")
        self.assertEqual(
            rep_xd["rounds"][0]["candidates"][0]["epistemic_audit"]["memory_audit"]["cross_domain_page_count"],
            1,
        )

    def test_runtime_telemetry_and_pareto_transitions_helpers(self):
        row = {
            "parsed": {
                "steps": [
                    {"tool": "diag_parse", "output_excerpt": "ok", "is_error": False},
                    {"tool": "subagent_checker", "output_excerpt": "done", "is_error": False},
                    {"tool": "res_memory", "output_excerpt": "saved", "is_error": False},
                    {"tool": "skill", "output_excerpt": "loaded", "is_error": False},
                    {
                        "tool": "bash",
                        "output_excerpt": "Tool unavailable during this phase: bash",
                        "is_error": True,
                    },
                ]
            },
            "raw_trajectory": [
                {
                    "event": {
                        "type": "user/message",
                        "data": {
                            "source": {"plugin": "resource-recall"},
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        [{"id": "m1", "source": "memory"}, {"id": "e1", "source": "external"}]
                                    ),
                                }
                            ],
                        },
                    }
                },
                {
                    "event": {
                        "type": "user/message",
                        "data": {"source": {"plugin": "hook-stop-gate"}, "content": []},
                    }
                },
            ],
        }
        s = summarize_runtime_row(row)
        self.assertEqual(s["total_tool_calls"], 5)
        self.assertEqual(s["diagnostic_calls"], 1)
        self.assertEqual(s["subagent_calls"], 1)
        self.assertEqual(s["res_memory_calls"], 1)
        self.assertEqual(s["skill_calls"], 1)
        self.assertEqual(s["workflow_blocked_calls"], 1)
        self.assertEqual(s["auto_recall_injections"], 1)
        self.assertEqual(s["res_search_internal_hits"], 1)
        self.assertEqual(s["res_search_external_hits"], 1)
        self.assertEqual(s["stop_gate_blocks"], 1)

        agg = aggregate_sweep_telemetry([row, row])
        self.assertEqual(agg["runs"], 2)
        self.assertEqual(agg["diagnostic_calls"], 2)

        base = BundleEvalSummary(
            "rev0",
            "H0",
            "C0+C1",
            [
                TaskEvalResult("t1", "r1", "rev0", True, 1.0, 10, "d"),
                TaskEvalResult("t2", "r2", "rev0", False, 0.0, 10, "d"),
                TaskEvalResult("t3", "r3", "rev0", True, 1.0, 10, "d"),
            ],
        )
        cand = BundleEvalSummary(
            "rev1",
            "H1",
            "C0+C1",
            [
                TaskEvalResult("t1", "r4", "rev1", False, 0.0, 10, "d"),
                TaskEvalResult("t2", "r5", "rev1", True, 1.0, 10, "d"),
                TaskEvalResult("t3", "r6", "rev1", True, 1.0, 10, "d"),
            ],
        )
        tr = compute_eval_transitions(cand, base)
        self.assertEqual(tr["fail_to_pass"], ["t2"])
        self.assertEqual(tr["pass_to_fail"], ["t1"])
        self.assertEqual(tr["pass_to_pass_count"], 1)
        self.assertEqual(tr["net_pass_delta"], 0)

    def test_clean_h0_unlocks_all_8_parts_and_executor_no_search_flag(self):
        repo = _find_dsh_complex_repo()
        h0 = NativeResources.load(repo / "examples/h0")
        self.assertEqual(h0.editable, COMPLEX_PARTS)
        self.assertEqual(tuple(h0.parts.keys()), COMPLEX_PARTS)
        self.assertTrue(h0.parts["tool"]["bashDescriptionOptional"])
        self.assertFalse(h0.parts["policy"]["pruning"]["enabled"])
        self.assertFalse(h0.parts["policy"]["retrieval"]["autoStepRecall"])
        self.assertEqual(h0.parts["policy"]["retrieval"]["externalTriggerMode"], "never")
        self.assertNotIn("allow", h0.parts["workflow"]["phases"]["solve"])

        # Verify nested path edits succeed directly on clean H0 without NoneType errors
        r1 = NativeResources(
            apply_resource_edit(
                h0,
                "hooks",
                {"component": "hooks", "path": ["preToolGuards", "bash"], "value": {"forbidArgRegex": {"command": "BLOCK_MARKER"}, "message": "Blocked marker"}},
            )
        )
        r2 = NativeResources(
            apply_resource_edit(
                r1,
                "policy",
                {"component": "policy", "path": ["pruning", "enabled"], "value": True},
            )
        )
        r3 = NativeResources(
            apply_resource_edit(
                r2,
                "tool",
                {
                    "component": "tool",
                    "path": ["diagnostics", "diag_probe"],
                    "value": {"description": "Probe", "parameters": {}, "timeoutSec": 5, "pythonCode": "print('ok')"},
                },
            )
        )
        r4 = NativeResources(
            apply_resource_edit(
                r3,
                "subagents",
                {
                    "component": "subagents",
                    "path": ["verifier"],
                    "value": {"description": "Verify", "mode": "spawn", "persona": "Check", "maxDepth": 1, "toolFilter": {"allow": ["read"]}},
                },
            )
        )
        self.assertIn("bash", r4.parts["hooks"]["preToolGuards"])
        self.assertTrue(r4.parts["policy"]["pruning"]["enabled"])
        self.assertIn("diag_probe", r4.parts["tool"]["diagnostics"])
        self.assertIn("verifier", r4.parts["subagents"])

        # Verify --executor-no-search CLI flag and DshRuntime wiring
        parsed = build_parser().parse_args(
            ["evolve-dsh", "--dsh-tasks", "tasks.json", "--output-dir", "out", "--executor-no-search"]
        )
        self.assertTrue(parsed.executor_no_search)
        with tempfile.TemporaryDirectory() as tmp:
            rt = DshRuntime(repo, Path(tmp), None, 30, None, no_search=True)
            self.assertTrue(rt.no_search)
            draft = Path(tmp) / "edited"
            draft.mkdir()
            for name, value in r4.parts.items():
                (draft / f"{name}.json").write_text(json.dumps(value))
            published = rt.publish(draft)
            checkout = Path(tmp) / "checkout"
            rt.command("checkout", published, checkout)
            self.assertEqual(NativeResources.load(checkout).parts, r4.parts)



if __name__ == "__main__":
    unittest.main()
