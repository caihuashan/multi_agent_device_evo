"""End-to-end verification of DualEvo's native Lily closed-loop stream_memory evolution."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dual_evo.cli import _default_lily_repo, run_mock_domain
from dual_evo.proposer import _appworld_workflow_spec


def _sse_json_response(obj: dict[str, Any]) -> bytes:
    text = json.dumps(obj, ensure_ascii=False)
    chunks = [
        {"id": "cmpl-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
        {"id": "cmpl-1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


class LilyStreamMemoryClosedLoopTest(unittest.TestCase):
    def test_two_round_lily_native_closed_loop_psuw_and_pareto_gate(self) -> None:
        stage1_plans: list[dict[str, Any]] = []
        stage2_packets: list[dict[str, Any]] = []
        lily_distill_calls: list[str] = []

        class ProposerAndMemoryLLMHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")
                body = json.loads(raw)
                stream = bool(body.get("stream", False))
                messages = body.get("messages") or []
                sys_text = "\n".join(
                    m.get("content", "") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
                    for m in messages
                    if m.get("role") == "system"
                )
                user_text = "\n".join(
                    m.get("content", "") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
                    for m in messages
                    if m.get("role") == "user"
                )

                # 1. Stage 1 planning (`select_directions` in `dual_evo/stream_planning.py`)
                if "Select repair directions for this incumbent" in sys_text:
                    payload = json.loads(user_text)
                    stage1_plans.append(payload)
                    evidence = payload["evidence"]
                    stream_rows = [card["stream"] for card in evidence if "stream" in card]
                    failures = [r["task_id"] for r in stream_rows if r["outcome"] == "failure"]
                    passed = [r["task_id"] for r in stream_rows if r["outcome"] == "success"]
                    pagination_fails = [tid for tid in failures if tid.startswith(("awsA_", "awsB_"))]
                    submit_fails = [tid for tid in failures if tid.startswith("awsC_")]
                    if pagination_fails:
                        answer: dict[str, Any] = {
                            "directions": [
                                {
                                    "title": "Exhaustive pagination and API verification",
                                    "rationale": "Failing Venmo/Spotify stream runs stop after page 0 instead of iterating page_index.",
                                    "task_ids": pagination_fails,
                                    "protect_task_ids": passed[:1],
                                }
                            ]
                        }
                    elif submit_fails:
                        answer = {
                            "directions": [
                                {
                                    "title": "Completion gate before stopping on AppWorld mutations",
                                    "rationale": "Todoist mutation stream run closes tasks but stops before complete_task.",
                                    "task_ids": submit_fails,
                                    "protect_task_ids": passed[:2],
                                }
                            ]
                        }
                    else:
                        answer = {"directions": []}

                # 2. Stage 2 directional proposal (`_refine_directional_proposal_via_llm` in `dual_evo/proposer.py`)
                elif len(messages) == 1 and "Current stream failure trajectories" in user_text:
                    packet_line = next(
                        ln for ln in user_text.splitlines() if ln.startswith("{") and '"failure_run_ids"' in ln
                    )
                    packet = json.loads(packet_line)
                    stage2_packets.append(packet)
                    refs = [run["steps"][-1]["ref"] for run in packet["comparison"] if run.get("steps")]
                    fail_tasks = [
                        run["task_id"]
                        for run in packet["comparison"]
                        if run.get("outcome") == "failure"
                    ]
                    if any(tid.startswith(("awsA_", "awsB_")) for tid in fail_tasks):
                        answer = {
                            "evidence_refs": refs[:3],
                            "rationale": "Add Exhaustive Pagination prompt rule, API checklist skill, and bash tool guidance.",
                            "prompt_section": (
                                "Exhaustive Pagination Protocol: Always inspect API contracts via "
                                "`apis.api_docs.show_api_doc(app, api)` and iterate `page_index = 0, 1, ...` "
                                "until an empty page `[]` is returned before aggregating results."
                            ),
                            "skill_name": "appworld-pagination-playbook",
                            "skill": {
                                "description": "Paginate AppWorld list endpoints exhaustively until empty page.",
                                "body": (
                                    "# AppWorld Pagination Playbook\n\n"
                                    "Loop `page_index = 0, 1, ...` until `[]` is returned before computing totals."
                                ),
                            },
                            "tool_name": "bash",
                            "tool_guidance": (
                                "When calling `python3 aw.py`, loop `page_index` until an empty list is returned."
                            ),
                        }
                    else:
                        answer = {
                            "evidence_refs": refs[:3],
                            "rationale": "Install lily.workflow/v2 completion gate blocking stop before complete_task.",
                            "workflow": _appworld_workflow_spec(2),
                        }

                # 3. Lily MemoryService LLM distillation (`episode` / `wiki` / `insight`)
                elif "operational Markdown Wiki" in sys_text:
                    lily_distill_calls.append("wiki")
                    answer = {
                        "slug": "appworld-pagination-and-submission",
                        "title": "AppWorld Pagination and Task Completion Verification",
                        "summary": "Iterate paginated AppWorld endpoints until empty and verify complete_task before stopping.",
                        "tags": ["appworld", "pagination", "completion"],
                        "rules": [
                            "Iterate page_index = 0, 1, ... until [] before computing aggregates.",
                            "Ensure apis.supervisor.complete_task(...) reports task_completed=true before stopping.",
                        ],
                        "whenToApply": "Multi-step AppWorld API queries and state mutations.",
                        "whenNotToApply": "Single-object read-only lookups.",
                        "mechanismSlug": "exhaustive-enumeration-and-commit-gate",
                    }
                elif "cross-domain" in sys_text.lower() or "decontextualized" in sys_text.lower():
                    lily_distill_calls.append("insight")
                    answer = {
                        "slug": "exhaustive-enumeration-and-commit-gate",
                        "title": "Exhaustive Collection Traversal and Explicit Commit Gate",
                        "summary": "Paginate collection queries until exhaustion and gate termination on explicit state commit.",
                        "tags": ["pagination", "verification", "commit-gate"],
                        "rules": [
                            "Traverse paginated endpoints until empty page before aggregation.",
                            "Block agent termination until explicit commit acknowledgement is observed.",
                        ],
                        "whenToApply": "Paginated APIs and stateful task environments.",
                        "whenNotToApply": "Stateless single-turn answers.",
                    }
                else:
                    lily_distill_calls.append("episode")
                    answer = {
                        "title": "Synthesized Episode Analysis",
                        "summary": "Contrast passing and failing runs to isolate pagination and submission gaps.",
                        "rules": [
                            "Loop page_index until empty list.",
                            "Call complete_task before final response.",
                        ],
                        "whenToApply": "AppWorld API tasks.",
                        "whenNotToApply": "Trivial no-op checks.",
                    }

                if stream:
                    payload_bytes = _sse_json_response(answer)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(payload_bytes)
                    self.wfile.flush()
                    return

                encoded = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        with ThreadingHTTPServer(("127.0.0.1", 0), ProposerAndMemoryLLMHandler) as server, tempfile.TemporaryDirectory() as tmp:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.shutdown)

            out_dir = Path(tmp) / "run_out"
            proposer_url = f"http://127.0.0.1:{server.server_port}/v1"
            report = run_mock_domain(
                domain="appworld",
                layer_mode="C0+C1",
                consolidation_mode="stream_memory",
                rounds=2,
                proposals_per_round=2,
                pareto_size=2,
                lily_repo=_default_lily_repo(),
                output_dir=out_dir,
                proposer_base_url=proposer_url,
                proposer_api_key="test-key",
                enable_lily_memory=True,
                memory_bank_id="appworld-closed-loop-test",
                memory_service_model="proposer/gpt-6.2-sol",
            )
            server.shutdown()
            thread.join()

            # 1. Verify monotonic D_pareto progression across Round 0 -> Round 1 -> Round 2 + Val/Test
            self.assertEqual(report["seed_pareto"]["pass_rate"], 0.0)
            self.assertEqual(report["final_pareto"]["pass_rate"], 1.0)
            self.assertEqual(report["final_val"]["pass_rate"], 1.0)
            self.assertEqual(report["final_test"]["pass_rate"], 1.0)

            logs = report["round_logs"]
            self.assertEqual(len(logs), 2)

            # Round 1: H0 sweeps D_stream -> proposes P + S + U -> D_pareto rises 0.0 -> 0.5 -> promoted!
            r1 = logs[0]
            self.assertEqual(r1["mounted_base_before_round"], "phi_0_seed")
            self.assertNotEqual(r1["mounted_base_after_round"], "phi_0_seed")
            r1_decisions = [d for d in r1["stream_proposal_decisions"] if d["components"]]
            self.assertEqual(len(r1_decisions), 1)
            self.assertEqual(sorted(r1_decisions[0]["components"]), ["P", "S", "U"])
            self.assertTrue(r1_decisions[0]["step_refs"])

            # Round 2: Round 1 winner sweeps D_stream -> proposes W (`lily.workflow/v2`) -> D_pareto rises 0.5 -> 1.0!
            r2 = logs[1]
            self.assertEqual(r2["mounted_base_before_round"], r1["mounted_base_after_round"])
            self.assertNotEqual(r2["mounted_base_after_round"], r2["mounted_base_before_round"])
            self.assertGreater(r2["stream_summary"]["pass_rate"], r1["stream_summary"]["pass_rate"])
            r2_decisions = [d for d in r2["stream_proposal_decisions"] if d["components"]]
            self.assertEqual(len(r2_decisions), 1)
            self.assertEqual(r2_decisions[0]["components"], ["W"])
            self.assertTrue(r2_decisions[0]["step_refs"])

            # 2. Verify Lily MemoryBank 4-tier entries, multi-dimensional episodes, and zero holdout leakage
            mem_summary = report["memory_summary"]
            self.assertIsNotNone(mem_summary)
            self.assertEqual(mem_summary["bank_id"], "appworld-closed-loop-test")
            by_layer = mem_summary["active_by_layer"]
            self.assertGreaterEqual(by_layer.get("trajectory", 0), 8)  # 4 stream tasks * 2 rounds (100% pass+fail ingested)
            self.assertGreaterEqual(by_layer.get("episode", 0), 8)     # 4 task + 2 harness + 2 round episodes
            self.assertGreaterEqual(by_layer.get("wiki", 0), 1)
            self.assertGreaterEqual(by_layer.get("insight", 0), 1)

            ep_dims = mem_summary["episode_by_dimension"]
            self.assertEqual(ep_dims.get("task"), 4)
            self.assertEqual(ep_dims.get("harness"), 2)
            self.assertEqual(ep_dims.get("round"), 2)

            # Verify Stage 1 planner received task, harness, round, wiki, and insight cards from Lily MemoryBank
            self.assertEqual(len(stage1_plans), 2)
            r2_evidence = stage1_plans[1]["evidence"]
            self.assertTrue(any("harness" in c for c in r2_evidence))
            self.assertTrue(any("round" in c for c in r2_evidence))
            self.assertTrue(any("wiki" in c for c in r2_evidence))
            self.assertTrue(any("insight" in c for c in r2_evidence))
            self.assertTrue(any("stream" in c and c["task_memory"]["summary"] for c in r2_evidence))

            # Verify Stage 2 proposer packet carried Lily native backend marker, comparison steps, lessons, wiki, and cross_domain_pages
            self.assertEqual(len(stage2_packets), 2)
            for pkt in stage2_packets:
                self.assertEqual(pkt["memory_backend"], "lily")
                self.assertTrue(pkt["comparison"])
                self.assertTrue(pkt["summary_ids"])
                self.assertTrue(pkt.get("evidence", {}).get("lessons") or pkt.get("review"))
                self.assertTrue(pkt["wiki_pages"])
                self.assertTrue(pkt["cross_domain_pages"])

            # Verify persisted stream_memory/round_XX.json reports and strict D_pareto/val/test isolation
            r2_mem_report = json.loads(Path(r2["stream_memory_file"]).read_text(encoding="utf-8"))
            self.assertEqual(r2_mem_report["memory_backend"], "lily")
            group_dims = {g["dimension"] for g in r2_mem_report["groups"]}
            self.assertEqual(group_dims, {"task_id", "harness_id", "round_id"})
            ingested_task_ids = {
                g["value"] for g in r2_mem_report["groups"] if g["dimension"] == "task_id"
            }
            self.assertTrue(all(tid.startswith(("awsA_", "awsB_", "awsC_")) for tid in ingested_task_ids))
            self.assertFalse(any(tid.startswith(("awp", "awval_", "awtest_")) for tid in ingested_task_ids))
            self.assertTrue({"wiki", "insight"}.issubset(set(lily_distill_calls)))

    def test_cli_flags_and_zero_step_comparison_fallback(self) -> None:
        from dual_evo.cli import _build_lily_provider_config, build_parser
        from dual_evo.lily_stream_memory import _StreamRunRef, _build_comparison

        args = build_parser().parse_args(
            [
                "evolve",
                "--domain",
                "appworld",
                "--layer-mode",
                "C0+C1",
                "--consolidation-mode",
                "stream_memory",
                "--enable-lily-memory",
                "--memory-episode-dimensions",
                "task,harness,round",
                "--memory-service-model",
                "copilot/gpt-6.2-sol",
                "--output-dir",
                "/tmp/dualevo-cli-check",
            ]
        )
        self.assertEqual(args.consolidation_mode, "stream_memory")
        self.assertTrue(args.enable_lily_memory)
        self.assertEqual(args.memory_episode_dimensions, "task,harness,round")
        self.assertEqual(args.memory_service_model, "copilot/gpt-6.2-sol")

        cfg = _build_lily_provider_config(
            "openai/Qwen3.5-4B",
            "http://127.0.0.1:8000/v1",
            "exec-key",
            service_model="copilot/gpt-6.2-sol",
            service_base_url="http://127.0.0.1:4141/v1",
            service_api_key="copilot-key",
        )
        self.assertIsNotNone(cfg)
        self.assertIn("openai", cfg["providers"])
        self.assertIn("copilot", cfg["providers"])
        self.assertEqual(cfg["providers"]["copilot"]["models"], [{"id": "gpt-6.2-sol"}])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "round_01_stream.jsonl"
            row = {
                "phase": "stream",
                "round_idx": 1,
                "task": {"task_id": "t_zero", "domain": "appworld", "split": "train", "prompt": "Check status."},
                "eval_result": {"run_id": "run_zero_1", "passed": False, "score": 0.0},
                "parsed": {
                    "steps": [],
                    "final_assistant_text": "Stopped immediately without invoking any tool.",
                    "verifier_summary": "AssertionError: task not completed",
                },
            }
            raw_bytes = (json.dumps(row) + "\n").encode("utf-8")
            p.write_bytes(raw_bytes)
            ref = _StreamRunRef(
                run_id="run_zero_1",
                task_id="t_zero",
                round_id=1,
                harness_version="sha256_h0",
                candidate_id="phi_0_seed",
                outcome="failure",
                score=0.0,
                has_steps=False,
                path=p,
                offset=0,
                length=len(raw_bytes),
            )
            comp = _build_comparison(ref, "current_failure")
            self.assertEqual(len(comp["steps"]), 1)
            self.assertEqual(comp["steps"][0]["ref"], "trace/run_zero_1/steps/0")
            self.assertTrue(comp["steps"][0]["error"])


if __name__ == "__main__":
    unittest.main()
