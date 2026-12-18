"""End-to-end tests for two-layer proposer web evidence (responses-web priority) in DualEvo + DSH."""
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from dual_evo.cli import main
from dual_evo.dsh_backend import DshRuntime
from dual_evo.proposer import OpenAICompatibleClusterProposer
from dual_evo.stream_memory import StreamMemory
from dual_evo.types import (
    BundleDraft,
    BundleEvalSummary,
    DualEvoArchiveEntry,
    FailureCluster,
    OrthogonalRepairDirection,
    TaskEvalResult,
)


def _find_dsh_repo() -> Path:
    env_repo = os.environ.get("DSH_COMPLEX_REPO")
    if env_repo and (Path(env_repo) / "modules/induction.mjs").is_file():
        return Path(env_repo)
    for candidate in (
        Path(__file__).resolve().parents[2] / "dsh_complex",
        Path(__file__).resolve().parents[3] / "harness_v/dsh_complex",
    ):
        if (candidate / "modules/induction.mjs").is_file():
            return candidate
    raise unittest.SkipTest("dsh checkout not found")


class ProposerWebEvidenceTest(unittest.TestCase):
    def test_evolve_dsh_dual_responses_web_populates_packet_and_audit(self):
        repo = _find_dsh_repo()
        responses_web_queries = []
        proposer_packets = []
        run_seq = {"n": 0}

        def fake_execute(rt_self, task, phase, round_id, candidate, domain, work):
            run_seq["n"] += 1
            rid = f"run-{round_id}-{phase}-{run_seq['n']}"
            raw_text = next(iter(task.get("files", {}).values()), "")
            value = re.search(r"VALUE=([A-Za-z0-9]+)", raw_text).group(1)
            prompt_text = str(candidate.draft.parts.get("prompt", "")).lower()
            emitted = value if (not value.isalpha() or "case" in prompt_text) else value.lower()
            passed = emitted == task["expected"]
            score = 1.0 if passed else 0.0
            steps = [
                {
                    "index": 1,
                    "role": "assistant",
                    "tool_name": "read",
                    "tool_args": {"file_path": "record.txt"},
                    "content": "",
                },
                {
                    "index": 2,
                    "role": "tool",
                    "tool_name": "read",
                    "content": raw_text.strip(),
                },
                {
                    "index": 3,
                    "role": "assistant",
                    "content": emitted,
                },
            ]
            result = TaskEvalResult(
                task_id=task["task_id"],
                run_id=rid,
                bundle_digest=candidate.bundle_digest,
                passed=passed,
                score=score,
                total_tokens=42,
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
                "raw_trajectory": [{"id": rid, "outcome": "success" if passed else "failure"}],
            }
            return record, result

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/v1/responses" and "tools" in body:
                    user_item = body["input"][-1]["content"] if isinstance(body["input"], list) else body["input"]
                    responses_web_queries.append(user_item)
                    payload = {
                        "output": [
                            {
                                "type": "web_search_call",
                                "action": {
                                    "sources": [
                                        {
                                            "url": "https://datatracker.ietf.org/doc/html/rfc4180",
                                            "title": "Identifier Formatting Rules",
                                            "snippet": "Preserve case sensitivity and leading zeroes in string identifiers.",
                                        }
                                    ]
                                },
                            },
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "String identifiers must retain case and leading zeros verbatim.",
                                        "annotations": [
                                            {
                                                "type": "url_citation",
                                                "url": "https://datatracker.ietf.org/doc/html/rfc4180",
                                                "title": "RFC 4180",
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
                sys_prompt = messages[0]["content"]
                user_payload = json.loads(messages[1]["content"])
                if "Encode a decision description" in sys_prompt:
                    reply = {
                        "roles": ["source_record"],
                        "goals": ["preserve_representation"],
                        "observations": ["leading_zero_loss"],
                        "operations": ["compare_values"],
                        "failures": ["lossy_conversion"],
                        "acceptance": ["verbatim_match"],
                    }
                elif "Allowed labels:" in sys_prompt:
                    reply = {
                        "roles": ["item"],
                        "goals": ["respect_constraint"],
                        "observations": ["representation_loss"],
                        "acceptance": ["reference_alignment"],
                    }
                elif "search query" in sys_prompt:
                    reply = {"query": "records stream-1 preserve case leading zero string identifier"}
                elif "technical clue" in sys_prompt:
                    reply = {
                        "claim": "Treat alphanumeric identifiers as opaque strings without lowercasing.",
                        "precondition": "Copying literal identifiers from key-value records.",
                        "verification": "Compare character-by-character against raw file text.",
                        "source_urls": ["https://datatracker.ietf.org/doc/html/rfc4180"],
                    }
                elif "verification mechanism" in sys_prompt:
                    reply = {
                        "mechanism": "Compare emitted identifier representation directly against source observation before stopping.",
                        "observable_trigger": "Extracted token undergoes formatting or case normalization.",
                        "closure_check": "Exact byte-level match against observed source value.",
                        "source_urls": ["https://datatracker.ietf.org/doc/html/rfc4180"],
                    }
                elif "Analyze paired harness runs" in messages[0]["content"]:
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
                    refs = [r["steps"][0]["ref"] for p in user_payload["evidence"]["problems"] for r in p["failure_cases"] + p["success_cases"]]
                    reply = {
                        "component": "prompt",
                        "direction": "Preserve the exact source representation",
                        "value": "Preserve exact case when copying literal identifiers.",
                        "evidence_refs": refs,
                        "rationale": "Preserve exact case verified against local comparison steps.",
                    }
                elif "parent" in user_payload:
                    cases = [c["stream"] for c in user_payload["evidence"] if "stream" in c]
                    reply = {
                        "directions": [
                            {
                                "title": "Preserve case",
                                "rationale": "Representation loss",
                                "task_ids": [c["task_id"] for c in cases if c["outcome"] == "failure"][:1],
                                "protect_task_ids": [c["task_id"] for c in cases if c["outcome"] == "success"][:1],
                            }
                        ]
                    }
                elif "round_context" in user_payload:
                    cards = user_payload.get("cards", user_payload.get("items", []))
                    reply = {"pages" if "cards" in user_payload else "topics": [], "pending": [c["id"] for c in cards]}
                elif "cards" in user_payload:
                    reply = {"pages": [], "pending": [c["id"] for c in user_payload["cards"]]}
                else:
                    items = user_payload.get("items", [])
                    first_run = items[0].get("run") if items and isinstance(items[0], dict) else None
                    ref = first_run if isinstance(first_run, str) else (first_run.get("ref") if isinstance(first_run, dict) else None)
                    findings = []
                    if user_payload.get("dimension") == "task_id" and ref:
                        if isinstance(first_run, str):
                            findings = [
                                {
                                    "claim": "Preserve the observed identifier.",
                                    "when_to_apply": "Reading VALUE= token from record.txt",
                                    "action": "Copy verbatim characters.",
                                    "stop_condition": "Exact source match",
                                    "confidence": "medium",
                                    "target_component": "prompt",
                                    "evidence": [ref],
                                    "counterevidence": [],
                                }
                            ]
                        else:
                            findings = [
                                {
                                    "goal": "Return exact identifier after VALUE=.",
                                    "trigger": "Reading VALUE= token from record.txt",
                                    "attempt_result": "Returned lowercased token instead of original case.",
                                    "action": "Copy verbatim characters.",
                                    "stop_or_skip": "Skip normalization.",
                                    "component": "prompt",
                                    "change": "Preserve case.",
                                    "test": "Compare against source VALUE= line.",
                                    "evidence": [ref],
                                    "counterevidence": [],
                                }
                            ]
                    reply = {"summary": "Preserve exact identifier case.", "findings": findings}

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
            tasks = {
                "domain": "records",
                "stream": [
                    {
                        "task_id": "stream-0",
                        "group_key": "records",
                        "expected": "ready",
                        "files": {"record.txt": "VALUE=ready\n"},
                        "prompt": "Read record.txt and return VALUE=.",
                    },
                    {
                        "task_id": "stream-1",
                        "group_key": "records",
                        "expected": "MkQ",
                        "files": {"record.txt": "VALUE=MkQ\n"},
                        "prompt": "Read record.txt and return VALUE=.",
                    },
                ],
                "pareto": [
                    {
                        "task_id": "pareto-0",
                        "group_key": "records",
                        "expected": "YrA",
                        "files": {"record.txt": "VALUE=YrA\n"},
                        "prompt": "Read record.txt and return VALUE=.",
                    }
                ],
            }
            (work / "tasks.json").write_text(json.dumps(tasks))
            env = {
                "DSH_COMPLEX_REPO": str(repo),
                "DSH_SUMMARY_BASE_URL": endpoint,
                "DSH_SUMMARY_MODEL": "summary-fixture",
                "DSH_SUMMARY_API": "chat/completions",
            }
            with patch.dict(os.environ, env, clear=False), patch.object(DshRuntime, "execute", fake_execute):
                main(
                    [
                        "evolve-dsh",
                        "--dsh-repo",
                        str(repo),
                        "--dsh-tasks",
                        str(work / "tasks.json"),
                        "--output-dir",
                        str(output),
                        "--rounds",
                        "1",
                        "--proposals-per-round",
                        "1",
                        "--proposer-base-url",
                        endpoint,
                        "--proposer-model",
                        "repair-fixture",
                        "--proposer-web-search",
                    ]
                )

            # Layer 1 (content) + Layer 2 (structural) both executed against /v1/responses.
            self.assertEqual(len(responses_web_queries), 2)
            # Content query stripped task_id "stream-1" and domain "records".
            self.assertTrue(all("stream-1" not in q and "records" not in q for q in responses_web_queries))
            self.assertEqual(len(proposer_packets), 1)
            pkt = proposer_packets[0]["problems"][0]["external_knowledge"]
            self.assertEqual(len(pkt["web_content_clues"]), 1)
            self.assertEqual(pkt["web_content_clues"][0]["anchor_kind"], "task_finding")
            self.assertEqual(len(pkt["web_structural_patterns"]), 1)
            report = json.loads((output / "dualevo_report.json").read_text())
            cand_audit = report["rounds"][0]["candidates"][0]
            self.assertEqual(cand_audit["web_content_clue_ids"], [pkt["web_content_clues"][0]["id"]])
            self.assertEqual(cand_audit["web_structural_pattern_ids"], [pkt["web_structural_patterns"][0]["id"]])
            self.assertEqual(cand_audit["gate"]["pass_rate"], 1.0)

    def test_default_stream_memory_keeps_web_search_disabled_by_default(self):
        repo = _find_dsh_repo()
        proposer = OpenAICompatibleClusterProposer(
            base_url="http://127.0.0.1:4141/v1", api_key="test-token", model="gpt-6.2-sol"
        )
        with tempfile.TemporaryDirectory() as tmp:
            clean_env = {k: v for k, v in os.environ.items() if not k.startswith("DSH_WEB_SEARCH")}
            with patch.dict(os.environ, clean_env, clear=True):
                mem_off = StreamMemory(tmp, proposer, dsh_repo=repo)
                self.assertNotIn("DSH_WEB_SEARCH_MODE", mem_off.env)

                mem_on = StreamMemory(tmp, proposer, dsh_repo=repo, web_search_mode="dual")
                self.assertEqual(mem_on.env["DSH_WEB_SEARCH_MODE"], "dual")
                self.assertEqual(mem_on.env["DSH_WEB_SEARCH_PROVIDER"], "responses-web")
                self.assertEqual(mem_on.env["DSH_WEB_SEARCH_URL"], "http://127.0.0.1:4141/v1")
                self.assertEqual(mem_on.env["DSH_WEB_SEARCH_MODEL"], "gpt-6.2-sol")

    def test_lily_proposer_records_web_evidence_ids_and_soft_routing_prompt(self):
        captured_prompts = []

        def fake_chat(*, messages, **kwargs):
            captured_prompts.append(messages[0]["content"])
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "rationale": "Scope syntax clue to tool_guidance.",
                                    "evidence_refs": ["trace/fail_1/1", "trace/pass_1/1"],
                                    "tool_guidance": {"bash": "Cast integer division operands to REAL in SQLite."},
                                }
                            )
                        }
                    }
                ]
            }

        proposer = OpenAICompatibleClusterProposer(
            base_url="http://127.0.0.1:4141/v1", api_key="test-token", model="gpt-6.2-sol"
        )
        seed = BundleDraft()
        parent = DualEvoArchiveEntry(
            candidate_id="phi_0_seed",
            bundle_digest="sha256:" + "0" * 64,
            round_idx=0,
            layer_mode="C0+C1",
            label="seed",
            origin_kind="seed",
            parent_ids=[],
            parent_digests=[],
            target_clusters=[],
            mutated_components=[],
            step_mutated_components=[],
            rationale="Seed",
            draft=seed,
            pareto_summary=BundleEvalSummary("sha256:" + "0" * 64, "phi_0_seed", "C0+C1", []),
        )
        direction = OrthogonalRepairDirection(
            direction_id="dir_1",
            title="Fix integer division",
            archetype="tool_contract",
            domain="dbbench",
            cluster_ids=["c1"],
            failure_modes=["wrong_answer"],
            task_ids=["t_fail"],
            group_keys=["sql"],
            fraction_of_failed_stream=1.0,
            fraction_of_total_stream=0.5,
            transition_counts={},
            representative_task_ids=["t_fail"],
            representative_run_ids=["fail_1"],
            contrast_pairs=[],
            symptom_summary="Integer division truncated.",
            target_components=[],
        )
        packet = {
            "two_stage": True,
            "failure_run_ids": ["fail_1"],
            "success_run_ids": ["pass_1"],
            "summary_ids": ["sum_1"],
            "comparison": [
                {"run_id": "fail_1", "outcome": "failure", "steps": [{"ref": "trace/fail_1/1", "text": "SELECT 1/2 -> 0"}]},
                {"run_id": "pass_1", "outcome": "success", "steps": [{"ref": "trace/pass_1/1", "text": "SELECT 1.0/2 -> 0.5"}]},
            ],
            "web_content_clues": [{"id": "webc_abc123", "layer": "content", "claim": "Cast to REAL"}],
            "web_structural_patterns": [{"id": "webs_def456", "layer": "structure", "mechanism": "Independent recompute"}],
        }
        cluster = FailureCluster(
            cluster_id="c1",
            failure_mode="wrong_answer",
            domain="dbbench",
            count=1,
            fraction_of_stream=0.5,
            task_ids=["t_fail"],
            group_keys=["sql"],
            transition_counts={},
            representative_task_ids=["t_fail"],
            representative_run_ids=["fail_1"],
            symptom_summary="Integer division truncated.",
            suggested_components=[],
        )

        with patch("dual_evo.copilot_proxy.copilot_chat_completion", side_effect=fake_chat):
            proposals = proposer.propose_candidates(
                round_idx=1,
                domain="dbbench",
                layer_mode="C0+C1",
                seed_draft=seed,
                parent_entry=parent,
                clusters=[cluster],
                regressions=[],
                records_by_task={},
                max_proposals=1,
                directions=[direction],
                memory_context={"stream_directions": {"dir_1": packet}},
            )

        self.assertEqual(len(proposals), 1)
        self.assertIn("web_content_clues", captured_prompts[0])
        self.assertIn("unverified external hypotheses", captured_prompts[0])
        self.assertEqual(proposals[0].evidence["web_content_clue_ids"], ["webc_abc123"])
        self.assertEqual(proposals[0].evidence["web_structural_pattern_ids"], ["webs_def456"])
        self.assertEqual(proposals[0].step_mutated_components, ["U"])


if __name__ == "__main__":
    unittest.main()
