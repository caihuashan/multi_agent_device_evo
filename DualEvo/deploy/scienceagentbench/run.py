import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
DSH=HERE/"dsh_complex"
sys.path.insert(0,str(HERE/"DualEvo"))
from dual_evo.dsh_backend import DshRuntime, NativeResources, Revision, project
from dual_evo.types import TaskEvalResult
from dual_evo.trajectory_bank import ingest_lines

def resume_grade(runtime, work, task, candidate):
    saved=json.loads((work/"grader-input.json").read_text())
    runs=saved["trajectory"]
    native=runs[0].get("data",runs[0])
    rid=native["id"]
    scope=["--experiment","stream","--domain","scienceagentbench"]
    if (native["revision"],native.get("task_id",native.get("task")),native["round"]) != (candidate.bundle_digest,task["task_id"],0):
        raise ValueError("Saved trajectory identity mismatch")
    if task != saved["task"]:
        raise ValueError("Saved task definition differs")
    steps,answer,reason,tokens=project(runs)
    if reason!="completed" or answer!=saved["answer"]:
        raise ValueError("Missing completed native answer")
    subprocess.run([runtime.grader],cwd=work,input=json.dumps(saved),text=True,check=True,stdout=subprocess.DEVNULL,timeout=runtime.timeout)
    grade=json.loads((work/"grade.json").read_text())
    outcome="success" if grade["passed"] else "failure"
    runtime.command("grade",rid,outcome,*scope,"--grader",Path(runtime.grader).name)
    raw=[json.loads(line) for line in runtime.command("trajectory",rid,*scope).splitlines()]
    first=raw[0].get("data",raw[0])
    if first["id"]!=rid or first["outcome"]!=outcome:raise ValueError("Native grade mismatch")
    result=TaskEvalResult(task_id=task["task_id"],run_id=rid,bundle_digest=candidate.bundle_digest,
                          passed=grade["passed"],score=grade["score"],total_tokens=tokens or 0,domain="scienceagentbench")
    return {"schema":"dualevo.trajectory_record/v1","phase":"stream","round_idx":0,
            "candidate_id":candidate.candidate_id,"bundle_digest":candidate.bundle_digest,"backend":"dsh","experiment":"stream",
            "task":{k:task[k] for k in ("task_id","group_key","prompt")}|{"domain":"scienceagentbench","split":"train"},
            "eval_result":vars(result)|{"usage_known":tokens is not None},"parsed":{"steps":steps,"final_assistant_text":answer,"verifier_summary":grade["summary"]},
            "outcome_kind":"graded_pass" if grade["passed"] else "graded_fail","raw_trajectory":raw}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ids",nargs="+",required=True)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    out=args.run.resolve()
    out.mkdir(parents=True,exist_ok=True)
    train=(BASE/"splits/train.txt").read_text().splitlines()
    if not set(args.ids)<=set(train) or len(set(args.ids))!=len(args.ids):parser.error("Distinct train IDs required")
    rows={str(r["instance_id"]):r for r in pq.read_table(next((BASE/"hf_dataset/data").glob("*.parquet"))).to_pylist()}
    os.environ["QWEN_API_KEY"]=(HERE/".qwen-key").read_text().strip()
    os.environ["PATH"]=str(BASE/"runtime/envs/sci-agent/bin")+":"+os.environ["PATH"]
    rt=DshRuntime(DSH,out,None,1200,HERE/"grader.py",no_search=True)
    seed=DSH/"examples/h0"
    rev=rt.publish(seed)
    cand=Revision("H0",rev,NativeResources.load(seed),"Unmodified dsh_complex/examples/h0",[])
    def one(i):
        row=rows[i];w=out/("task-"+i);w.mkdir(exist_ok=True)
        gz=w/"trajectory.json.gz"
        if gz.exists():
            with gzip.open(gz,"rt") as f:return json.load(f)
        epath=BASE/"repo/benchmark/eval_programs"/row["eval_script_name"]
        dataset=row["dataset_folder_tree"].splitlines()[0][4:].strip().strip("/")
        prompt=(f"{row['task_inst']}\n\nDataset files live under benchmark/datasets/{dataset}/ when your Python program runs.\n"
                f"Directory tree:\n{row['dataset_folder_tree']}\nProvided data preview:\n{row['dataset_preview']}\n"
                f"Required output: {row['output_fname']}. Submit a complete runnable Python program with submit_program, "
                "or provide it in a final fenced Python block. preview_file reads a path exactly as named in the question. "
                "The evaluator will execute your submitted program. Once you have enough information, submit the source and finish.")
        task={"task_id":i,"group_key":row["github_name"],"prompt":prompt,"eval_script":row["eval_script_name"],
              "dataset":dataset,"output":row["output_fname"],"visual":"gpt4_visual_judge" in epath.read_text()}
        cfg=json.loads((DSH/"examples/patches/vllm_qwen35_4b_nothink.json").read_text())
        provider=cfg[1]["config"]["providers"]["vllm-local"]
        provider.pop("headers",None);provider.update(baseURL="http://127.0.0.1:39281/v1",apiKeyEnv="QWEN_API_KEY")
        cfg.append({"insert":[{"id":"sab-tools","name":str(DSH/"science_tools.mjs"),"config":{
            "dataset":str(BASE/"repo/benchmark/datasets"/dataset),"submission":str(w/"submission.py")}}]})
        patch=w/"executor.json";patch.write_text(json.dumps(cfg,indent=2))
        runtime=DshRuntime(DSH,out,patch,1200,HERE/"grader.py",no_search=True)
        if (w/"grader-input.json").exists():
            record=resume_grade(runtime,w,task,cand)
        else:
            record,_=runtime.execute(task,"stream",0,cand,"scienceagentbench",w)
        with gzip.open(gz.with_suffix(".tmp"),"wt") as f:json.dump(record,f)
        gz.with_suffix(".tmp").replace(gz)
        print(i,record["eval_result"]["run_id"],record["outcome_kind"],flush=True)
        return record
    meta={"model":"Qwen/Qwen3.5-4B","judge":"gpt-6.2-sol","revision":rev,"ids":args.ids,"round":0}
    (out/"manifest.json").write_text(json.dumps(meta,indent=2))
    with ThreadPoolExecutor(max_workers=min(3,len(args.ids))) as pool:
        futures=[pool.submit(one,i) for i in args.ids]
        errors=[]
        for i,f in zip(args.ids,futures):
            try:
                record=f.result()
                if record["outcome_kind"] not in ("graded_pass","graded_fail"): raise RuntimeError(record["outcome_kind"])
                ingest_lines(out/"trajectory-bank.sqlite",[(json.dumps(record)+"\n").encode()],out/("task-"+i)/"trajectory.json.gz")
            except Exception as exc:print("INCOMPLETE",i,repr(exc)[:500],flush=True);errors.append(i)
    if errors:raise SystemExit(1)
if __name__=="__main__":main()
