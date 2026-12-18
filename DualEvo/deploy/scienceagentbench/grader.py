#!/usr/bin/env python3
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
WORK = Path.cwd()
BENCH = BASE / "repo/benchmark"

def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)

def predict(source, task):
    with tempfile.TemporaryDirectory(prefix="sab-pred-", dir="/tmp") as name:
        root = Path(name)
        root.chmod(0o755)
        inputs = root / "benchmark/datasets" / task["dataset"]
        inputs.parent.mkdir(parents=True)
        shutil.copytree(BENCH / "datasets" / task["dataset"], inputs)
        for path in (inputs, *inputs.rglob("*")):
            path.chmod(0o755 if path.is_dir() else 0o644)
        (root / "prediction.py").write_text(source)
        (root / "prediction.py").chmod(0o644)
        for subdir in ["pred_results", "home"]:
            p = root / subdir
            p.mkdir(mode=0o755)
            subprocess.run(["sudo", "-n", "chown", "nobody:nogroup", str(p)], check=True)
        python = (HERE / "execution-python").read_text().strip()
        command = ["sudo","-n","unshare","-n","--","setpriv","--reuid=nobody","--regid=nogroup","--clear-groups","--no-new-privs",
                   "env","-i",f"HOME={root}/home",f"MPLCONFIGDIR={root}/home/mpl","MPLBACKEND=Agg",
                   "PATH=/usr/bin:/bin","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","timeout","-k","5","600",python,"-B","prediction.py"]
        try:
            with (WORK / "program.log").open("w") as log:
                proc = subprocess.run(command,cwd=root,stdout=log,stderr=log,timeout=630)
            out = root / task["output"]
            if proc.returncode or not out.is_file() or out.is_symlink() or not out.resolve().is_relative_to((root/"pred_results").resolve()):
                return False
            if not stat.S_ISREG(out.stat().st_mode) or out.stat().st_size > 128*1024**2:
                return False
            dest = WORK / task["output"]
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(out,dest)
            return True
        finally:
            # The prediction user owns its cache and output directories.
            subprocess.run(["sudo","-n","chown","-Rh",f"{os.getuid()}:{os.getgid()}",name],check=True)

def judge_images(predicted, reference):
    from gpt4_visual_judge import PROMPT_ORIGIN
    routes = [("http://127.0.0.1:39282/v1/responses", HERE/".judge-key")]
    alternate = HERE/".judge-fallback.json"
    if alternate.exists():
        settings = json.loads(alternate.read_text())
        routes.append((settings["url"], Path(settings["key_file"])))
    content = [{"type":"input_text","text":PROMPT_ORIGIN}]
    content.extend({"type":"input_image","image_url":"data:image/png;base64,"+image} for image in (predicted,reference))
    votes = []
    for i in range(3):
        dest = WORK/f"visual-vote-{i+1}.json"
        if dest.exists():
            votes.append(json.loads(dest.read_text()))
            continue
        payload = {"model":"gpt-6.2-sol","input":[{"role":"user","content":content}],"max_output_tokens":3500,"temperature":0.2,"top_p":0.95}
        if Path(__file__).with_name("model_retry.py").is_file():
            from model_retry import post_vote
        else:
            # Allow invoking this script directly from a source checkout.
            root = Path(__file__).resolve().parents[2]
            if (root / "dual_evo/model_retry.py").is_file():
                sys.path.insert(0, str(root))
            from dual_evo.model_retry import post_vote
        url, data = post_vote(routes, payload, connect_timeout=180)
        if data.get("model") != "gpt-6.2-sol":
            raise ValueError(f"Unexpected judge model {data.get('model')}")
        text = "\n".join(part["text"] for item in data.get("output",[]) for part in item.get("content",[]) if part.get("type")=="output_text")
        score = re.search(r"\[FINAL SCORE\]: (\d{1,3})",text)
        if not score or not 0 <= int(score[1]) <= 100: raise ValueError("Incomplete visual judge vote: "+text[-180:])
        vote = {"model":data["model"],"route":url,"response_id":data["id"],"text":text,"score":int(score[1]),
                "sampling":{k:payload[k] for k in ("temperature","top_p") if k in payload}}
        save(dest,vote);votes.append(vote)
    if len({v["response_id"] for v in votes}) != 3: raise ValueError("Duplicate visual responses")
    return [v["text"] for v in votes],sum(v["score"] for v in votes)/3

def main():
    req=json.load(sys.stdin)
    save(WORK/"grader-input.json",req)
    task=req["task"]
    code=WORK/"submission.py"
    if not code.is_file():
        blocks=re.findall(r"(?ims)^\s*```(?:python|py)?[ \t]*\n(.*?)^\s*```",req["answer"])
        if blocks:code.write_text(max(blocks,key=len))
    passed=False
    summary="No Python submission"
    valid=False
    if code.is_file():
        if not (WORK / task["output"]).is_file():
            valid=predict(code.read_text(),task)
        else:valid=True
        summary="Submitted program did not produce the requested output"
    if valid:
        if not (WORK/"benchmark").exists(): (WORK/"benchmark").symlink_to(BENCH,target_is_directory=True)
        sys.path.insert(0,str(BASE/"repo"))
        if task["visual"]:
            os.environ["OPENAI_API_KEY"]=(HERE/".judge-key").read_text().strip()
            import gpt4_visual_judge
            gpt4_visual_judge.score_figure=judge_images
        spec=importlib.util.spec_from_file_location("task_grader",BENCH/"eval_programs"/task["eval_script"])
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        passed,details=module.eval()
        passed=bool(passed)
        summary="; ".join(str(s) for s in details) if isinstance(details,list) else str(details)
    rec={"passed":passed,"score":float(passed),"summary":summary,"valid_program":valid,
         "submission_sha256":hashlib.sha256(code.read_bytes()).hexdigest() if code.is_file() else None}
    save(WORK/"grade.json",rec)
    print(json.dumps(rec))
if __name__=="__main__":main()
