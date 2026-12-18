"""Build a NEW offline adapter directory. Never touch a deployed run or its credentials."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


# V1 ships complete relays for these specific provider settings. Never silently
# replace a local variant that may have different model or sampling defaults.
SOURCE_HASHES = {
    "relay.mjs": "010af32f44ed51a4696481bf7c57ffc56b1c6c4cb98eef52ce4c5012a263ca2f",
    "gpt_relay.mjs": "b8f0bd1f1326464036dbf3a2dbff73a26ef49ed9b9325c4f51206ed8d6278389",
    "judge.py": "2793eb51bfbf5204df2997ca46d95d9cb19a4a42bdf0e305425ba2dabc6a09c1",
}


def replace_once(code, before, after):
    if code.count(before) != 1:
        raise ValueError(f"Unexpected adapter structure around {before!r}")
    return code.replace(before, after, 1)


def patch_gpt_executor(code):
    # Only the GPT sweep layout has eight ports with two slots per port.
    # Leave the Qwen fleet scheduler and its auxiliary workers alone.
    layout = "workers = 32 if qualified_tests else 8 if gpt_executor else 16 if ccc_workers else 8 * per_gpu"
    if "SAB_GPT_SESSION_KEY" not in code:
        return code
    if layout in code:
        code = replace_once(code, layout, """if gpt_executor and not qualified_tests:
    workers = int(os.environ.get('SAB_GPT_WORKERS', '16'))
    if not 1 <= workers <= 16:
        raise ValueError('SAB_GPT_WORKERS must be between 1 and 16')
else:
    workers = 32 if qualified_tests else 16 if ccc_workers else 8 * per_gpu""")
    # The port may be shared by two tasks. Generate the session once when
    # preparing the private executor, never inside a model request.
    marker = "                provider.update(api='openai-responses',displayName=execution_model,apiKeyEnv='SAB_GPT_SESSION_KEY')"
    return replace_once(code, marker, """                import secrets
                sid = secrets.token_hex(16)
                provider.update(api='openai-responses',displayName=execution_model,apiKeyEnv='SAB_GPT_SESSION_KEY',
                                baseURL=f'http://127.0.0.1:{relay_port}/{port}/{sid}/v1')""")


def patch_runner(code):
    code = patch_gpt_executor(code)
    if "add_ablation_flag(parser)" in code and "retrieval_options(options," not in code:
        code = replace_once(code, "from dual_evo.ablation import add_ablation_flag,",
                            "from dual_evo.ablation import add_ablation_flag, retrieval_options,")
        code = replace_once(code, "settings=memory_options(arm,",
                            "settings=memory_options(arm, **retrieval_options(options, arm, saved_protocol.get('retrieval')),")
    if "add_ablation_flag(parser)" in code and "options.c4_interpretation" not in code:
        code = replace_once(code, "settings=memory_options(arm,",
                            "settings=memory_options(arm, c4_interpretation=options.c4_interpretation or "
                            "os.environ.get('DSH_C4_INTERPRETATION', saved_protocol.get('c4_interpretation')),")
        code = replace_once(code, "if saved_protocol.get('retrieval') !=",
                            "if saved_protocol.get('c4_interpretation', memory.c4_interpretation) != memory.c4_interpretation:\n"
                            "    raise ValueError('Use a separate output directory for different C4 interpretation settings')\n"
                            "if saved_protocol.get('retrieval') !=")
        code = replace_once(code, "dict(ablation=arm,retrieval_sources=sources,",
                            "dict(ablation=arm,retrieval_sources=sources,c4_interpretation=memory.c4_interpretation,")
        code = replace_once(code, "'evolution_wiki':memory.wiki_enabled,",
                            "'evolution_wiki':memory.wiki_enabled,'c4_interpretation':memory.c4_interpretation,")
    code = replace_once(code, "            save(w/'executor.json',cfg)", """            deadline = time.time() + 10800
            provider['retryPolicy'] = {'mode': 'normal', 'maxRetries': 0}
            provider.setdefault('headers', {})['x-dualevo-deadline-ms'] = str(int(deadline * 1000))
            save(w/'executor.json',cfg)""")
    code = replace_once(code, "runner.env['SAB_DEADLINE']=str(time.time()+10800)",
                        "runner.env.update(SAB_DEADLINE=str(deadline), DUALEVO_RETRY_OWNER='relay')")
    # grade.py runs in a subprocess. A terminal judge failure should be resumed
    # from the saved submission later, never immediately through another loop.
    code = replace_once(code, "if not (w/'grader-input.json').exists():",
                        "if 'ModelCallError:' in str(exc.stderr) or not (w/'grader-input.json').exists():")
    if "quarantine(O," in code:
        code = replace_once(code, "quarantine(O, row['eval_result']['run_id'], row['raw_trajectory'])",
                            "quarantine(O, row['eval_result']['run_id'], row['raw_trajectory'], request_handled=True)")
    return code


def build(source, output, dsh):
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a new output directory outside the input adapter")
    if any((parent / marker).exists() for parent in output.resolve().parents
           for marker in ("experiment", "runtime/runner.pid")):
        raise ValueError("An existing experiment is never a build target")
    files = {p.name: p for p in source.iterdir() if p.suffix in (".py", ".mjs")
             and not p.is_symlink() and p.is_file() and not p.name.startswith(".")}
    if not {"runner.py", "grade.py", "recovery.py"} <= files.keys():
        raise ValueError("Expected an experiment adapter, not an experiment root")
    for name, digest in SOURCE_HASHES.items():
        if name in files and sha256(files[name].read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unrecognized {name}. Review model settings before porting V1.")
    patches = {name: patch_runner(files[name].read_text()) for name in
               ("runner.py", "assist_lib.py", "extra_stream.py") if name in files}
    files.update({name: HERE / name for name in
                  ("relay_http.mjs", "gpt_relay.mjs", "relay.mjs", "judge.py")})
    files["model_retry.mjs"] = dsh / "modules/model_retry.mjs"
    files["model_retry.py"] = HERE.parents[1] / "dual_evo/model_retry.py"
    if "def decide(tid,answer):" in files["grade.py"].read_text():
        # Keep the original data sources, judge prompt, and grade parser.
        grade = files["grade.py"].read_text()
        begin = grade.index(" for i in range(5):")
        end = grade.index("if __name__", begin)
        parse = grade[grade.index("   assert result", begin):grade.index("  except Exception", begin)]
        patches["grade.py"] = grade[:begin] + """ from model_retry import model_call
 def send(index, trace, timeout):
  headers={'Authorization':'Bearer '+Path(profile['key_file']).read_text().strip(), **trace}
  resp=requests.post(profile['url'], headers=headers, json=payload, timeout=(min(10,timeout),timeout))
  resp.raise_for_status()
  return resp.json()
 result=model_call(send, role='rubric_judge', timeout_s=180)
""" + "".join(line[2:] for line in parse.splitlines(keepends=True)) + grade[end:]
    for name, code in patches.items():
        compile(code, name, "exec")
    for p in files.values():
        if not p.is_file():
            raise FileNotFoundError(p)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, p in files.items():
        if name in patches:
            (output / name).write_text(patches[name])
            shutil.copymode(p, output / name)
        else:
            shutil.copy2(p, output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "output", "dsh"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    build(args.source, args.output, args.dsh)
