# ScienceAgentBench on node-0

This adapter publishes the eight original files in `dsh_complex/examples/h0` and runs the resulting revision through `DualEvo/dual_evo/dsh_backend.py`. It selects training IDs from the pinned verified Parquet and split manifest. The model gets the task, dataset tree, preview, a restricted file reader and a program submission tool. The scorer runs the submitted Python as an unprivileged user in a separate network namespace with that task’s data. The supervisor evaluates the resulting artifact with the benchmark’s task-specific evaluator.

The node deployment directory is `$HOME/ScienceAgentBench-verified-cc87b58/integration`. It contains these adapter files, the two source snapshots and the deployment-specific private endpoint configuration. The DSH plugin is installed as `dsh_complex/science_tools.mjs` next to its Node dependencies. The execution Python path is in `execution-python`. The service tunnels on node-0 are `127.0.0.1:39281` for Qwen3.5-4B and `127.0.0.1:39282` for GPT-6.2-sol. The tunnels must be live when invoking the adapter.

Run as the deployment user from the benchmark root. Use a new output directory for a new trial.

```bash
cd $HOME/ScienceAgentBench-verified-cc87b58
export PATH=$HOME/appworld-dsh-dualevo/runtime/node/bin:$PATH
runtime/envs/sci-agent/bin/python integration/run.py --run integration/my-h0 --ids 9 21 57
```

Each completed task has a native trajectory, generated program if submitted, program log if executed and grade. Visual tasks use the official evaluator’s prompt, predicted/reference PNG pair and threshold. The configured GPT-6.2-sol judge uses three separate Responses calls. The individual responses, IDs, scores and sampling settings are saved alongside the task. An unavailable judge or malformed response raises an infrastructure error. A submitted program that fails before producing the requested artifact gets a task failure. This adapter records the task success metric; it does not calculate the supplementary CodeBERTScore.
