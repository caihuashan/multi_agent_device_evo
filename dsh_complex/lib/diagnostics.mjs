import { spawn } from "node:child_process";
import { resolve } from "node:path";
import { defineTool } from "@deepseek-ai/dsh-tools";
import { checkSafeRelativePath } from "./bundle.mjs";

const MAX_DIAG_OUTPUT_BYTES = 65536;

// Isolated Python wrapper enforcing read-only filesystem access and blocking evaluation/ and subprocesses.
const PYTHON_AUDIT_RUNNER = `
import json, os, pathlib, sys

_payload = json.loads(sys.argv[1])
_workspace = pathlib.Path(_payload["workspace"]).resolve()
_eval_root = (_workspace / "evaluation").resolve()
_args = _payload["args"]
_code = _payload["code"]

_FORBIDDEN_EVENTS = {
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.mkdir",
    "os.rename",
    "os.replace",
    "os.chmod",
    "os.chown",
    "os.truncate",
    "os.system",
    "os.fork",
    "os.posix_spawn",
    "subprocess.Popen",
    "shutil.rmtree",
    "shutil.move",
    "shutil.copyfile",
}

def _is_under(path_obj, root_obj):
    try:
        path_obj.relative_to(root_obj)
        return True
    except ValueError:
        return False

def _audit(event, args):
    if event in _FORBIDDEN_EVENTS:
        raise PermissionError(f"Diagnostic tool forbidden operation: {event}")
    if event == "open":
        target, mode, flags = args
        writing = isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "+", "x"))
        if writing or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            raise PermissionError(f"Diagnostic tool is strictly read-only (mode={mode!r})")
        if isinstance(target, (str, os.PathLike)):
            resolved = pathlib.Path(target).resolve()
            if resolved == _eval_root or _is_under(resolved, _eval_root):
                raise PermissionError("Diagnostic tool cannot access evaluation/")

sys.argv = ["diagnostic", json.dumps(_args)]
sys.addaudithook(_audit)
exec(compile(_code, "<diagnostic>", "exec"), {"__name__": "__main__"})
`.trim();

function validateArgSafety(args) {
  for (const [key, value] of Object.entries(args ?? {})) {
    if (typeof value !== "string") continue;
    if (
      key.endsWith("path") ||
      key.endsWith("_file") ||
      key.endsWith("_dir") ||
      value.includes("evaluation/") ||
      value.includes("evaluation\\") ||
      /(?:^|[\\/])\.\.(?:[\\/]|$)/.test(value)
    ) {
      checkSafeRelativePath(value, `diagnostic argument ${key}`);
    }
  }
}

export async function runDiagnostic(
  spec,
  args = {},
  { cwd = process.cwd(), signal, pythonBin = "python3", sandbox } = {},
) {
  validateArgSafety(args);
  const workspace = resolve(cwd);
  const timeoutMs = Math.max(1, Math.min(60, spec.timeoutSec ?? 30)) * 1000;
  const payload = JSON.stringify({
    workspace: sandbox ? "/work" : workspace,
    args: args ?? {},
    code: spec.pythonCode,
  });

  return new Promise((resolvePromise, rejectPromise) => {
    // Only the executor config can select the sandbox command.
    const argv = sandbox
      ? [sandbox.helper, sandbox.work, sandbox.dataset, "--diagnostic", String(spec.timeoutSec)]
      : ["-I", "-B", "-c", PYTHON_AUDIT_RUNNER, payload];
    const child = spawn(
      sandbox ? sandbox.python : pythonBin,
      argv,
      {
        cwd: workspace,
        stdio: [sandbox ? "pipe" : "ignore", "pipe", "pipe"],
        env: {
          PATH: process.env.PATH ?? "/usr/bin:/bin",
          LANG: "C.UTF-8",
          LC_ALL: "C.UTF-8",
          PYTHONNOUSERSITE: "1",
          PYTHONDONTWRITEBYTECODE: "1",
          ...(sandbox ? { SAB_DEADLINE: process.env.SAB_DEADLINE } : {}),
        },
      },
    );

    if (sandbox) {
      child.stdin.on("error", rejectPromise);
      child.stdin.end("import sys\nsys.argv = ['diagnostic', " + JSON.stringify(payload) + "]\n" + PYTHON_AUDIT_RUNNER);
    }
    const chunks = [];
    let totalBytes = 0;
    let truncated = false;
    let timedOut = false;

    const pushChunk = (buf) => {
      if (totalBytes >= MAX_DIAG_OUTPUT_BYTES) {
        truncated = true;
        return;
      }
      const remaining = MAX_DIAG_OUTPUT_BYTES - totalBytes;
      if (buf.length > remaining) {
        chunks.push(buf.subarray(0, remaining));
        totalBytes += remaining;
        truncated = true;
      } else {
        chunks.push(buf);
        totalBytes += buf.length;
      }
    };

    child.stdout.on("data", pushChunk);
    child.stderr.on("data", pushChunk);

    const timer = setTimeout(() => {
      timedOut = true;
      child.kill("SIGKILL");
    }, timeoutMs);

    const onAbort = () => child.kill("SIGKILL");
    if (signal) {
      if (signal.aborted) {
        clearTimeout(timer);
        child.kill("SIGKILL");
        rejectPromise(new Error("Diagnostic execution aborted"));
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }

    child.on("error", (err) => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
      rejectPromise(err);
    });

    child.on("close", (code) => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
      const output =
        Buffer.concat(chunks).toString("utf8") +
        (truncated ? "\n...[truncated at 64KB]" : "");
      if (timedOut) {
        rejectPromise(
          new Error(
            `Diagnostic tool timed out after ${spec.timeoutSec}s` +
              (output.trim() ? `: ${output.trim()}` : ""),
          ),
        );
        return;
      }
      if (code !== 0) {
        rejectPromise(
          new Error(
            `Diagnostic tool exited with code ${code}: ${output.trim() || "no output"}`,
          ),
        );
        return;
      }
      resolvePromise(output.trim());
    });
  });
}

export function registerDiagnostics(
  ctx,
  diagnostics = {},
  { cwd = process.cwd(), pythonBin = "python3", sandbox } = {},
) {
  const disposers = [];
  for (const [name, spec] of Object.entries(diagnostics)) {
    const parameters = Object.fromEntries(
      Object.entries(spec.parameters ?? {}).map(([k, p]) => [
        k,
        {
          type: p.type,
          ...(p.required !== undefined ? { required: p.required } : {}),
          ...(p.description !== undefined
            ? { description: p.description }
            : {}),
        },
      ]),
    );
    disposers.push(
      ctx.tools.register(
        defineTool({
          name,
          description: spec.description,
          parameters,
          timeoutMs: spec.timeoutSec * 1000 + 2000,
          output: {
            schema: { type: "string" },
            render: (_args, value) => [{ type: "text", text: value }],
          },
          execute: (args, exec) =>
            runDiagnostic(spec, args, {
              cwd,
              signal: exec.signal,
              pythonBin,
              sandbox,
            }),
        }),
      ),
    );
  }
  return disposers;
}
