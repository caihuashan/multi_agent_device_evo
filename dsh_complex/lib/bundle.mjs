import { createHash, randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { readFile, mkdir, link, unlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { assertObjectJsonSchema } from "@deepseek-ai/dsh-tools";
import {
  PRUNE_MARKER,
  codePointLength,
} from "@deepseek-ai/dsh-compaction-tool-result-pruner";

export const format = "ai4med-dsh-resources/v1";
export const parts = [
  "prompt",
  "skill",
  "memory",
  "tool",
  "workflow",
  "hooks",
  "subagents",
  "policy",
];
export const legacyParts = ["prompt", "skill", "memory", "tool", "workflow"];
export const idPattern = /^[a-z][a-z0-9_-]{0,63}$/;
export const roleIdPattern = /^[a-z][a-z0-9_]{0,31}$/;
export const diagNamePattern = /^diag_[a-z0-9_]{1,48}$/;
export const revisionPattern = /^[0-9a-f]{64}$/;
export const moduleSelectorPattern =
  /^(?:prompt|skill(?:\/[a-z0-9]+(?:-[a-z0-9]+)*)?|memory(?:\/[a-z][a-z0-9_-]{0,63})?|tool(?:\/(?:guidance|lookup|diagnostic|option)(?:\/[a-z][a-z0-9_-]{0,63})?)?|workflow(?:\/config|\/phase(?:\/[a-z][a-z0-9_-]{0,63})?)?|hooks(?:\/guard(?:\/[a-z][a-z0-9_-]{0,63})?|\/trigger(?:\/[a-z][a-z0-9_-]{0,63})?|\/stopGate)?|subagents(?:\/[a-z][a-z0-9_]{0,31})?|policy(?:\/(?:pruning|retrieval))?)(?:@[0-9a-f]{8,64})?$/;

const SCALAR_PARAM_TYPES = ["string", "number", "integer", "boolean"];
const EXTERNAL_TRIGGER_MODES = [
  "always",
  "on_stagnation_or_explicit",
  "explicit_only",
  "never",
];

const isObject = (x) =>
  x !== null && typeof x === "object" && !Array.isArray(x);

export function check(ok, message) {
  if (!ok) throw new Error(message);
}

function object(x, label) {
  check(isObject(x), label + " must be an object");
  return x;
}

function fields(x, keys, label) {
  object(x, label);
  for (const key of Object.keys(x))
    check(keys.includes(key), label + ": unexpected " + key);
}

function string(x, label) {
  check(typeof x === "string" && x.trim().length > 0, label + " requires text");
}

function id(x, label = "identifier") {
  check(typeof x === "string" && idPattern.test(x), "Invalid " + label + ": " + x);
}

function intRange(x, min, max, label) {
  check(
    Number.isInteger(x) && x >= min && x <= max,
    `${label} must be an integer in [${min}, ${max}]`,
  );
}

function safeRegex(pattern, label) {
  string(pattern, label);
  check(pattern.length <= 512, label + " exceeds 512 chars");
  try {
    new RegExp(pattern);
  } catch (err) {
    throw new Error(`${label} invalid regex: ${err.message}`);
  }
}

export function checkSafeRelativePath(rel, label = "relative path") {
  string(rel, label);
  check(
    !rel.startsWith("/") && !rel.startsWith("\\") && !/^[A-Za-z]:/.test(rel),
    label + " must be relative: " + rel,
  );
  const segments = rel.split(/[\\/]+/);
  check(
    !segments.includes("..") && !segments.includes("evaluation"),
    label + " cannot traverse '..' or access evaluation/: " + rel,
  );
}

function map(x, validateEntry, label = "mapping") {
  object(x, label);
  for (const [key, value] of Object.entries(x)) {
    id(key);
    validateEntry(value, key);
  }
}

export function note(value) {
  fields(value, ["text", "domain", "task"], "note");
  string(value.text, "note.text");
  for (const key of ["domain", "task"])
    if (value[key] !== undefined) string(value[key], key);
}

function validateDiagnostics(diagnostics) {
  object(diagnostics, "tool.diagnostics");
  for (const [name, d] of Object.entries(diagnostics)) {
    check(
      diagNamePattern.test(name),
      "Diagnostic tools require a diag_<name> identifier: " + name,
    );
    fields(
      d,
      ["description", "timeoutSec", "parameters", "pythonCode"],
      "diagnostic",
    );
    string(d.description, "diagnostic description");
    intRange(d.timeoutSec, 1, 60, "diagnostic.timeoutSec");
    string(d.pythonCode, "diagnostic.pythonCode");
    check(
      d.pythonCode.length <= 32768,
      "diagnostic.pythonCode exceeds 32768 chars",
    );
    object(d.parameters, "diagnostic.parameters");
    for (const [paramName, spec] of Object.entries(d.parameters)) {
      id(paramName, "diagnostic parameter");
      fields(
        spec,
        ["type", "required", "description"],
        "diagnostic parameter spec",
      );
      check(
        SCALAR_PARAM_TYPES.includes(spec.type),
        "Unsupported diagnostic parameter type: " + spec.type,
      );
      if (spec.required !== undefined)
        check(
          typeof spec.required === "boolean",
          "diagnostic parameter required must be boolean",
        );
      if (spec.description !== undefined)
        string(spec.description, "diagnostic parameter description");
    }
  }
}

function validateWorkflow(w) {
  if (w === null) return;
  fields(w, ["start", "phases", "maxContinuations"], "workflow");
  id(w.start, "workflow.start");
  object(w.phases, "phases");
  check(Object.hasOwn(w.phases, w.start), "Unknown start phase");
  intRange(w.maxContinuations, 0, 10, "Invalid continuation budget");
  map(w.phases, (p) => {
    fields(p, ["instruction", "allow", "onSuccess", "canStop"], "phase");
    string(p.instruction, "phase instruction");
    check(typeof p.canStop === "boolean", "phase.canStop required");
    if (p.allow !== undefined) {
      check(Array.isArray(p.allow), "allow must be an array");
      p.allow.forEach((toolName) => id(toolName, "phase.allow tool"));
    }
    map(p.onSuccess ?? {}, (next, tool) => {
      check(
        typeof next === "string" && Object.hasOwn(w.phases, next),
        "Unknown target phase",
      );
      check(
        !p.allow || p.allow.includes(tool),
        "Transition names a hidden tool: " + tool,
      );
    });
  });
}

function validateHooks(h) {
  if (h === null) return;
  fields(h, ["preToolGuards", "postToolTriggers", "stopGates"], "hooks");
  const guards = h.preToolGuards ?? {};
  object(guards, "hooks.preToolGuards");
  for (const [toolName, g] of Object.entries(guards)) {
    id(toolName, "preToolGuard tool");
    fields(
      g,
      [
        "requirePriorSuccess",
        "requireFilesNonEmpty",
        "requireArgFields",
        "forbidArgRegex",
        "message",
      ],
      "preToolGuard",
    );
    if (g.requirePriorSuccess !== undefined) {
      check(
        Array.isArray(g.requirePriorSuccess),
        "requirePriorSuccess must be an array",
      );
      g.requirePriorSuccess.forEach((t) => id(t, "requirePriorSuccess tool"));
    }
    if (g.requireFilesNonEmpty !== undefined) {
      check(
        Array.isArray(g.requireFilesNonEmpty),
        "requireFilesNonEmpty must be an array",
      );
      g.requireFilesNonEmpty.forEach((rel) =>
        checkSafeRelativePath(rel, "requireFilesNonEmpty"),
      );
    }
    if (g.requireArgFields !== undefined) {
      check(
        Array.isArray(g.requireArgFields),
        "requireArgFields must be an array",
      );
      g.requireArgFields.forEach((f) => string(f, "requireArgFields item"));
    }
    if (g.forbidArgRegex !== undefined) {
      object(g.forbidArgRegex, "forbidArgRegex");
      for (const [argKey, pattern] of Object.entries(g.forbidArgRegex)) {
        string(argKey, "forbidArgRegex key");
        safeRegex(pattern, `forbidArgRegex[${argKey}]`);
      }
    }
    string(g.message, "preToolGuard.message");
  }

  const triggers = h.postToolTriggers ?? [];
  check(
    Array.isArray(triggers) && triggers.length <= 16,
    "hooks.postToolTriggers must be an array of at most 16 triggers",
  );
  const seenIds = new Set();
  for (const trig of triggers) {
    fields(
      trig,
      [
        "id",
        "onTools",
        "onErrorOnly",
        "matchOutputRegex",
        "autoRecallQuery",
        "steerMessage",
      ],
      "postToolTrigger",
    );
    id(trig.id, "postToolTrigger.id");
    check(!seenIds.has(trig.id), "Duplicate postToolTrigger id: " + trig.id);
    seenIds.add(trig.id);
    check(
      Array.isArray(trig.onTools) && trig.onTools.length > 0,
      "postToolTrigger.onTools must be a non-empty array",
    );
    trig.onTools.forEach((t) => id(t, "postToolTrigger.onTools item"));
    if (trig.onErrorOnly !== undefined) {
      check(
        typeof trig.onErrorOnly === "boolean",
        "postToolTrigger.onErrorOnly must be boolean",
      );
    }
    if (trig.matchOutputRegex !== undefined)
      safeRegex(trig.matchOutputRegex, "postToolTrigger.matchOutputRegex");
    if (trig.autoRecallQuery !== undefined)
      string(trig.autoRecallQuery, "postToolTrigger.autoRecallQuery");
    string(trig.steerMessage, "postToolTrigger.steerMessage");
  }

  if (h.stopGates !== undefined && h.stopGates !== null) {
    const sg = h.stopGates;
    fields(
      sg,
      [
        "requireToolsSucceeded",
        "requireOutputSubstrings",
        "requireTraceCitation",
        "maxGateRetries",
        "rejectMessage",
      ],
      "hooks.stopGates",
    );
    if (sg.requireToolsSucceeded !== undefined) {
      check(
        Array.isArray(sg.requireToolsSucceeded),
        "stopGates.requireToolsSucceeded must be an array",
      );
      sg.requireToolsSucceeded.forEach((t) =>
        id(t, "stopGates.requireToolsSucceeded item"),
      );
    }
    if (sg.requireOutputSubstrings !== undefined) {
      check(
        Array.isArray(sg.requireOutputSubstrings),
        "stopGates.requireOutputSubstrings must be an array",
      );
      sg.requireOutputSubstrings.forEach((sub) =>
        string(sub, "stopGates.requireOutputSubstrings item"),
      );
    }
    if (sg.requireTraceCitation !== undefined) {
      check(
        typeof sg.requireTraceCitation === "boolean",
        "stopGates.requireTraceCitation must be boolean",
      );
    }
    if (sg.maxGateRetries !== undefined)
      intRange(sg.maxGateRetries, 0, 5, "stopGates.maxGateRetries");
    string(sg.rejectMessage, "stopGates.rejectMessage");
  }
}

function validateSubagents(subagents) {
  object(subagents, "subagents");
  for (const [roleId, sub] of Object.entries(subagents)) {
    check(
      roleIdPattern.test(roleId),
      "Invalid subagent role identifier: " + roleId,
    );
    fields(
      sub,
      [
        "description",
        "mode",
        "persona",
        "toolFilter",
        "maxDepth",
        "outputSchema",
      ],
      "subagent",
    );
    string(sub.description, "subagent.description");
    check(
      sub.mode === "spawn" || sub.mode === "fork",
      "subagent.mode must be 'spawn' or 'fork'",
    );
    string(sub.persona, "subagent.persona");
    intRange(sub.maxDepth, 1, 2, "subagent.maxDepth");
    if (sub.toolFilter !== undefined) {
      fields(sub.toolFilter, ["allow", "deny"], "subagent.toolFilter");
      check(
        sub.toolFilter.allow !== undefined || sub.toolFilter.deny !== undefined,
        "subagent.toolFilter must declare allow and/or deny",
      );
      for (const key of ["allow", "deny"]) {
        if (sub.toolFilter[key] === undefined) continue;
        check(
          Array.isArray(sub.toolFilter[key]),
          `subagent.toolFilter.${key} must be an array`,
        );
        for (const toolName of sub.toolFilter[key]) {
          id(toolName, `subagent.toolFilter.${key} item`);
          check(
            toolName !== "run_code",
            "subagent.toolFilter cannot name reserved tool run_code",
          );
          if (
            key === "allow" &&
            (toolName === "submit_candidate" ||
              toolName === "submit_program" ||
              toolName === "submit_execution" ||
              toolName === "remember_learning" ||
              toolName === "summarize_trajectories")
          ) {
            check(
              false,
              "subagent.toolFilter.allow cannot grant root-only tool: " + toolName,
            );
          }
        }
      }
    }
    if (sub.outputSchema !== undefined) {
      assertObjectJsonSchema(sub.outputSchema);
    }
  }
}

function validatePolicy(policy) {
  if (policy === null) return;
  fields(policy, ["pruning", "retrieval"], "policy");
  const p = policy.pruning;
  fields(
    p,
    [
      "enabled",
      "thresholdChars",
      "headChars",
      "tailChars",
      "stripProgressNoise",
      "exemptTools",
    ],
    "policy.pruning",
  );
  check(typeof p.enabled === "boolean", "policy.pruning.enabled must be boolean");
  intRange(p.thresholdChars, 1024, 65536, "policy.pruning.thresholdChars");
  intRange(p.headChars, 256, 32768, "policy.pruning.headChars");
  intRange(p.tailChars, 256, 32768, "policy.pruning.tailChars");
  const markerLen = codePointLength(PRUNE_MARKER);
  check(
    p.headChars + markerLen + p.tailChars <= p.thresholdChars,
    `policy.pruning: headChars + marker (${markerLen}) + tailChars must be <= thresholdChars (${p.thresholdChars})`,
  );
  check(
    typeof p.stripProgressNoise === "boolean",
    "policy.pruning.stripProgressNoise must be boolean",
  );
  check(
    Array.isArray(p.exemptTools),
    "policy.pruning.exemptTools must be an array",
  );
  p.exemptTools.forEach((t) => id(t, "policy.pruning.exemptTools item"));

  const ret = policy.retrieval;
  fields(
    ret,
    [
      "autoStepRecall",
      "maxSnippetChars",
      "internalSuccessTopK",
      "internalFailureTopK",
      "externalTopK",
      "externalTriggerMode",
      "stagnationProbeCount",
      "externalTimeoutMs",
    ],
    "policy.retrieval",
  );
  check(
    typeof ret.autoStepRecall === "boolean",
    "policy.retrieval.autoStepRecall must be boolean",
  );
  intRange(ret.maxSnippetChars, 128, 8192, "policy.retrieval.maxSnippetChars");
  intRange(
    ret.internalSuccessTopK,
    0,
    6,
    "policy.retrieval.internalSuccessTopK",
  );
  intRange(
    ret.internalFailureTopK,
    0,
    6,
    "policy.retrieval.internalFailureTopK",
  );
  intRange(ret.externalTopK, 0, 5, "policy.retrieval.externalTopK");
  check(
    EXTERNAL_TRIGGER_MODES.includes(ret.externalTriggerMode),
    "Invalid policy.retrieval.externalTriggerMode: " + ret.externalTriggerMode,
  );
  intRange(
    ret.stagnationProbeCount,
    1,
    5,
    "policy.retrieval.stagnationProbeCount",
  );
  intRange(
    ret.externalTimeoutMs,
    500,
    30000,
    "policy.retrieval.externalTimeoutMs",
  );
}

export function upgradeCompatResources(raw) {
  object(raw, "bundle");
  const upgraded = {
    ...raw,
    hooks: raw.hooks === undefined ? null : raw.hooks,
    subagents: raw.subagents === undefined ? {} : raw.subagents,
    policy: raw.policy === undefined ? null : raw.policy,
  };
  if (isObject(upgraded.tool) && upgraded.tool.diagnostics === undefined) {
    upgraded.tool = { ...upgraded.tool, diagnostics: {} };
  }
  return validate(upgraded);
}

export function validate(r) {
  fields(r, parts, "bundle");
  check(typeof r.prompt === "string", "prompt must be a string");
  map(r.skill, (s, name) => {
    check(/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(name), "Invalid DSH skill name");
    fields(s, ["description", "body"], "skill");
    string(s.description, "description");
    string(s.body, "body");
  });
  map(r.memory, note);
  fields(r.tool, ["guidance", "lookups", "diagnostics", "bashDescriptionOptional"], "tool");
  if (r.tool.bashDescriptionOptional !== undefined)
    check(typeof r.tool.bashDescriptionOptional === "boolean", "tool.bashDescriptionOptional must be boolean");
  map(r.tool.guidance, (text) => string(text, "tool guidance"));
  map(r.tool.lookups, (t, name) => {
    check(
      name.startsWith("res_") && !["res_search", "res_memory"].includes(name),
      "Lookup tools require a res_ name; res_search and res_memory are reserved",
    );
    fields(t, ["description", "entries"], "lookup");
    string(t.description, "lookup description");
    for (const [k, v] of Object.entries(object(t.entries, "entries"))) {
      string(k, "lookup key");
      string(v, "lookup value");
    }
  });
  if (r.tool.diagnostics !== undefined) validateDiagnostics(r.tool.diagnostics);
  validateWorkflow(r.workflow);
  validateHooks(r.hooks);
  validateSubagents(r.subagents);
  validatePolicy(r.policy);
  return r;
}

export function canonical(x) {
  if (Array.isArray(x)) return "[" + x.map(canonical).join(",") + "]";
  if (isObject(x))
    return (
      "{" +
      Object.keys(x)
        .sort()
        .map((k) => JSON.stringify(k) + ":" + canonical(x[k]))
        .join(",") +
      "}"
    );
  return JSON.stringify(x);
}

export const digest = (x) =>
  createHash("sha256").update(canonical(x)).digest("hex");

export async function readBundle(dir, { compatV1 = false } = {}) {
  const defaults = { hooks: null, subagents: {}, policy: null };
  const pairs = await Promise.all(
    parts.map(async (k) => {
      try {
        return [k, JSON.parse(await readFile(join(dir, k + ".json"), "utf8"))];
      } catch (err) {
        if (compatV1 && err?.code === "ENOENT" && Object.hasOwn(defaults, k)) {
          return [k, structuredClone(defaults[k])];
        }
        throw err;
      }
    }),
  );
  const raw = Object.fromEntries(pairs);
  return compatV1 ? upgradeCompatResources(raw) : validate(raw);
}

export function manifest(resources, parent = null) {
  validate(resources);
  check(
    parent === null || revisionPattern.test(parent),
    "Invalid parent revision",
  );
  const components = Object.fromEntries(
    parts.map((k) => [k, digest(resources[k])]),
  );
  const record = { format, parent, components };
  return { ...record, revision: digest(record), resources };
}

export async function atomicCreate(file, content) {
  const tmp = file + "." + randomUUID() + ".tmp";
  await writeFile(tmp, content, { flag: "wx", mode: 0o600 });
  try {
    await link(tmp, file);
  } finally {
    await unlink(tmp);
  }
}

function verifySavedRevision(revision, raw) {
  const saved = JSON.parse(raw);
  const rebuilt = manifest(saved.resources, saved.parent);
  check(
    rebuilt.revision === revision && canonical(rebuilt) === canonical(saved),
    "Revision integrity mismatch",
  );
  return rebuilt;
}

export async function loadRevision(home, revision) {
  check(revisionPattern.test(revision), "Invalid revision");
  return verifySavedRevision(
    revision,
    await readFile(join(home, "revisions", revision + ".json"), "utf8"),
  );
}

export function loadRevisionSync(home, revision) {
  check(revisionPattern.test(revision), "Invalid revision");
  return verifySavedRevision(
    revision,
    readFileSync(join(home, "revisions", revision + ".json"), "utf8"),
  );
}

function clip(text, max = 480) {
  const s = String(text ?? "");
  return s.length > max ? s.slice(0, max - 120) + " ... " + s.slice(-115) : s;
}

export function extractModules(resources) {
  validate(resources);
  const out = [];
  const push = (path, component, value, excerpt, extra = {}) => {
    const hash = digest(value);
    out.push({
      id: path + "@" + hash.slice(0, 16),
      path,
      component,
      digest: hash,
      excerpt: clip(excerpt),
      ...extra,
    });
  };
  if (resources.prompt.trim().length > 0)
    push("prompt", "prompt", resources.prompt, resources.prompt);
  for (const name of Object.keys(resources.skill).sort()) {
    const s = resources.skill[name];
    push("skill/" + name, "skill", s, s.description + "\n" + s.body, {
      skillName: name,
    });
  }
  for (const key of Object.keys(resources.memory).sort()) {
    const m = resources.memory[key];
    push("memory/" + key, "memory", m, m.text, { noteId: key });
  }
  for (const toolName of Object.keys(resources.tool.guidance).sort()) {
    const g = resources.tool.guidance[toolName];
    push("tool/guidance/" + toolName, "tool", g, toolName + ": " + g, {
      kind: "guidance",
      targetTool: toolName,
    });
  }
  if (resources.tool.bashDescriptionOptional !== undefined)
    push("tool/option/bash_description_optional", "tool", resources.tool.bashDescriptionOptional,
      "Bash description optional: " + resources.tool.bashDescriptionOptional, { kind: "option", targetTool: "bash" });
  for (const lookupName of Object.keys(resources.tool.lookups).sort()) {
    const t = resources.tool.lookups[lookupName];
    push(
      "tool/lookup/" + lookupName,
      "tool",
      t,
      t.description + " keys=" + JSON.stringify(Object.keys(t.entries).sort()),
      { kind: "lookup", targetTool: lookupName },
    );
  }
  for (const diagName of Object.keys(resources.tool.diagnostics ?? {}).sort()) {
    const d = resources.tool.diagnostics[diagName];
    push(
      "tool/diagnostic/" + diagName,
      "tool",
      d,
      d.description +
        " params=" +
        JSON.stringify(Object.keys(d.parameters).sort()),
      { kind: "diagnostic", targetTool: diagName },
    );
  }
  if (resources.workflow !== null) {
    const w = resources.workflow;
    const cfg = { start: w.start, maxContinuations: w.maxContinuations };
    push("workflow/config", "workflow", cfg, JSON.stringify(cfg), {
      kind: "config",
    });
    for (const phase of Object.keys(w.phases).sort()) {
      const p = w.phases[phase];
      push("workflow/phase/" + phase, "workflow", p, JSON.stringify(p), {
        kind: "phase",
        phaseName: phase,
      });
    }
  }
  if (resources.hooks !== null) {
    const guards = resources.hooks.preToolGuards ?? {};
    for (const toolName of Object.keys(guards).sort()) {
      const g = guards[toolName];
      push("hooks/guard/" + toolName, "hooks", g, JSON.stringify(g), {
        kind: "guard",
        targetTool: toolName,
      });
    }
    const triggers = [...(resources.hooks.postToolTriggers ?? [])].sort(
      (a, b) => a.id.localeCompare(b.id),
    );
    for (const trig of triggers) {
      push("hooks/trigger/" + trig.id, "hooks", trig, JSON.stringify(trig), {
        kind: "trigger",
        triggerId: trig.id,
      });
    }
    if (resources.hooks.stopGates) {
      push(
        "hooks/stopGate",
        "hooks",
        resources.hooks.stopGates,
        JSON.stringify(resources.hooks.stopGates),
        { kind: "stopGate" },
      );
    }
  }
  for (const roleId of Object.keys(resources.subagents).sort()) {
    const sub = resources.subagents[roleId];
    push(
      "subagents/" + roleId,
      "subagents",
      sub,
      sub.description + " mode=" + sub.mode,
      { roleId, targetTool: "subagent_" + roleId },
    );
  }
  if (resources.policy !== null) {
    push(
      "policy/pruning",
      "policy",
      resources.policy.pruning,
      JSON.stringify(resources.policy.pruning),
      { kind: "pruning" },
    );
    push(
      "policy/retrieval",
      "policy",
      resources.policy.retrieval,
      JSON.stringify(resources.policy.retrieval),
      { kind: "retrieval" },
    );
  }
  return out;
}

export function diffModules(beforeResources, afterResources) {
  const before = new Map(
    beforeResources ? extractModules(beforeResources).map((m) => [m.path, m]) : [],
  );
  const after = new Map(
    afterResources ? extractModules(afterResources).map((m) => [m.path, m]) : [],
  );
  const paths = [...new Set([...before.keys(), ...after.keys()])].sort();
  const changes = [];
  for (const path of paths) {
    const b = before.get(path),
      a = after.get(path);
    if (!b)
      changes.push({
        path,
        op: "added",
        before: null,
        after: a.id,
        after_excerpt: a.excerpt,
      });
    else if (!a)
      changes.push({
        path,
        op: "removed",
        before: b.id,
        after: null,
        before_excerpt: b.excerpt,
      });
    else if (b.digest !== a.digest)
      changes.push({
        path,
        op: "modified",
        before: b.id,
        after: a.id,
        before_excerpt: b.excerpt,
        after_excerpt: a.excerpt,
      });
  }
  return changes;
}

export async function publish(home, resources, parent = null) {
  if (parent) await loadRevision(home, parent);
  const record = manifest(resources, parent);
  const dir = join(home, "revisions");
  await mkdir(dir, { recursive: true, mode: 0o700 });
  try {
    await atomicCreate(
      join(dir, record.revision + ".json"),
      JSON.stringify(record),
    );
  } catch (e) {
    if (e.code !== "EEXIST") throw e;
    await loadRevision(home, record.revision);
  }
  return record;
}
