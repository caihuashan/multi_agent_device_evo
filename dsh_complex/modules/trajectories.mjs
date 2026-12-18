import { DatabaseSync } from "node:sqlite";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

import { readSnapshot } from "./retrieval_snapshot.mjs";

function openArchive(home) {
  mkdirSync(home, { recursive: true });
  const db = new DatabaseSync(join(home, "trajectories.sqlite"), {
    timeout: 5000,
  });
  db.exec(`PRAGMA journal_mode = WAL;
    CREATE TABLE IF NOT EXISTS runs (
      id TEXT PRIMARY KEY,
      experiment TEXT NOT NULL,
      round INTEGER NOT NULL,
      task_id TEXT,
      revision TEXT NOT NULL,
      parent_revision TEXT,
      bank TEXT,
      domain TEXT,
      outcome TEXT NOT NULL DEFAULT 'ungraded',
      grader TEXT,
      graded_at TEXT,
      started_at TEXT NOT NULL,
      ended_at TEXT,
      exit_code INTEGER,
      signal TEXT
    );
    CREATE INDEX IF NOT EXISTS runs_lookup ON runs (experiment, round, revision, outcome, task_id);
    CREATE TABLE IF NOT EXISTS external_requests (
      run_id TEXT NOT NULL, outcome TEXT NOT NULL, count INTEGER NOT NULL,
      PRIMARY KEY (run_id, outcome)
    );
    CREATE TABLE IF NOT EXISTS events (
      run_id TEXT NOT NULL,
      session_id TEXT NOT NULL,
      seq INTEGER NOT NULL,
      type TEXT NOT NULL,
      timestamp TEXT NOT NULL,
      text TEXT NOT NULL,
      json TEXT NOT NULL,
      PRIMARY KEY (run_id, session_id, seq)
    );`);
  return db;
}

const useArchive = (home, fn) => {
  const db = openArchive(home);
  try {
    return fn(db);
  } finally {
    db.close();
  }
};

export function recordExternalRequest(policy, outcome) {
  if (!policy.runId) return;
  useArchive(policy.home, db => db.prepare(
    `INSERT INTO external_requests VALUES (?, ?, 1)
     ON CONFLICT(run_id, outcome) DO UPDATE SET count=count+1`
  ).run(policy.runId, outcome));
}

function strings(value, out = []) {
  if (typeof value === "string") out.push(value);
  else if (Array.isArray(value)) for (const v of value) strings(v, out);
  else if (value && typeof value === "object")
    for (const [k, v] of Object.entries(value))
      if (!["id", "callId", "toolCallId", "timestamp"].includes(k))
        strings(v, out);
  return out;
}

const eventText = (event) => [event.type, ...strings(event.data)].join("\n");

export async function generation(home, record, explicit) {
  if (explicit !== undefined) {
    const n = Number(explicit);
    if (!/^\d+$/.test(String(explicit)) || !Number.isSafeInteger(n))
      throw Error("Invalid round");
    return n;
  }
  return useArchive(
    home,
    (db) =>
      db
        .prepare("SELECT round FROM runs WHERE revision = ? LIMIT 1")
        .get(record.revision)?.round ??
      (record.parent
        ? (db
            .prepare("SELECT MAX(round) AS r FROM runs WHERE revision = ?")
            .get(record.parent)?.r ?? -1) + 1
        : 0),
  );
}

export function beginRun(policy, record, round) {
  const id = `r${round}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  useArchive(policy.home, (db) =>
    db
      .prepare(
        `INSERT INTO runs
      (id, experiment, round, task_id, revision, parent_revision, bank, domain, started_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        id,
        policy.experiment ?? "default",
        round,
        policy.task ?? null,
        record.revision,
        record.parent,
        policy.bank ?? null,
        policy.domain ?? null,
        new Date().toISOString(),
      ),
  );
  return id;
}

export const endRun = (home, id, code, signal) =>
  useArchive(home, (db) =>
    db
      .prepare(
        "UPDATE runs SET ended_at = ?, exit_code = ?, signal = ? WHERE id = ?",
      )
      .run(new Date().toISOString(), code, signal ?? null, id),
  );

export function recordSessions(ctx, home, runId) {
  if (!runId) return;
  let db;
  const dbFor = () => (db ??= openArchive(home));
  const seen = new WeakSet();
  const save = (session, event) => {
    const sessionId = session.id ?? session.header?.id ?? "default";
    const ts =
      typeof event.time === "number"
        ? new Date(event.time).toISOString()
        : typeof event.timestamp === "string"
          ? event.timestamp
          : new Date().toISOString();
    dbFor()
      .prepare(
        `INSERT OR IGNORE INTO events
      (run_id, session_id, seq, type, timestamp, text, json) VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        runId,
        sessionId,
        event.seq,
        event.type,
        ts,
        eventText(event),
        JSON.stringify(event),
      );
  };
  ctx.on("session/created", (session) => {
    for (const e of session.events) save(session, e);
    seen.add(session);
  });
  ctx.on("session/event", (session, event) => {
    if (!seen.has(session)) {
      for (const e of session.events) {
        if (e.seq < event.seq) save(session, e);
      }
      seen.add(session);
    }
    save(session, event);
  });
  ctx.effect?.(() => () => {
    db?.close();
    db = undefined;
  }, "close trajectory archive");
}

function runClauses(policy, prefix = "", { closed = false } = {}) {
  const p = prefix ? prefix + "." : "",
    where = [],
    params = [],
    r = policy.recall ?? {};
  const list = (col, values) => {
    if (!values) return;
    if (!values.length) {
      where.push("0");
      return;
    }
    where.push(`${p}${col} IN (${values.map(() => "?").join(",")})`);
    params.push(...values);
  };
  if (policy.runId) {
    where.push(`${p}id != ?`);
    params.push(policy.runId);
  }
  if (closed) where.push(`${p}ended_at IS NOT NULL`);
  if (policy.experiment) {
    where.push(`${p}experiment = ?`);
    params.push(policy.experiment);
  }
  if (policy.round !== undefined && !policy.sameRoundRecall) {
    where.push(`${p}round < ?`);
    params.push(policy.round);
  }
  if (policy.bank) {
    where.push(`(${p}bank IS NULL OR ${p}bank = ?)`);
    params.push(policy.bank);
  }
  if (policy.domain) {
    where.push(`(${p}domain IS NULL OR ${p}domain = ?)`);
    params.push(policy.domain);
  }
  if (policy.excludeTasks?.length) {
    where.push(
      `(${p}task_id IS NULL OR ${p}task_id NOT IN (${policy.excludeTasks.map(() => "?").join(",")}))`,
    );
    params.push(...policy.excludeTasks);
  }
  list("round", r.round);
  list("task_id", r.task_id);
  list("revision", r.harness);
  list("outcome", r.outcome);
  return {
    sql: where.length ? "WHERE " + where.join(" AND ") : "",
    params,
  };
}

function readArchive(policy, fn) {
  return policy.snapshot ? readSnapshot(policy.snapshot, fn) : useArchive(policy.home, fn);
}

export const listRuns = (policy, options) =>
  readArchive(policy, (db) => {
    const q = runClauses(policy, "", options);
    return db
      .prepare(`SELECT * FROM runs ${q.sql} ORDER BY started_at DESC, id DESC`)
      .all(...q.params);
  });

export const hasPastRuns = (policy) =>
  readArchive(policy, (db) => {
    const q = runClauses(policy, "", { closed: true });
    return Boolean(
      db.prepare(`SELECT 1 FROM runs ${q.sql} LIMIT 1`).get(...q.params),
    );
  });

export function gradeRun(policy, id, outcome, grader = null) {
  if (!["success", "failure"].includes(outcome))
    throw Error("Outcome must be success or failure");
  useArchive(policy.home, (db) => {
    const q = runClauses(policy);
    const where = q.sql ? `${q.sql} AND id = ?` : "WHERE id = ?";
    const changed = db
      .prepare(
        `UPDATE runs SET outcome = ?, grader = ?, graded_at = ? ${where}`,
      )
      .run(outcome, grader, new Date().toISOString(), ...q.params, id).changes;
    if (!changed) throw Error("Unknown run: " + id);
  });
}

export function trajectory(policy, id, options = {}) {
  return readArchive(policy, (db) => {
    const q = runClauses(policy, "", options);
    const run = db
      .prepare(
        `SELECT * FROM runs ${q.sql ? q.sql + " AND" : "WHERE"} id = ?`,
      )
      .get(...q.params, id);
    if (!run) throw Error("Trajectory unavailable: " + id);
    if (!policy.snapshot) {
      run.external_requests = Object.fromEntries(db.prepare(
        "SELECT outcome, count FROM external_requests WHERE run_id=?"
      ).all(id).map(row => [row.outcome, row.count]));
    }
    const at =
      options.session === undefined
        ? ["", []]
        : [
            "AND session_id = ? AND seq BETWEEN ? AND ?",
            [
              options.session,
              Math.max(0, options.seq - 2),
              options.seq + 2,
            ],
          ];
    const events = db
      .prepare(
        `SELECT session_id, json FROM events WHERE run_id = ? ${at[0]} ORDER BY session_id, seq`,
      )
      .all(id, ...at[1]);
    return [
      { kind: "run", ...run },
      ...events.map((e) => ({
        kind: "event",
        run_id: id,
        session_id: e.session_id,
        event: JSON.parse(e.json),
      })),
    ];
  });
}

export function searchHistory(
  policy,
  query = "",
  { limit = 5, maxSnippetChars = 400 } = {},
) {
  if (limit <= 0) return [];
  const terms = [...new Set(query.toLowerCase().match(/[a-z0-9_]{2,}/g) ?? [])];
  if (!terms.length) {
    return listRuns(policy, { closed: true })
      .slice(0, limit)
      .map((r) => ({
        id: "trace/" + r.id,
        source: "trajectory",
        score: 1,
        round: r.round,
        task_id: r.task_id,
        harness: r.revision,
        outcome: r.outcome,
        snippet: `${r.outcome} run in round ${r.round}${r.task_id ? " for " + r.task_id : ""} under ${r.revision.slice(0, 12)}`,
      }));
  }
  return readArchive(policy, (db) => {
    const q = runClauses(policy, "r", { closed: true });
    const rows = db
      .prepare(
        `SELECT e.run_id, e.session_id, e.seq, e.type, e.text,
      r.round, r.task_id, r.revision, r.outcome FROM events e JOIN runs r ON r.id = e.run_id
      ${q.sql ? q.sql + " AND" : "WHERE"} e.type != 'assistant/delta'`,
      )
      .all(...q.params);
    return rows
      .map((row) => {
        const lower = row.text.toLowerCase();
        const hits = terms.filter((t) => lower.includes(t)).length;
        return (
          hits && {
            id: `trace/${row.run_id}/${encodeURIComponent(row.session_id)}/${row.seq}`,
            source: "trajectory",
            score: hits / terms.length,
            round: row.round,
            task_id: row.task_id,
            harness: row.revision,
            outcome: row.outcome,
            snippet: row.text.slice(0, maxSnippetChars),
          }
        );
      })
      .filter(Boolean)
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
      .slice(0, limit);
  });
}
