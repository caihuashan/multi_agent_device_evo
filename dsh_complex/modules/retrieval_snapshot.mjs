import { DatabaseSync } from "node:sqlite";
import { link, mkdtemp, rm, stat } from "node:fs/promises";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";


export function readSnapshot(file, fn) {
  const db = new DatabaseSync(file, { readOnly: true });
  try {
    if (db.prepare("PRAGMA application_id").get().application_id !== 0x44534831)
      throw Error("Expected a frozen DSH retrieval snapshot");
    return fn(db);
  } finally {
    db.close();
  }
}

// Only completed training stream records enter the frozen artifact. Evaluation
// runs sharing the same archive are never copied. Publish without overwriting.
export async function freezeRetrieval(file, { home, domain, bank }) {
  if (!domain) throw Error("freeze-retrieval requires --domain");
  const archive = join(home, "trajectories.sqlite");
  await stat(archive);
  const { visibleNotes } = await import("./memory.mjs");
  const notes = await visibleNotes({}, { home, domain, bank });
  const tmp = await mkdtemp(join(dirname(file), ".freeze-"));
  const pending = join(tmp, "snapshot.sqlite");
  try {
    const db = new DatabaseSync(pending);
    try {
      db.prepare("ATTACH DATABASE ? AS training").run(pathToFileURL(archive).href + "?mode=ro");
      db.exec("BEGIN; PRAGMA application_id=0x44534831");
      db.prepare(`CREATE TABLE runs AS SELECT * FROM training.runs
        WHERE experiment='stream' AND domain=? AND ended_at IS NOT NULL`).run(domain);
      db.exec(`CREATE UNIQUE INDEX run_id ON runs(id);
        CREATE TABLE events AS SELECT e.* FROM training.events e JOIN runs r ON r.id=e.run_id;
        CREATE INDEX event_run ON events(run_id, session_id, seq);
        CREATE TABLE notes(id TEXT PRIMARY KEY, data TEXT NOT NULL);
        CREATE TABLE metadata(domain TEXT NOT NULL)`);
      db.prepare("INSERT INTO metadata VALUES (?)").run(domain);
      const insert = db.prepare("INSERT INTO notes VALUES (?,?)");
      for (const note of notes) insert.run(note.id, JSON.stringify(note));
      db.exec("COMMIT");
    } finally {
      db.close();
    }
    await link(pending, file);
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
}
