import { mkdir, readdir, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { readSnapshot } from "./retrieval_snapshot.mjs";
import { check, idPattern } from "../lib/bundle.mjs";

export function validateNote(note, label) {
  check(
    note &&
      typeof note === "object" &&
      typeof note.text === "string" &&
      note.text.length > 0 &&
      (note.domain === undefined || typeof note.domain === "string") &&
      (note.tasks === undefined ||
        (Array.isArray(note.tasks) &&
          note.tasks.every((t) => typeof t === "string"))),
    label,
  );
  return note;
}

export async function remember(home, bank, id, note) {
  check(idPattern.test(bank) && idPattern.test(id), "Invalid bank or note ID");
  validateNote(note, "Invalid memory note");
  const dir = join(home, "banks", bank);
  await mkdir(dir, { recursive: true });
  const target = join(dir, id + ".json");
  const temp = join(
    dir,
    `.${id}.${process.pid}.${Math.random().toString(36).slice(2)}.tmp`,
  );
  await writeFile(temp, JSON.stringify(note, null, 2) + "\n");
  await rename(temp, target);
}

export async function visibleNotes(
  bundleMemory,
  { home, bank, domain, snapshot, excludeTasks = [] },
) {
  const merged = new Map(
    Object.entries(bundleMemory ?? {}).map(([id, n]) => [
      id,
      { id, source: "bundle", ...n },
    ]),
  );
  if (snapshot) {
    const notes = readSnapshot(snapshot, db => db.prepare("SELECT data FROM notes ORDER BY id").all());
    for (const { data } of notes) {
      const note = JSON.parse(data);
      merged.set(note.id, note);
    }
  } else if (bank) {
    try {
      const dir = join(home, "banks", bank);
      for (const file of (await readdir(dir)).filter((f) =>
        f.endsWith(".json"),
      )) {
        const id = file.slice(0, -5);
        const note = validateNote(
          JSON.parse(await readFile(join(dir, file), "utf8")),
          file,
        );
        merged.set(id, { id, source: "bank", ...note });
      }
    } catch (e) {
      if (e.code !== "ENOENT") throw e;
    }
  }
  const blocked = new Set(excludeTasks);
  return [...merged.values()].filter(
    (n) =>
      (!domain || !n.domain || n.domain === domain) &&
      !(n.tasks ?? []).some((t) => blocked.has(t)),
  );
}
