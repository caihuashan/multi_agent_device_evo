import { existsSync } from "node:fs";
import { open } from "node:fs/promises";
import { setTimeout as delay } from "node:timers/promises";

// Consume only newline-committed UTF-8 records, even if a read splits a code point.
// `stop` cancels immediately; `eof` indicates the writer closed the stream so all remaining committed lines are drained.
export async function* followStream(path, stop, eof = null) {
  let file;
  while (!file && !existsSync(stop)) {
    const writerDone = Boolean(eof && existsSync(eof));
    try { file = await open(path, "r"); }
    catch (error) {
      if (error.code !== "ENOENT") throw error;
      if (writerDone) return;
      await delay(50);
    }
  }
  if (!file) return;
  const buffer = Buffer.alloc(256 * 1024);
  let fragments = [];
  try {
    for (;;) {
      if (existsSync(stop)) return;
      const writerDone = Boolean(eof && existsSync(eof));
      const { bytesRead } = await file.read(buffer, 0, buffer.length, null);
      if (!bytesRead) {
        if (writerDone) return;
        await delay(50);
        continue;
      }
      const chunk = buffer.subarray(0, bytesRead);
      let pos = 0, newline;
      while ((newline = chunk.indexOf(10, pos)) !== -1) {
        if (existsSync(stop)) return;
        fragments.push(chunk.subarray(pos, newline));
        yield Buffer.concat(fragments).toString("utf8");
        fragments = [];
        pos = newline + 1;
      }
      if (pos < bytesRead) fragments.push(Buffer.from(chunk.subarray(pos)));
    }
  } finally {
    await file.close();
  }
}
