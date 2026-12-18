// Compatibility export for older readers.
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const sibling = fileURLToPath(new URL("../../dsh_complex", import.meta.url));
const root = process.env.DSH_COMPLEX_REPO || (existsSync(sibling) ? sibling :
  fileURLToPath(new URL("../../../harness_v/dsh_complex", import.meta.url)));
export const { followStream } = await import(pathToFileURL(resolve(root, "modules/follow_stream.mjs")));
