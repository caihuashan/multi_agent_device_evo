// Compatibility entry for historical Node readers. DSH_EVOLUTION_WIKI is handled by dsh_complex.
import { dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";
const modules = process.env.DSH_COMPLEX_REPO
  ? resolve(process.env.DSH_COMPLEX_REPO, "modules") : dirname(resolve(process.argv[2]));
await import(pathToFileURL(resolve(modules, "stream_memory.mjs")));
