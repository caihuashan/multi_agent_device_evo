import { revisionPattern } from "./bundle.mjs";

export const outcomes = ["success", "failure", "ungraded"];

// The intersection preserves a run's configured scope when the model narrows a query.
export function selectHistory(base = {}, requested = {}) {
  const result = { ...base };
  for (const [key, raw] of Object.entries(requested)) {
    if (raw === undefined) continue;
    const input = Array.isArray(raw) ? raw : [raw];
    const values = input.map((value) => {
      if (key === "round") {
        if (
          !/^\d+$/.test(String(value)) ||
          !Number.isSafeInteger(Number(value))
        )
          throw Error("Invalid recall round");
        return Number(value);
      }
      if (key === "task_id" && typeof value === "string" && value.trim())
        return value;
      if (
        key === "harness" &&
        typeof value === "string" &&
        revisionPattern.test(value)
      )
        return value;
      if (key === "outcome" && outcomes.includes(value)) return value;
      throw Error("Invalid recall " + key + ": " + value);
    });
    result[key] = [...new Set(values)].filter(
      (v) => !base[key] || base[key].includes(v),
    );
  }
  return result;
}

export const usesHistoryFilters = (policy) =>
  Object.keys(policy.recall ?? {}).length > 0;
