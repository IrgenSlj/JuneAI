import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { memoryVaultFs } from "./adapters/memory.js";
import { canonicalJson } from "./hash.js";
import { createReceiptLog } from "./receipts.js";

function fixture(name: string): string {
  return readFileSync(new URL(`../../../tests/fixtures/${name}`, import.meta.url), "utf8");
}

function clockFrom(start: string, stepMs = 1000) {
  let t = Date.parse(start);
  return () => {
    const now = new Date(t);
    t += stepMs;
    return now;
  };
}

/**
 * The chain the shared fixtures were generated from. Keeping it here means the
 * committed bytes stay locked to the reference writer; if hashing or
 * canonicalization changes, this test fails and the fixtures must be
 * regenerated deliberately.
 */
async function chain() {
  const fs = memoryVaultFs();
  const log = createReceiptLog(fs, { clock: clockFrom("2026-11-30T23:59:57.000Z") });
  await log.append({
    kind: "send",
    actor: "june",
    targets: ["th_01JD3K9V2Q8XN4M6P0R7S5T1WB", "th_01JD3K9V2Q8XN4M6P0R7S5T1WB#m2"],
    payload: { text: "secret" },
    meta: { host: "api.example", model: "gpt-fixture", bytes: 42, temperature: 0.7 },
  });
  await log.append({
    kind: "memory-write",
    actor: "user",
    targets: ["nt_01JD3K9V2Q8XN4M6P0R7S5T1WA"],
    payload: "note",
    meta: { label: "Café de printemps", tokens: 1234, ok: true },
  });
  await log.append({
    kind: "import",
    actor: "user",
    targets: [],
    payload: { source: "claude" },
    meta: { 日本: "東京", "😀": "astral", "\uFFFD": "replacement", tokens: 3 },
  });
  await log.append({
    kind: "export",
    actor: "user",
    targets: ["th_01JD3K9V2Q8XN4M6P0R7S5T1WB"],
    payload: ["thread"],
    meta: { count: 3 },
  });
  return fs.snapshot();
}

describe("shared receipt fixtures", () => {
  it("are the bytes the reference writer produces", async () => {
    const snapshot = await chain();
    expect(snapshot["receipts/2026-11.jsonl"]).toBe(fixture("receipts/valid/2026-11.jsonl"));
    expect(snapshot["receipts/2026-12.jsonl"]).toBe(fixture("receipts/valid/2026-12.jsonl"));
  });

  it("verify on the shared bytes", async () => {
    const fs = memoryVaultFs({
      "receipts/2026-11.jsonl": fixture("receipts/valid/2026-11.jsonl"),
      "receipts/2026-12.jsonl": fixture("receipts/valid/2026-12.jsonl"),
    });
    expect(await createReceiptLog(fs).verify()).toEqual({ ok: true, count: 4 });
  });

  it("locate the first edited record", async () => {
    const fs = memoryVaultFs({
      "receipts/2026-11.jsonl": fixture("receipts/invalid/2026-11.jsonl"),
      "receipts/2026-12.jsonl": fixture("receipts/invalid/2026-12.jsonl"),
    });
    expect(await createReceiptLog(fs).verify()).toEqual({
      ok: false,
      count: 3,
      brokenAt: { file: "receipts/2026-12.jsonl", line: 1, reason: "content does not match its hash" },
    });
  });
});

describe("shared canonical-json fixtures", () => {
  it("match the reference canonicalizer", () => {
    const cases = JSON.parse(fixture("canonical-json.json")) as { name: string; json: string; canonical: string }[];
    for (const { name, json, canonical } of cases) {
      expect(canonicalJson(JSON.parse(json)), name).toBe(canonical);
    }
  });
});
