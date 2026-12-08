import { readFileSync } from "node:fs";
import { createReceiptLog, memoryLock, memoryVaultFs, parseThread } from "@june/core";
import type { ChatRequest, Route, StreamEvent } from "@june/providers";
import { describe, expect, it } from "vitest";
import { type TurnEvent, createThread, runTurn } from "./index.js";

// The same vector the Rust daemon integration test consumes. Frame order,
// outbound messages and reply text are the product promises, so both
// runtimes read them from one file instead of each keeping its own copy.
interface VectorTurn {
  text: string;
  replyChunks: string[];
  complete: boolean;
  frames: string[];
  messages: { role: string; content: string }[];
}

interface VectorCase {
  name: string;
  model: string;
  turns: VectorTurn[];
}

const cases = JSON.parse(
  readFileSync(new URL("../../../tests/fixtures/turn-lifecycle.json", import.meta.url), "utf8"),
) as VectorCase[];

const ROUTE: Route = {
  id: "test",
  name: "Test route",
  kind: "api-key",
  host: "api.test.example",
  leavesDevice: true,
  billing: "your API key",
  dataNote: "unknown",
};

async function collect(events: AsyncIterable<TurnEvent>): Promise<TurnEvent[]> {
  const out: TurnEvent[] = [];
  for await (const event of events) out.push(event);
  return out;
}

describe("turn lifecycle vector", () => {
  it.each(cases)("$name", async ({ model, turns }) => {
    const fs = memoryVaultFs();
    const now = () => new Date("2026-11-15T10:00:00Z");
    const receipts = createReceiptLog(fs, { clock: now });
    const lock = memoryLock();
    const { path } = await createThread(fs, { title: "Vector", clock: now });

    const requests: ChatRequest[] = [];
    let script: VectorTurn | undefined;
    const provider = {
      route: ROUTE,
      listModels: async () => [model],
      async *stream(request: ChatRequest): AsyncIterable<StreamEvent> {
        requests.push(request);
        const turn = script;
        if (turn === undefined) throw new Error("no scripted turn");
        for (const chunk of turn.replyChunks) yield { type: "text", text: chunk };
        if (!turn.complete) return;
        yield { type: "usage", inputTokens: 3, outputTokens: 2 };
        yield { type: "done", finishReason: "stop" };
      },
    };

    for (const turn of turns) {
      script = turn;
      const events = await collect(
        runTurn({ fs, receipts, provider, lock, clock: now }, { path, model, text: turn.text }),
      );
      expect(events.map((event) => event.type)).toEqual(turn.frames);
      expect(requests.at(-1)?.messages).toEqual(turn.messages);
      expect(requests.at(-1)?.model).toBe(model);
    }

    const stored = parseThread((await fs.read(path)) ?? "").turns;
    for (const turn of turns) {
      const index = stored.findIndex((entry) => entry.role === "user" && entry.text === turn.text);
      expect(index, `a user turn for ${turn.text}`).toBeGreaterThanOrEqual(0);
      const next = stored[index + 1];
      if (turn.complete) {
        expect(next).toMatchObject({ role: "assistant", text: turn.replyChunks.join("") });
      } else {
        expect(next?.role).not.toBe("assistant");
      }
    }
  });
});
