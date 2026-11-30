import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { anthropicMessages } from "./anthropic.js";
import { openAICompatible } from "./openai-compatible.js";
import { OLLAMA } from "./presets.js";
import type { FetchLike, StreamEvent } from "./types.js";

interface CompletionCase {
  name: string;
  protocol: "openai" | "anthropic";
  data: (string | object)[];
  text: string;
  complete: boolean;
}

const cases = JSON.parse(readFileSync(new URL("../../../tests/fixtures/provider-completion.json", import.meta.url), "utf8")) as CompletionCase[];

describe("provider completion contract", () => {
  it.each(cases)("$name", async ({ protocol, data, text, complete }) => {
    const fetch: FetchLike = async () => ({
      ok: true,
      status: 200,
      text: async () => "",
      body: (async function* () {
        for (const payload of data) {
          const value = typeof payload === "string" ? payload : JSON.stringify(payload);
          yield new TextEncoder().encode(`data: ${value}\n\n`);
        }
      })(),
    });
    const provider = protocol === "anthropic"
      ? anthropicMessages({ route: OLLAMA, apiKey: "fixture", fetch })
      : openAICompatible({ route: OLLAMA, baseUrl: "http://localhost:11434/v1", fetch });
    const events: StreamEvent[] = [];
    for await (const event of provider.stream({ model: "fixture", messages: [] })) events.push(event);
    expect(events.flatMap((event) => event.type === "text" ? [event.text] : []).join("")).toBe(text);
    expect(events.at(-1)?.type).toBe(complete ? "done" : "error");
  });
});
