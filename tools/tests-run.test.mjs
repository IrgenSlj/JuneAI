// A crate whose Cargo.toml says `test = false` for its library never runs a
// test written in src/: cargo says nothing, and the test looks green.
import { globSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { it } from "node:test";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const crates = join(dirname(fileURLToPath(import.meta.url)), "..", "crates");
const isSilent = (toml) => /^\[lib\]$[^[]*^test = false$/m.test(toml);

it("no test stands where cargo never runs it", () => {
  assert.ok(isSilent('[lib]\nname = "x"\n# Why.\ntest = false\n'));
  assert.ok(!isSilent('[lib]\nname = "x"\n\n[[bin]]\ntest = false\n'));
  const files = globSync("*/Cargo.toml", { cwd: crates }).map((file) => dirname(file));
  assert.ok(files.length > 5, "the crates are found");
  const lost = files
    .filter((crate) => isSilent(readFileSync(join(crates, crate, "Cargo.toml"), "utf8")))
    .flatMap((crate) => globSync(`${crate}/src/**/*.rs`, { cwd: crates }))
    .filter((file) => /^\s*#\[(\w+::)?test\]/m.test(readFileSync(join(crates, file), "utf8")));
  assert.deepEqual(lost, [], "move these tests to the crate's tests/");
});
