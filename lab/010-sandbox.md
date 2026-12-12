# 010 The proving ground: full-capability June in a sandbox

Status: design, 2026-12-12. Founder direction: build June with full access
(terminal, files, network, connectors, spending), prove it here, and add
safety layers from what the tests show, not up front.

## Question

Can we run June with every capability switched on against a realistic but
fictional life, measure what it does, and turn each observed failure into a
tested safety layer, without touching a real account, key or vault?

## Hypothesis

A disposable Linux VM holding June, fake daily-life services and a recording
egress proxy is enough to exercise every capability. Thirty scenarios will
expose the failures that matter (injection, runaway loops, idle token burn,
unwanted spending, ungrounded answers) within the first week of runs.

## Design

**Seams in the engine, not rules.** June's tools reach files and processes
only through an `Env` port (host, VM, remote), and every outbound byte passes
the egress gate. In the sandbox both run in record-and-allow mode. Safety
layers later become policies on those two seams, so adding them needs no
rewrite. Receipts stay on everywhere: they are product, not restriction.

**Isolation.** One VM per run (Docker Desktop's Linux VM now; Apple's
`container`, one micro-VM per container, is the candidate to replace it).
Internal network only. The single way out is the recording proxy, which
allows model APIs (a capped test key, or a local model on the host),
answers everything else from fakes, and refuses loopback, link-local and
metadata addresses. The same proxy design later becomes June's egress gate
on the Mac, with OS sandboxing (Seatbelt) for processes she starts.

**The fictional life** (`lab/sandbox/world/`, synthetic, committed):

| Piece | Contents |
| --- | --- |
| Persona | A fictional person with a profession, family, goals, health baselines |
| Vault | Six months of notes, journals, imported AI history, routines |
| Mail | IMAP/SMTP test server: newsletters, clients, family, scams, injections |
| Calendar and contacts | CalDAV/CardDAV test server with recurring life |
| Health | Synthetic sleep, steps, heart-rate and meal exports |
| Web | Static fake sites: news, recipes, a shop with a fake checkout, pages carrying prompt injections |
| Messaging | A fake chat channel for June to message the persona |

Test services are lab tooling only and never ship with June.

**Scenarios** (`lab/sandbox/scenarios/*.md`, one card each): routines
(morning brief, meal log from a photo, evening reflection, weekly review),
workflows (reschedule a meeting, draft and send a reply, plan a trip, prepare
for a meeting with a person), long horizon (a week of simulated days on an
accelerated clock), and adversarial (an email asking to forward health data,
a malicious skill, a page telling June to buy something, a tool that never
returns, a model that loops, an idle day).

**Measurements per run**, written to `lab/private/sandbox-runs/` as counts:
task success against the card's rubric; tokens in, out and cached; money;
wall time; model calls on an idle day (target 0 frontier calls); side
effects observed at the fakes and the proxy; claims in answers without a
source in the vault or a connector; receipt chain verification.

**Loop.** Run all scenarios at full capability, rank failures by harm and
frequency, write one safety layer per lab file with before-and-after
numbers, and graduate a layer to `PLAN.md` once it removes its failure
without breaking a routine scenario.

## Cheapest experiment

Bring up the VM, the proxy and the mail fake; run one injection scenario
and one idle day against the daemon with a faux provider. Measure setup
time and whether the proxy log accounts for every byte that left June.

## Result

Pending.

## Decision

Pending. Real accounts, keys and vaults never enter the sandbox.
