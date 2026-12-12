# 012 What EU rules ask of June's logs and voice

Status: done, 2026-12-12. Legal texts, official guidance and case law,
read as engineering input, not legal advice. The full bibliography (S1-S74)
and claim-by-claim findings stay local in `research/eu-agent-logging/`.

## Question

What do the AI Act, the GDPR, the Cyber Resilience Act and the MDR require
of an open-source, local-first personal assistant with a hash-chained
receipts log and an append-only journal? Which design rules follow, and
when?

## Result

Little binds June today. Free, local, private use with no project service
leaves the project outside the GDPR controller role and the CRA, and
almost certainly outside high-risk AI. Two things bind or nearly bind:

- **AI Act Art. 50(1)**, applying since 2 Aug 2026. June tells her user she
  is an AI: plainly, at first run, on a persistent marker, and when asked.
  The open-source exemption in Art. 2(12) does not reach Art. 50.
- **Messages June sends to other people** state that they are written by an
  AI and on whose behalf it acts (Commission Art. 50 guidelines,
  C/2026/6005). Drafts the user sends personally are exempt.

Dates that matter:

| Date | What |
| --- | --- |
| 2 Aug 2026 | Art. 50 transparency applies |
| 11 Sep 2026 | CRA vulnerability reporting (manufacturers only) |
| 2 Dec 2027 | High-risk duties, Annex III (Digital Omnibus, Reg. 2026/1744) |
| 11 Dec 2027 | CRA fully applies |
| 2 Aug 2028 | High-risk duties for products under Annex I, such as medical devices |

## Decisions

1. **Receipts hold metadata only.** Payloads are bound by a per-item salted
   HMAC or commitment, never by a plain SHA-256 of content: the EDPB
   blockchain guidelines 02/2025 (final) treat unsalted hashes of personal
   data as personal data. Today's `payloadHash` is unsalted; it changes
   in E3, and old receipts still verify.
2. **Payloads and journal text live in deletable segments,** each under
   its own key. Erasure removes the segment, key and salt, then appends a
   tombstone receipt, so the chain still verifies.
3. **Retention per data class,** enforced by a sweeper. The life of the
   chain is not a retention period. Indexes, embeddings, exports and
   backups follow erasure.
4. **A separate security log:** minimal, without content, opt-out, with
   its own retention. The CRA requires it once June is monetised.
5. **Receipt kinds follow ISO/IEC 24970's logging triggers:** request,
   result, data sent out, error, human approve or deny. Read the published
   standard before freezing receipt schema v1.
6. **The medical boundary.** One non-medical purpose (wellbeing, habits,
   fitness) is stated everywhere. Health data is shown as the user's own
   records, without clinical thresholds or alerts. June gives no diagnosis,
   no mood or disease scoring and no meditation as therapy, and infers no
   emotions from wearables. That keeps June outside the MDR and outside
   high-risk emotion recognition.
7. **No telemetry or update checks that carry device data.** Either would
   make the project a controller.
8. **A paid tier makes the publisher a CRA manufacturer from that day:**
   Annex I, an SBOM, a vulnerability policy, 24-hour reporting and five
   years of support. This is an input to [lab 003](003-business-model.md).

Edit: folded into [alignment.md](../docs/alignment.md) (L1-L6, O4, W1)
and [PLAN.md](../PLAN.md) (E3, E5, U1).

## Open

- Is a free release by individuals "placing on the market" under the AI
  Act? June complies with Art. 50 either way.
- Does the household exemption survive routines that act toward third
  parties? There is no case law on personal agents yet.
- Is inferring stress from wearable signals emotion recognition? Avoided
  until settled.
- Recheck in 2027: the ISO/IEC 24970 final text, prEN 18229-3, the EDPB
  anonymisation guidelines 02/2026, and the GDPR and ePrivacy omnibus.
