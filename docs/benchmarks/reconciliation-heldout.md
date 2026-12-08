# Held-out reconciliation decisions

The 24 synthetic cases were labeled before any predictions were generated. They include
corrections, scope exceptions, unresolved conflicts, duplicates, and candidates with similar
wording but different IDs or revisions. A full match requires the action, target ID,
and revision to match an acceptable label. The always-create baseline returned `create`
for every case.

| Decision source | Full matches | Action matches | Wrong existing target selected | Wrong revision on the right target |
| --- | ---: | ---: | ---: | ---: |
| Always create | 7/24 | 7/24 | 0 | 0 |
| MemoryService default | 10/24 | 10/24 | 0 | 0 |
| Blinded GPT-6.1 Sol, medium | 24/24 | 24/24 | 0 | 0 |

The built-in rule correctly attached all three exact duplicates. Its 14 missed
targeted decisions were all `create`, leaving the existing memory untouched. The
CLI’s `wrong_targets` array also lists these missing targets so callers can distinguish
a missed consolidation from a change applied to the wrong memory.

## Method and scope

The model comparison used a separate GPT-6.1 Sol agent at medium reasoning effort.
It received the repository’s `StructuredReasoner.reconcile` instructions, output
schema, and 24 shuffled inputs in one batch. It had no access to the fixture,
rationales, or labels. Its recorded answers were matched to the complete input
and validated and scored through the same structured-output adapter.
The batch tested decisions only. Provider latency, API integration, and production
accuracy require separate measurement. These synthetic labels were agent-authored;
a domain expert has not adjudicated them.

Fixture SHA-256: `b8d53abd6878115b72b2a6494e6b7dacff1b88d30e41cc723ff4a44802026250`.
See the [labeled inputs](../../tests/fixtures/reconciliation-heldout.json) for each
candidate set and the rationale for its expected decision.

| Case | Expected | MemoryService default | Blinded model |
| --- | --- | --- | --- |
| c-e0261444de1d | `create` | `create` | `create` |
| c-5b836769c640 | `create` | `create` | `create` |
| c-c6b25b94e67d | `create` | `create` | `create` |
| c-41b77a80f118 | `create` | `create` | `create` |
| c-ba538517adf0 | `create` | `create` | `create` |
| c-ffd5d2610f33 | `create` | `create` | `create` |
| c-a55ed476ae66 | `create` | `create` | `create` |
| c-bee408325784 | `attach_evidence` m-76cd9c9282cc r5 | `attach_evidence` m-76cd9c9282cc r5 | `attach_evidence` m-76cd9c9282cc r5 |
| c-cca8f3e77fba | `attach_evidence` m-d47afa4343ea r3 | `attach_evidence` m-d47afa4343ea r3 | `attach_evidence` m-d47afa4343ea r3 |
| c-c4184a48cf95 | `attach_evidence` m-502cc2683cea r9 | `attach_evidence` m-502cc2683cea r9 | `attach_evidence` m-502cc2683cea r9 |
| c-2526ae022b15 | `attach_evidence` m-37ddd7079458 r7 | `create` | `attach_evidence` m-37ddd7079458 r7 |
| c-9a4728f35698 | `attach_evidence` m-93d8d11b5637 r6 | `create` | `attach_evidence` m-93d8d11b5637 r6 |
| c-e3b34e269e21 | `attach_evidence` m-9154824d4e6e r8 | `create` | `attach_evidence` m-9154824d4e6e r8 |
| c-b8871920fd50 | `supersede` m-53bdb84de32a r4 | `create` | `supersede` m-53bdb84de32a r4 |
| c-b20cbe9cd065 | `supersede` m-1da1283af31c r7 | `create` | `supersede` m-1da1283af31c r7 |
| c-f1414d5bce42 | `supersede` m-af50dc99918d r6 | `create` | `supersede` m-af50dc99918d r6 |
| c-4befd38170ce | `supersede` m-4e442af6b501 r3 | `create` | `supersede` m-4e442af6b501 r3 |
| c-8c23a2297808 | `preserve_exception` m-8de69986fd47 r5 | `create` | `preserve_exception` m-8de69986fd47 r5 |
| c-61cfa6cae2d7 | `preserve_exception` m-57e810242cab r8 | `create` | `preserve_exception` m-57e810242cab r8 |
| c-ebf4eec61282 | `preserve_exception` m-981de98ec812 r4 | `create` | `preserve_exception` m-981de98ec812 r4 |
| c-962a50d3b209 | `flag_conflict` m-002dba0e3336 r6 | `create` | `flag_conflict` m-002dba0e3336 r6 |
| c-3df6d22f4ca4 | `flag_conflict` m-7041d093418c r2 | `create` | `flag_conflict` m-7041d093418c r2 |
| c-f82e32165a07 | `flag_conflict` m-84e8bf7163c6 r7 | `create` | `flag_conflict` m-84e8bf7163c6 r7 |
| c-05771f8d122a | `flag_conflict` m-d6608e3bc437 r5 | `create` | `flag_conflict` m-d6608e3bc437 r5 |
