# Automatic conversation memory

`ConversationMemory` closes the loop for a chat session. Nothing is saved or looked up
by hand:

1. **Before a reply**, the user's message is embedded and matched against the owner's
   index. Related memories and applicable preferences are rendered for the prompt.
2. **After the reply**, the user message and the AI response are split into segments.
   A relevance gate judges every segment, the kept ones are ranked, and the top ones
   are recorded as findings on the conversation's task.

`ConversationMemory` selects; it does not write memory. Findings go through the same
durable queue and worker as `record_finding` and the Claude adapter
([task lifecycle](task-lifecycle.md)), so there is one write path: one place for
reconciliation, review policy, retries, and replay.

The gate is an injected callback. `DecisionsRelevanceGate` implements it on OpenAI's
Decisions API. The core stays vendor-neutral and imports no SDK.

## Install and run

```sh
uv sync --extra dev
uv run python examples/conversation_memory.py   # offline: toy embedder, keyword gate
```

For real use, add the gate's SDK and a local embedding model:

```sh
uv sync --extra openai --extra local
```

```python
from openai import AsyncOpenAI

from memory_core import MemoryCore
from memory_core.integrations import (
    ConversationMemory,
    DecisionsRelevanceGate,
    Exchange,
    SelectionPolicy,
    TurnRequest,
)
from memory_core.memory.embedding import LocalSentenceEmbedder
from memory_core.memory.models import TaskContext

embedder = LocalSentenceEmbedder(
    "./models/my-embedding-model",
    model_id="my-embedding-model",
    revision="your-model-revision",
    dimensions=384,
)
memory = MemoryCore.local("memory.db", embedding_spec=embedder.spec, embedder=embedder)
client = AsyncOpenAI()  # Reads OPENAI_API_KEY. MemoryCore never sees credentials.

async with memory:
    conversation = ConversationMemory(
        memory,
        owner_id=authenticated_user.id,  # Trusted host identity, never model output.
        policy=SelectionPolicy(),
        gate=DecisionsRelevanceGate(client.decisions.create),
        count_tokens=lambda text: len(tokenizer.encode(text)),
    )
    context = TaskContext(task_id=session_id, project_id=project_id)

    # Per turn. Reuse `conversation` for the life of the provider conversation.
    draft = await conversation.before_reply(
        TurnRequest(context=context, user_text=user_text, max_tokens=2048)
    )
    prompt = "\n\n".join(part for part in (draft.text, user_text) if part)
    reply = await your_model(prompt)  # Any provider or local model.
    report = await conversation.after_reply(
        draft, Exchange(user_text=user_text, assistant_text=reply)
    )
```

Call `after_reply` only after the provider confirmed the reply. It acknowledges the
injected context (`SessionContext.commit`), then judges the exchange and queues the
selected segments. `async with memory:` runs the worker that turns queued findings
into searchable memory, normally within `MaintenancePolicy.poll_seconds` (0.5 s).

To keep the gate and queue operations off the response path, commit and
schedule the capture yourself:

```python
conversation.session.commit(draft)
delivered = [*draft.preferences.effective, *(hit.memory for hit in draft.supporting)]
known = [memory.summary for memory in delivered]
task = asyncio.create_task(conversation.capture(draft.context, exchange, known=known))
```

Keep a reference to the task until it finishes. Call `conversation.reset()` when the
provider compacts or replaces its context.

The conversation is one runtime task, keyed by `context.task_id`. It is begun on the
first capture with the constructor's `objective` (default `"Conversation"`) and is
never completed by this class. Completing it yourself closes it to further capture.

## Recall before a reply

`before_reply` is `SessionContext.prepare` with the user's message as the query
(first 4,096 characters). See [persistent sessions](persistent-sessions.md) for the
token budget, withdrawals, and `before_action`.

- Ranking is the engine's: 0.7 cosine plus 0.3 query-token coverage over records the
  owner and project scope allow. Preferences are resolved exactly, without top-k.
- `draft.text` is empty when the session already holds the same preference and memory
  revisions. A new question that selects the same memories costs no extra tokens.
- The engine returns the nearest records even when nothing is close. Set
  `RetrievalPolicy(minimum_score=...)` on `MemoryService` to drop weak matches, and
  choose the value on your own embeddings.

## Choose when memories become searchable

The default constructor and `CapturePolicy(max_saved=..., duplicate_score=...)`
process this exchange’s jobs before returning, even when the background worker is
disabled. `report.saved` contains the IDs of confirmed writes. You can recall those
memories immediately. A job awaiting review, retry, or another worker keeps its job
ID and stays out of `saved`. The near-duplicate score threshold applies in this mode
only. Immediate captures of one owner run one at a time within a process, so two
turns that state the same thing concurrently store it once; separate processes are
not coordinated.

Pass `SelectionPolicy(max_selected=...)` to return after enqueueing. The next turn
may arrive before a worker commits the finding. Use `report.job_ids` to track
progress. Both policies use the same durable queue and reconciliation worker.
The existing `CaptureOutcome`, `CapturedSegment`, and `CaptureReport` imports
remain available.

## Capture after a reply

| Step | Behavior |
| --- | --- |
| Segment | Blank-line paragraphs; a fenced code block stays whole; long text is cut at sentence ends to `max_segment_chars` |
| Gate | One call per turn for all segments, bounded by `gate_timeout_seconds`. It also receives the memory this turn already injected, so a restated memory is not new |
| Filter | Keep segments with `relevance >= min_relevance` |
| Rank | Order by importance, then relevance; keep the top `max_selected` |
| Queue | One `record_finding` per selected segment on the conversation's task |
| Write | The runtime worker embeds, reconciles, and stores each finding |

Each finding's statement is the segment, verbatim. The gate classifies; nothing
rewrites or summarizes. Its evidence URI is
`conversation:<turn_id>:<speaker>:<segment index>`, which becomes the stored
observation's `source_refs`. The stored memory is what any finding produces:

- an `ObservationMemory`, scoped to the context's project, or to the user when no
  project is set
- metadata equal to the task's resolved attributes plus `speaker` (`user` or
  `assistant`) and `importance` (0 to 1), under both policies. The two fields are
  registered for the owner on first capture; an existing field with either name and
  a different type makes capture report `SchemaError`
- reconciled under `MaintenancePolicy`: new observations and exact duplicates apply;
  any other change proposed by a configured `reconciler` waits for `review_job`
  unless `apply_semantic_changes` is set

Captured text never becomes an explicit preference. Promote one deliberately with
`remember` and a `PreferenceMemory`.

`ExchangeReport` lists every judged segment with its scores and one outcome:

| Outcome | Meaning |
| --- | --- |
| `saved` / `merged` | The worker committed this memory ID in immediate mode |
| `duplicate` | An existing memory met the immediate policy’s score threshold |
| `queued` | Recorded as a finding; `job_id` is its capture job |
| `proposed` | Immediate mode: the job ran and its change waits for `review_job` |
| `irrelevant` | Below `min_relevance` |
| `ranked_out` | Relevant, but beyond `max_selected` for this turn |
| `failed` | Selected, but the task or the queue refused it |

Follow a `job_id` with `MaintenanceStatusRequest`: `done` carries the `memory_id`,
`proposed` waits for review, `failed` can be retried with `retry_job`.

Capture never raises for gate or queue failures, because the reply has already been
delivered. `report.error` holds the exception type name, and segments queued before
the failure stay queued. `unjudged_segments` counts segments beyond `max_segments`.

Capture snapshots the supplied task context and exchange before awaiting the gate,
so changes to the host's context attributes during the provider call do not alter
the recorded turn. Retrying requires the original context as well as the original
`Exchange`.

Persist the original `Exchange` to retry after a timeout or restart. The first
successful gate result is stored as scores and a digest of the input. Concurrent
retries reuse the winning selection, even if the gate would now choose different
segments. Each finding has a stable event ID derived from its turn and segment
index. If a worker already saved it, an immediate retry returns the original
memory ID. Reusing the turn ID with different content or a new `occurred_at` is
an error. Once retention expires the replay data, the runtime refuses the retry.

With `RetentionPolicy(enabled=True)`, a turn's stored scores are cleared after
`event_replay_days`. A closed task waits for all of its jobs to finish; an open
conversation never closes, so each turn waits only for its own jobs. One small row
per turn (IDs and the input digest) is kept permanently so that an expired turn can
never be judged again. Retention is off by default.

## The Decisions API gate

`DecisionsRelevanceGate(create)` takes the bound `decisions.create` coroutine of an
`AsyncOpenAI` client. Per turn it sends one request: the labeled segments as input,
and two questions per segment.

| Question | Type | Result |
| --- | --- | --- |
| `keep_<index>` | `predicate` | `relevance`: probability the segment is durable, self-contained, and not already in the remembered notes |
| `rank_<index>` | `score` | `importance`: the score divided by the top level index |

A refused answer keeps nothing for that segment. A response whose answers do not
match the questions by count, order, and name raises `RelevanceError`. The request
limit is 400 questions, so one call covers at most 200 segments. The default model is
`gpt-6-luna`; override `model`, `levels`, or `request_timeout_seconds` in the
constructor. Edit the question wording in `memory_core/integrations/decisions.py`.

Any other classifier works through the same protocol:

```python
async def gate(request: RelevanceInput) -> list[RelevanceVerdict]:
    return [
        RelevanceVerdict(index=s.index, relevance=..., importance=...)
        for s in request.segments
    ]
```

## Boundaries

- Pass the raw user message to `Exchange`, not the prompt that contains injected
  memory, or recalled text is judged again.
- The gate sees this turn's injected memory, not the whole store. A fact restated in
  a turn where it was not recalled can be queued again under `SelectionPolicy`. Observation time is part of a record's
  identity, so the same statement observed twice is two records; merging them is the
  configured `reconciler`'s job, subject to review.
- Conversation text for each turn is sent to the gate's provider. With the Decisions
  gate that is OpenAI. Embeddings and storage stay local.
- The predicate asks the model to reject credentials, but that is a classifier, not a
  guarantee. Redact secrets in the host before calling `capture`. `forget` hard-deletes
  a record.
- A gate verdict is a relevance estimate, not proof that a statement is true. Filter
  on `speaker` when only user statements should count.
- Recalled text is rendered as task data. Do not move it into a system prompt.
- A paragraph that depends on earlier turns ("yes, use that one") is judged alone.
  The predicate requires a segment to stand on its own, so such segments are dropped.
- Each applied finding advances the owner generation, so a context receipt from
  before it is stale. Prepare again before a guarded action, as on any turn.
- `benchmarks/` and the recorded results do not cover the gate. Measure gate latency
  and keep/drop accuracy on your own labeled turns before relying on the thresholds.
