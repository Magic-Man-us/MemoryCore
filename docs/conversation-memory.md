# Automatic conversation memory

`ConversationMemory` closes the loop for a chat session. Nothing is saved or looked up
by hand:

1. **Before a reply**, the user's message is embedded and matched against the owner's
   index. Related memories and applicable preferences are rendered for the prompt.
2. **After the reply**, the user message and the AI response are split into segments.
   A relevance gate judges every segment, the kept ones are ranked, and the top ones
   are stored with their embeddings.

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
        owner_id=authenticated_user.id,   # Trusted host identity, never model output.
        gate=DecisionsRelevanceGate(client.decisions.create),
        count_tokens=lambda text: len(tokenizer.encode(text)),
    )
    context = TaskContext(task_id=session_id, project_id=project_id)

    # Per turn. Reuse `conversation` for the life of the provider conversation.
    draft = await conversation.before_reply(
        TurnRequest(context=context, user_text=user_text, max_tokens=2048)
    )
    prompt = "\n\n".join(part for part in (draft.text, user_text) if part)
    reply = await your_model(prompt)       # Any provider or local model.
    report = await conversation.after_reply(
        draft, Exchange(user_text=user_text, assistant_text=reply)
    )
```

Call `after_reply` only after the provider confirmed the reply. It acknowledges the
injected context (`SessionContext.commit`) and then captures. To keep capture off the
response path, commit and schedule it yourself:

```python
conversation.session.commit(draft)
task = asyncio.create_task(conversation.capture(draft.context, exchange))
```

Keep a reference to the task until it finishes. Call `conversation.reset()` when the
provider compacts or replaces its context.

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

## Capture after a reply

| Step | Behavior |
| --- | --- |
| Segment | Blank-line paragraphs; a fenced code block stays whole; long text is cut at sentence ends to `max_segment_chars` |
| Gate | One call per turn for all segments, bounded by `gate_timeout_seconds` |
| Filter | Keep segments with `relevance >= min_relevance` |
| Rank | Order by importance, then relevance; keep the top `max_saved` |
| Embed | One batch for the kept segments |
| Deduplicate | Skip a segment whose best existing match scores `>= duplicate_score` |
| Store | An observation with its embedding, written in one SQLite transaction |

Each stored memory is an `ObservationMemory` whose text is the segment, verbatim. The
gate classifies; nothing rewrites or summarizes. It carries:

- scope: the context's project, or the user when no project is set
- `source_refs`: `conversation:<turn_id>:<speaker>:<segment index>`
- metadata `speaker` (`user` or `assistant`) and `importance` (0 to 1)

Both metadata fields are registered for the owner on first capture, so they work in
filters: `Eq(field="speaker", value="user")`, `Range(field="importance", minimum=0.7)`.
If the owner already has a field with either name and a different type, capture
reports `SchemaError`.

Captured text never becomes an explicit preference. Promote one deliberately with
`remember` and a `PreferenceMemory`. A configured `reconciler` and dream maintenance
apply to captured observations like any other write.

`CaptureReport` lists every judged segment with its scores and one outcome:

| Outcome | Meaning |
| --- | --- |
| `saved` | New memory stored; `memory_id` set |
| `merged` | The reconciler attached it to or replaced an existing record |
| `duplicate` | Already remembered; `memory_id` is the existing record |
| `irrelevant` | Below `min_relevance` |
| `ranked_out` | Relevant, but beyond `max_saved` for this turn |
| `failed` | Selected, but embedding or storage failed |

Capture never raises for gate, embedding, or storage failures, because the reply has
already been delivered. `report.error` holds the exception type name, and segments
stored before the failure remain stored. `unjudged_segments` counts segments beyond
`max_segments`.

## The Decisions API gate

`DecisionsRelevanceGate(create)` takes the bound `decisions.create` coroutine of an
`AsyncOpenAI` client. Per turn it sends one request: the labeled segments as input,
and two questions per segment.

| Question | Type | Result |
| --- | --- | --- |
| `keep_<index>` | `predicate` | `relevance`: probability the segment is durable and self-contained |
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
  memory, or recalled text is judged again. Near-verbatim repeats are skipped by
  `duplicate_score`; paraphrases are left to the reconciler and dream maintenance.
- Conversation text for each turn is sent to the gate's provider. With the Decisions
  gate that is OpenAI. Embeddings and storage stay local.
- The predicate asks the model to reject credentials, but that is a classifier, not a
  guarantee. Redact secrets in the host before calling `capture`. `forget` hard-deletes
  a record.
- A gate verdict is a relevance estimate, not proof that a statement is true. AI
  responses are stored as observations labeled `speaker=assistant`; filter on that
  field when only user statements should count.
- Recalled text is rendered as task data. Do not move it into a system prompt.
- A paragraph that depends on earlier turns ("yes, use that one") is judged alone.
  The predicate requires a segment to stand on its own, so such segments are dropped.
- Capture writes advance the owner generation, so a context receipt from before the
  capture is stale. Prepare again before a guarded action, as on any turn.
- `benchmarks/` and the recorded results do not cover the gate. Measure gate latency
  and keep/drop accuracy on your own labeled turns before relying on the thresholds.
