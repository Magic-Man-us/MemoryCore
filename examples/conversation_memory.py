"""Offline example: automatic capture after a reply and automatic recall before the next.

The embedder is a toy hashed bag-of-words and the gate is a keyword rule, so this runs
with no model and no network. In a real host, replace them with:

    embedder = LocalSentenceEmbedder("./models/my-model", model_id=..., revision=..., dimensions=384)
    gate = DecisionsRelevanceGate(AsyncOpenAI().decisions.create)
"""

import asyncio
import hashlib
import re

from memory_core import EmbeddingSpec, MemoryCore
from memory_core.integrations import (
    ConversationMemory,
    Exchange,
    RelevanceVerdict,
    SelectionPolicy,
    TurnRequest,
)
from memory_core.memory.models import TaskContext
from memory_core.runtime import MaintenancePolicy

DIMENSIONS = 64
DURABLE = ("always", "never", "prefer", "we deploy", "decided", "must")


class ToyEmbedder:
    spec = EmbeddingSpec(
        model_id="example-hashed-words", revision="1", dimensions=DIMENSIONS
    )

    async def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSIONS
            for word in re.findall(r"\w+", text.casefold()):
                digest = hashlib.sha256(word.encode()).digest()
                vector[digest[0] % DIMENSIONS] += 1.0
            vectors.append(vector if any(vector) else [1.0] + [0.0] * (DIMENSIONS - 1))
        return vectors


async def keyword_gate(request):
    verdicts = []
    for segment in request.segments:
        hits = sum(marker in segment.text.casefold() for marker in DURABLE)
        verdicts.append(
            RelevanceVerdict(
                index=segment.index,
                relevance=0.95 if hits else 0.05,
                importance=min(1.0, hits / 2),
            )
        )
    return verdicts


async def fake_model(prompt):
    return "Understood. I will keep that in mind for this project."


async def main():
    embedder = ToyEmbedder()
    memory = MemoryCore.local(
        ":memory:",
        embedding_spec=embedder.spec,
        embedder=embedder,
        maintenance=MaintenancePolicy(background=False),
    )
    conversation = ConversationMemory(
        memory,
        owner_id="alice",  # From the host's authenticated session, never from the model.
        policy=SelectionPolicy(),
        gate=keyword_gate,
        count_tokens=lambda text: len(text.split()),
    )
    context = TaskContext(task_id="chat-1", project_id="delivery")
    turns = [
        "Hi there!\n\nWe deploy with Spinnaker, and I always use uv for Python packages.",
        "Which tool should I use for Python packages here?",
    ]
    for user_text in turns:
        draft = await conversation.before_reply(
            TurnRequest(context=context, user_text=user_text, max_tokens=2000)
        )
        recalled = [hit.memory.summary for hit in draft.supporting]
        prompt = "\n\n".join(part for part in (draft.text, user_text) if part)
        reply = await fake_model(prompt)
        # Only after the provider confirmed the reply.
        report = await conversation.after_reply(
            draft, Exchange(user_text=user_text, assistant_text=reply)
        )
        # Selected segments are queued; the worker reconciles them into memory. A
        # real host runs `async with memory:` and the background worker does this.
        while await memory.worker.run_once():
            pass
        print(f"user: {user_text!r}")
        print(f"  recalled before reply: {recalled}")
        for item in report.segments:
            print(
                f"  {item.outcome.value:<10} relevance={item.relevance:.2f} "
                f"importance={item.importance:.2f} {item.segment.text!r}"
            )
    memory.service.store.db.dispose()


if __name__ == "__main__":
    asyncio.run(main())
