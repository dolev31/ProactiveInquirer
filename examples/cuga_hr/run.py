"""Seven questions to a CUGA agent with CUGA's own HR documents, its replies reviewed by Seek.

The agent is that of CUGA's docs/examples/knowledge_demo/main.py. The questions are in
questions.json, fixed before any model saw them, each with what the documents say that nobody asked
for, or "nothing". Start `pinq-seek up --agent`, set what it prints, set your model for CUGA, and in
an empty folder (CUGA keeps its knowledge base where it starts):

    python .../examples/cuga_hr/run.py .../knowledge_demo/sample_data/agent_level > table.md
"""

import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("DYNACONF_KNOWLEDGE__ENABLED", "true")  # read when CUGA is imported

from cuga import CugaAgent
from pinq_seek_client.adapters.cuga import proactive

WAIT_S = 120.0  # for a review, after the reply


def cell(text: object) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


async def main(folder: str) -> None:
    documents = sorted(Path(folder).glob("*.md"))
    if not documents:
        sys.exit(f"no .md documents in {folder}")
    loop = asyncio.get_running_loop()
    now: dict[str, asyncio.Future] = {}  # what the review of the question being asked has said

    def said(what: str, value: object) -> None:  # from the loop or from a thread
        future = now[what]
        loop.call_soon_threadsafe(lambda: future.done() or future.set_result(value))

    async def send(addition: str) -> None:
        said("addition", addition)

    agent = proactive(
        CugaAgent(enable_knowledge=True),
        on_addition=send,
        on_review=lambda record: said("record", record),
    )
    try:
        for path in documents:
            done = await agent.knowledge.ingest(str(path), scope="agent")
            if done.get("status") != "completed":
                sys.exit(f"{path.name} was not ingested: {done.get('status')}")
        print("| question | first reply | addition, or why none | seconds: reply, with review |")
        print("|---|---|---|---|")
        for item in json.loads(Path(__file__).with_name("questions.json").read_text("utf-8")):
            now.update(record=loop.create_future(), addition=loop.create_future())
            began = time.monotonic()
            result = await agent.invoke(item["question"], thread_id=f"hr-{uuid.uuid4().hex}")
            replied = time.monotonic() - began
            try:
                outcome = (await asyncio.wait_for(now["record"], WAIT_S))["outcome"]
                after = f"(silent: {outcome})"
                if outcome == "spoke":
                    after = await asyncio.wait_for(now["addition"], WAIT_S)
            except TimeoutError:
                after = f"(no review within {WAIT_S:.0f} s)"
            seconds = f"{replied:.0f}, {time.monotonic() - began:.0f}"
            row = (item["question"], result.answer or result.error, after, seconds)
            print("| " + " | ".join(map(cell, row)) + " |", flush=True)
    finally:
        await agent.aclose()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: run.py FOLDER_OF_THE_FOUR_DOCUMENTS")
    asyncio.run(main(sys.argv[1]))
