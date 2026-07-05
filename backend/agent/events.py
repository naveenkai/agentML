"""Event protocol for streaming agent activity to the WebSocket.

Each piece of agent output (a thinking block, a code cell, a stage
transition, an HITL prompt, …) becomes an `AgentEvent` and is pushed onto
the `EventEmitter`'s internal asyncio queue.

Producer side (drains queue → forwards JSON to WS):
  - api/routes/ws.py :: _stream_events

Consumer side (creates events as the graph runs):
  - agent/driver.py :: run_agent_streaming → emitter.emit_*
  - agent/pipeline.py :: debate node → emitter.emit_debate_turn / verdict
  - agent/hitl.py  → emitter.emit_hitl_request (currently disabled)

The emitter's `close()` drains the queue and pushes a `done` sentinel so
any pending `queue.get()` waiters unblock — prevents the WS handler from
hanging if the agent exits abnormally.
"""

import asyncio
import json
from dataclasses import dataclass, field, asdict

from utils.timeutil import iso_utc


@dataclass
class AgentEvent:
    """A single event emitted by the agent during execution."""
    type: str                         # thinking | decision | code | stage_update | hitl_request | hitl_resume | text | error
    data: dict = field(default_factory=dict)
    stage: str = ""                   # current pipeline stage
    timestamp: str = field(default_factory=iso_utc)

    def to_json(self) -> str:
        return json.dumps(asdict(self))


class EventEmitter:
    """Push events to an asyncio queue for WebSocket streaming."""

    def __init__(self):
        self.queue: asyncio.Queue[AgentEvent] = asyncio.Queue()
        self._closed = False

    async def emit(self, event_type: str, data: dict = None, stage: str = ""):
        if self._closed:
            return
        try:
            event = AgentEvent(type=event_type, data=data or {}, stage=stage)
            await asyncio.wait_for(self.queue.put(event), timeout=10.0)
        except asyncio.TimeoutError:
            pass  # Queue blocked — drop event rather than deadlock
        except Exception:
            pass  # Never let emitter failures crash the pipeline

    async def emit_thinking(self, content: str, stage: str = ""):
        await self.emit("thinking", {"content": content}, stage)

    async def emit_decision(self, content: str, importance: str = "normal", stage: str = ""):
        await self.emit("decision", {"content": content, "importance": importance}, stage)

    async def emit_code(self, code: str, result: dict, description: str = "", stage: str = ""):
        await self.emit("code", {
            "code": code,
            "result": result,
            "description": description,
        }, stage)

    async def emit_stage_update(self, new_stage: str, progress: float = 0.0):
        await self.emit("stage_update", {"stage": new_stage, "progress": progress}, new_stage)

    async def emit_hitl_request(self, question: str, options: list[dict],
                                 context: str = "", stage: str = ""):
        await self.emit("hitl_request", {
            "question": question,
            "options": options,
            "context": context,
        }, stage)

    async def emit_text(self, content: str, stage: str = ""):
        await self.emit("text", {"content": content}, stage)

    async def emit_debate_turn(self, agent: str, content: str, round_num: int,
                                round_title: str = "", stage: str = "debate"):
        """Emit a single debate turn for the chat-style debate UI.

        Args:
            agent: "a" | "b" | "judge"
            content: The argument text
            round_num: 1, 2, 3, or 0 for judge
            round_title: e.g. "Agent A Opens", "Agent B Responds"
        """
        await self.emit("debate_turn", {
            "agent": agent,
            "content": content,
            "round": round_num,
            "round_title": round_title,
        }, stage)

    async def emit_debate_verdict(self, winner: str, winner_team: str,
                                   model_name: str, reasoning: str,
                                   stage: str = "debate"):
        """Emit the final judge verdict for the debate UI."""
        await self.emit("debate_verdict", {
            "winner": winner,
            "winner_team": winner_team,
            "model_name": model_name,
            "reasoning": reasoning,
        }, stage)

    async def emit_error(self, message: str, stage: str = ""):
        await self.emit("error", {"message": message}, stage)

    async def emit_done(self):
        await self.emit("done", {})

    def close(self):
        """Mark emitter as closed and drain remaining queue items.

        This prevents consumers from blocking forever on queue.get().
        """
        self._closed = True
        # Drain any pending items so queue.get() waiters can unblock
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except Exception:
                break
        # Put a final "done" sentinel so any lingering consumer unblocks
        try:
            self.queue.put_nowait(AgentEvent(type="done", data={}))
        except Exception:
            pass
