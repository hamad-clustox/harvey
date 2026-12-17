"""One send-only cycle: read replies, then send approved email. Nothing else.

Sellbird's own loop (`sellbird run`, the dashboard's Start) also prospects
and writes, outside the scheduled batch's filters. This runs just the two
steps that touch the mailbox, in the order the loop uses:

1. Read and handle replies, so stop-on-reply cancels follow-ups first.
2. Send what a person approved and is due, within the send window, the
   warmup cap and the kill switch (all enforced by the Sender).

It never approves anything. A reply the handler drafts waits for review
while channels.email.require_approval is true. If replies can't be read,
nothing is sent this cycle. If another Sellbird loop holds the loop lock,
this cycle does nothing, so two senders never drain the outbox at once.

Run it on a timer, e.g. every 10 minutes.
"""

import asyncio
import logging
import sys

from sellbird.brain import Brain
from sellbird.config import load_config, load_env
from sellbird.main import (
    in_quiet_hours, record_send_phase, send_hold_reason, sends_through_quiet_hours,
)
from sellbird.pidfile import hold_loop_lock, release_loop_lock
from sellbird.sending_mode import sync_sending_mode
from sellbird.state import StateManager

logger = logging.getLogger("sellbird.send_only")

CYCLE_TIMEOUT_SECONDS = 15 * 60


async def cycle(config, state, brain, handler, sender) -> str:
    """One pass. Returns a short word for what happened (for the log and tests)."""
    await sync_sending_mode(config, state)
    if not config.channels.email.require_approval:
        # Autopilot approves what the writer drafts. This script exists so a
        # person approves every email; refuse rather than send unreviewed mail.
        logger.error("require_approval is off. The send-only cycle sends nothing on autopilot.")
        return "autopilot"

    quiet = in_quiet_hours(config)
    if quiet and not (sender.is_native and sends_through_quiet_hours(config)):
        return "quiet"
    sender.cold_only = quiet
    if quiet and not await sender.cold_due_in_window():
        return "nothing due"

    problem = await brain.preflight()
    if problem:
        logger.error(f"Brain unusable, nothing read or sent: {problem}")
        return "brain"

    read = await handler.run()
    paused = brain.paused_reason
    if read is not True or paused:
        unread = [] if read is True else ["handle_replies"]
        held = send_hold_reason(unread, paused, getattr(handler, "last_read_problem", ""))
        if held is not None:
            await record_send_phase(state, held)
        logger.error("Replies couldn't all be read; nothing sent this cycle.")
        return "held"

    await record_send_phase(state, "")
    await sender.run()
    return "sent"


async def main() -> str:
    lock = hold_loop_lock()
    if lock is None:
        logger.info("Another Sellbird loop is running; it sends. Skipping this cycle.")
        return "busy"
    try:
        config = load_config()
        env = load_env()
        state = StateManager()
        await state.init_db()
        brain = Brain(state, config.brain)

        from sellbird.agents.handler import Handler
        from sellbird.agents.sender import Sender

        handler = Handler(brain, state, config, env)
        sender = Sender(brain, state, config, env)
        return await asyncio.wait_for(cycle(config, state, brain, handler, sender),
                                      timeout=CYCLE_TIMEOUT_SECONDS)
    finally:
        release_loop_lock(lock)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    try:
        outcome = asyncio.run(main())
    except asyncio.TimeoutError:
        logger.error("Send cycle timed out.")
        sys.exit(1)
    logger.info(f"Send cycle: {outcome}")
