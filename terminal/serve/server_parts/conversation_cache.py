"""Conversation cache telemetry shared by the monitor and Prometheus endpoints."""
import os
import re
import threading
import time


class ConvCacheLog:
    """#596: the engine's conversation cache as its log tells it (the engine writes "strata serve: conversation
    cache: parked N tokens ...; parked=P bytes=B evictions=E" and "restored N tokens ...; parked=P bytes=B" to stderr,
    which is the log): read on from where it was last read, from the start of the engine's current run."""
    # #879: these two completed recovery messages follow ConversationCache::clear(), which removes every parked
    # entry and its retained K/V.  Keep history counters: the clear is not a cache park or restore event.
    CLEARED = re.compile(
        r"strata serve: after non-finite logits \(#879\): (?:the restored session replaces the live one; dropped \d+ parked "
        r"conversations?|dropped the live session, \d+ checkpoints?, \d+ parked conversations? and \d+ idle slots? "
        r"\(\d+ running slots? not kept after their reply\); reading this prompt from token 0)$")
    EVENT = re.compile(r"conversation cache: (parked|skipped|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)"
                       r"(?: evictions=(\d+))?")
    DROPPED = re.compile(r"conversation cache: dropped \d+ superseded .*?parked=(\d+)")
    # #6081: a park the cache refused, by reason (the engine's "skip parking (...)" / "allocation failed" lines; a
    # "skipped N tokens" line is put()'s refusal).  The first match names the reason; any other text is the size
    # estimate's own error ("estimate").
    SKIP = re.compile(r"conversation cache: (?:skip parking \((.*)\)|allocation failed; skip parking)")
    REASONS = (("gave no memory back", "ram_no_progress"), ("physical RAM admission", "ram_floor"),
               ("RAM floor after capture", "ram_after_capture"), ("exceeds available budget", "budget"),
               ("below the", "short"), ("stage CUDA", "estimate"))
    READ_MAX = 1 << 20                                  # at most the last MiB of new lines per read
    # 0.2.25: strata-inkling's own words (ink_serve.h): a conversation parked in host RAM (--slot-cache-mib) and put back, one dropped when the budget is full, and the disk layer
    # (--conversation-cache-dir): on at start, a conversation written to a file, one read back (also after a restart).
    INK_PARK = re.compile(r"\[ink-serve\] slot \d+: conversation of (\d+) tokens parked in host RAM \(([\d.]+) MiB; (\d+) parked, ([\d.]+) of ([\d.]+) MiB\)")
    INK_BACK = re.compile(r"\[ink-serve\] slot \d+: parked conversation of (\d+) tokens put back \((\d+) parked, ([\d.]+) MiB\)")
    INK_DROP = re.compile(r"\[ink-serve\] parked conversation of (\d+) tokens dropped")
    INK_NOFIT = re.compile(r"\[ink-serve\] a conversation of \d+ tokens \([\d.]+ MiB\) does not fit the [\d.]+ MiB slot cache")
    INK_DISK_ON = re.compile(r"\[ink-serve\] conversation cache on: .*?, (\d+) conversation file\(s\), ([\d.]+) of ([\d.]+) MiB")
    INK_DISK_WRITE = re.compile(r"\[ink-serve\] slot \d+: conversation of (\d+) tokens written to the conversation cache \([\d.]+ MiB, [\d.]+ s; (\d+) file\(s\), ([\d.]+) of ([\d.]+) MiB\)")
    INK_DISK_READ = re.compile(r"\[ink-serve\] slot \d+: conversation of (\d+) tokens read from the conversation cache")

    def __init__(self):
        self.key, self.pos = None, 0
        self.lock = threading.Lock()                    # polls come from several request / monitor threads at once
        self.reset()

    def reset(self):
        self.after_write = False                        # the line before was a conversation file write: the RAM-park line that follows is the same park
        self.state = {"parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0, "last_event": None,
                      "last_tokens": None, "last_at": None, "refused": {}, "refused_total": 0, "last_refused": None,
                      "disk_on": False, "disk_files": 0, "disk_mib": 0.0, "disk_cap_mib": 0.0, "disk_writes": 0, "disk_reads": 0}

    def snapshot(self, engine) -> dict:
        return self.poll(getattr(engine, "log_path", None), getattr(engine, "log_start", None))

    def poll(self, path, start) -> dict:
        """The state after the log's new lines; `start` is where the engine's current run began in it.  One poll at a
        time: a second one moved `pos` between the size check and the seek and raised ValueError (negative seek)."""
        with self.lock:
            st = self._poll(path, start)
            st["refused"] = dict(st["refused"])         # a copy: the caller's view does not move with later polls
            return st

    def _event(self, action, tokens, now, count=True):
        if count:
            self.state["parks" if action == "parked" else "restores"] += 1
        self.state.update(last_event=action, last_tokens=int(tokens), last_at=now)

    def _refused(self, reason: str) -> None:
        st = self.state
        st["refused"][reason] = st["refused"].get(reason, 0) + 1
        st["refused_total"] += 1
        st["last_refused"] = reason

    def _ink_line(self, line: str, now: float) -> None:
        """One line of strata-inkling's serve loop (see INK_*): the same card, the same counters."""
        st = self.state
        m = self.INK_PARK.search(line)
        if m:
            st["parked"], st["bytes"] = int(m.group(3)), int(float(m.group(4)) * 1048576)
            # The disk layer already counted a park on the preceding write.
            self._event("parked", m.group(1), now, count=not self.after_write)
            self.after_write = False
            return
        m = self.INK_BACK.search(line)
        if m:
            st["parked"], st["bytes"] = int(m.group(2)), int(float(m.group(3)) * 1048576)
            self._event("restored", m.group(1), now)
            return
        if self.INK_DROP.search(line):
            st["evictions"] += 1
            return
        if self.INK_NOFIT.search(line):
            self._refused("budget")
            return
        m = self.INK_DISK_ON.search(line)
        if m:
            st["disk_on"], st["disk_files"], st["disk_mib"], st["disk_cap_mib"] = True, int(m.group(1)), float(m.group(2)), float(m.group(3))
            return
        m = self.INK_DISK_WRITE.search(line)
        if m:
            st["disk_on"], st["disk_files"], st["disk_mib"], st["disk_cap_mib"] = True, int(m.group(2)), float(m.group(3)), float(m.group(4))
            st["disk_writes"] += 1
            self.after_write = True
            self._event("parked", m.group(1), now)
            return
        m = self.INK_DISK_READ.search(line)
        if m:
            st["disk_reads"] += 1
            self._event("restored from disk", m.group(1), now)

    def _poll(self, path, start) -> dict:
        if not path or start is None:
            return dict(self.state)
        if self.key != (path, start):                   # another start of the engine: its cache starts empty
            self.key, self.pos = (path, start), start
            self.reset()
        try:
            size = os.path.getsize(path)
            if size < self.pos:                         # the log was emptied or replaced
                self.pos = 0
            if size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return dict(self.state)
        end = data.rfind(b"\n") + 1                     # whole lines only: the rest is read next time
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if "[ink-serve]" in line:
                self._ink_line(line, now)
                continue
            if "conversation cache:" not in line:
                if self.CLEARED.fullmatch(line):
                    self.state["parked"] = self.state["bytes"] = 0
                continue
            m = self.EVENT.search(line)
            if m:
                st = self.state
                st["parked"], st["bytes"] = int(m.group(3)), int(m.group(4))
                if m.group(5) is not None:
                    st["evictions"] = int(m.group(5))
                if m.group(1) != "skipped":
                    self._event(m.group(1), m.group(2), now)
                else:
                    self._refused("put")
                continue
            m = self.DROPPED.search(line)
            if m:
                self.state["parked"] = int(m.group(1))
                continue
            m = self.SKIP.search(line)
            if m:
                text = m.group(1)
                if text is None:
                    self._refused("alloc")
                else:
                    self._refused(next((r for k, r in self.REASONS if k in text), "estimate" if text else "other"))
        return dict(self.state)


def conversation_cache_view(info: dict, hist: list, totals: dict, parked: dict) -> dict:
    """#596: the Monitor's Conversation cache card: the parked conversations (the engine's opt-in
    --conversation-cache-mib: budget, slots, what its log says) and how much of the prompts the cache gave back."""
    mib = info.get("conversation_cache_mib")
    if not (isinstance(mib, int) and mib > 0):
        # strata-inkling's own budget (--slot-cache-mib, INFO slot_cache_mib; 0 when the load cannot park): the same card
        try:
            slot_mib = int(info.get("slot_cache_mib") or 0)
        except (TypeError, ValueError):
            slot_mib = 0
        if slot_mib > 0:
            mib = slot_mib
    last = hist[-1] if hist else None
    return {"enabled": (isinstance(mib, int) and mib > 0) or bool(parked.get("disk_on")), "budget_mib": mib if isinstance(mib, int) else None,
            "slots": info.get("conversation_cache_slots"), **parked,
            "requests": len(hist), "requests_reused": sum(1 for r in hist if (r.get("reused") or 0) > 0),
            "reused_tokens": totals.get("reused", 0), "prompt_tokens": totals.get("prompt_tokens", 0),
            "last_reused": last.get("reused") if last else None,
            "last_prompt": last.get("prompt_tokens") if last else None}
