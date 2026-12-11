"""Every bundled coding problem ships a Python test suite; these reference solutions prove
each suite can be passed, so a candidate is never graded against an unsatisfiable test."""

import ast
import asyncio
import inspect
import json
from pathlib import Path

import pytest

BANK_PATH = Path(__file__).resolve().parents[1] / "src" / "mockery" / "banks" / "coding.json"
QUESTIONS = json.loads(BANK_PATH.read_text(encoding="utf-8"))["questions"]

REFERENCE_SOLUTIONS: dict[str, str] = {
    "code_ttl_lru_01": """from collections import OrderedDict
class TTLLRUCache:
    def __init__(self, capacity: int):
        self.capacity, self.items = capacity, OrderedDict()
    def get(self, key, now_ms):
        val, exp = self.items.get(key, (None, -1))
        if exp <= now_ms:
            self.items.pop(key, None)
            return None
        self.items.move_to_end(key)
        return val
    def put(self, key, value, ttl_ms, now_ms):
        if self.capacity > 0:
            self.items = OrderedDict((k, v) for k, v in self.items.items() if k != key and now_ms < v[1])
            while len(self.items) >= self.capacity:
                self.items.popitem(last=False)
            self.items[key] = (value, now_ms + ttl_ms)""",
    "code_rate_01": """class RateLimiter:
    def __init__(self, limit: int, window_ms: int):
        self.limit, self.window_ms, self.hits = limit, window_ms, {}
    def allow(self, user_id, now_ms):
        hits = [t for t in self.hits.get(user_id, ()) if t > now_ms - self.window_ms]
        ok = len(hits) < self.limit
        self.hits[user_id] = hits + ([now_ms] if ok else [])
        return ok""",
    "code_sse_01": r"""import re
class SSEParser:
    def __init__(self):
        self.buffer, self.event, self.data = "", "", []
    def feed(self, chunk):
        self.buffer, out = self.buffer + chunk, []
        while (m := re.search(r"\r\n|\n|\r(?!$)", self.buffer)):
            line, self.buffer = self.buffer[:m.start()], self.buffer[m.end():]
            if not line:
                if self.data:
                    out.append({"event": self.event or "message", "data": "\n".join(self.data)})
                self.event, self.data = "", []
            elif not line.startswith(":"):
                name, _, val = line.partition(":")
                val = val.removeprefix(" ")
                if name == "event":
                    self.event = val
                elif name == "data":
                    self.data.append(val)
        return out""",
    "code_dag_01": """def schedule_layers(tasks, deps):
    rem, edges, layers = set(tasks), set(deps), []
    while rem:
        wave = sorted(rem - {b for a, b in edges if a in rem})
        if not wave:
            raise ValueError("cycle detected")
        layers.append(wave)
        rem -= set(wave)
    return layers""",
    "code_undo_01": """class TextEditor:
    def __init__(self):
        self.hist, self.i = [""], 0
    def _edit(self, pos, length, text):
        cur = self.hist[self.i]
        p = max(0, min(pos, len(cur)))
        end = p + max(0, length)
        self.hist, self.i = self.hist[:self.i + 1] + [cur[:p] + text + cur[end:]], self.i + 1
        return cur[p:end]
    def _step(self, d):
        if not 0 <= self.i + d < len(self.hist):
            return False
        self.i += d
        return True
    def insert(self, pos, text):
        self._edit(pos, 0, text)
    def delete(self, pos, length):
        return self._edit(pos, length, "")
    def undo(self):
        return self._step(-1)
    def redo(self):
        return self._step(1)
    def get_text(self):
        return self.hist[self.i]""",
    "code_merge_int_01": """def find_free_slots(schedules, day_start, day_end, duration):
    busy = sorted((max(s, day_start), min(e, day_end)) for p in schedules for s, e in p if e > day_start and s < day_end)
    free, cur = [], day_start
    for s, e in [*busy, (day_end, day_end)]:
        if s - cur >= duration:
            free.append((cur, s))
        cur = max(cur, e)
    return free""",
    "code_async_pool_01": """import asyncio
async def run_with_limit(items, worker, limit):
    sem = asyncio.Semaphore(max(1, limit))
    async def run(x):
        async with sem:
            return await worker(x)
    return await asyncio.gather(*(run(x) for x in items))""",
    "code_kv_txn_01": """class TransactionalKV:
    _DEL = object()
    def __init__(self):
        self.frames = [{}]
    def set(self, k, v):
        self.frames[-1][k] = v
    def get(self, k):
        v = next((f[k] for f in reversed(self.frames) if k in f), None)
        return None if v is self._DEL else v
    def delete(self, k):
        self.frames[-1][k] = self._DEL
    def begin(self):
        self.frames.append({})
    def commit(self):
        return bool(len(self.frames) > 1 and (self.frames[-2].update(self.frames.pop()) or True))
    def rollback(self):
        return bool(len(self.frames) > 1 and self.frames.pop() is not None)""",
}


def _run_like_pyodide(source: str, namespace: dict) -> None:
    result = eval(compile(source, "<bank>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), namespace)
    if inspect.iscoroutine(result):
        asyncio.run(result)


def test_every_coding_question_has_a_reference_solution_and_difficulty() -> None:
    assert {q["id"] for q in QUESTIONS} == set(REFERENCE_SOLUTIONS)
    assert all(q.get("difficulty") in {"Easy", "Medium", "Hard"} for q in QUESTIONS)


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: q["id"])
def test_python_suite_passes_reference_and_fails_starter(question: dict, capsys: pytest.CaptureFixture[str]) -> None:
    suite, solved, untouched = question["tests"]["python"], {}, {}
    _run_like_pyodide(REFERENCE_SOLUTIONS[question["id"]], solved)
    _run_like_pyodide(suite, solved)
    assert "ALL TESTS PASSED" in capsys.readouterr().out
    _run_like_pyodide(question["starter_code"]["python"], untouched)
    with pytest.raises(Exception):
        _run_like_pyodide(suite, untouched)
