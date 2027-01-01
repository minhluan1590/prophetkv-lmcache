"""A local RAG server that answers with ProphetKV's reuse of cached document KV.

Each document is read once (its key/value cache is kept); a question then runs
ProphetKV over the cached documents instead of re-reading them.  Start it with

    python -m prophetkv.serve --model Qwen/Qwen2.5-1.5B-Instruct

then

    curl -s localhost:8077/v1/documents -d '{"title": "...", "text": "..."}'
    curl -s localhost:8077/v1/chat/completions -d '{"documents": ["doc-..."],
         "messages": [{"role": "user", "content": "..."}]}'

Endpoints: ``POST /v1/documents``, ``GET /v1/documents``,
``POST /v1/chat/completions`` (extra fields: ``documents``, ``p``, ``mode`` --
``prophetkv`` (default), ``full``, ``cacheblend``, ``naive``), ``GET /health``.

Only the text of the last ``user`` message is the question (system and earlier
messages are ignored); ``stream: true`` is refused.  ``/health`` reads
integers kept under the server lock, so it never iterates the cache while a
request is running.

It binds to 127.0.0.1 by default and serves one request at a time on one model
(no batching): a tool for one machine, not a serving engine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from .hf_engine import BlendEngine

__all__ = ["Prompter", "ProphetRAG", "RequestError", "make_server", "main"]

INSTRUCTION = "Please answer the question based on the given passages."
MODES = ("prophetkv", "full", "cacheblend", "naive")
MAX_BODY = 2_000_000
MAX_DRAIN = 8 * MAX_BODY


class RequestError(ValueError):
    """A bad request; ``status`` is the HTTP status to return."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class Prompter:
    """The three token pieces of a prompt: head (instruction), one per chunk,
    and the question tail.  Chunks are tokenised on their own, so a cached
    chunk is identical whatever question follows it."""

    def __init__(self, tokenizer, layout: str = "auto"):
        self.tok = tokenizer
        if layout == "auto":
            layout = "chat" if getattr(tokenizer, "chat_template", None) else "raw"
        if layout not in ("chat", "raw"):
            raise ValueError("layout must be auto, chat or raw")
        self.layout = layout

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False).input_ids)

    def pieces(self, question: str) -> tuple[list[int], list[int]]:
        """``(head ids, tail ids)`` for one question."""
        slot = "\x00PASSAGES\x00"
        if self.layout == "raw":
            return (self.encode(f"{INSTRUCTION}\nPassages:\n"),
                    self.encode(f"\nQuestion: {question}\nAnswer:"))
        messages = [{"role": "system", "content": INSTRUCTION},
                    {"role": "user", "content": f"Passages:\n{slot}\nQuestion: {question}"}]
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        head, sep, tail = text.partition(slot)
        if not sep:
            raise ValueError("the chat template does not keep the message text")
        return self.encode(head), self.encode(tail)

    def _split_word(self, word: str, limit: int) -> list[str]:
        """Pieces of one word (text without spaces, e.g. Chinese) each at most
        ``limit`` tokens: the longest character prefix that fits, repeatedly."""
        out, i = [], 0
        while i < len(word):
            lo, hi, best = i + 1, len(word), i + 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if len(self.encode(word[i:mid])) <= limit:
                    best, lo = mid, mid + 1
                else:
                    hi = mid - 1
            out.append(word[i:best])
            i = best
        return out

    def _split_paragraph(self, para: str, limit: int) -> list[str]:
        """Pieces of a paragraph each at most ``limit`` tokens: the paragraph
        itself if it fits, else split on whitespace, and a word that is still
        over the limit split by characters."""
        if len(self.encode(para)) <= limit:
            return [para]
        out, current, cur = [], [], 0
        for w in para.split():
            pieces = [w] if len(self.encode(w)) <= limit else self._split_word(w, limit)
            for piece in pieces:
                n = len(self.encode(piece))
                if current and cur + 1 + n > limit:
                    out.append(" ".join(current))
                    current, cur = [], 0
                cur = n if not current else cur + 1 + n
                current.append(piece)
        if current:
            out.append(" ".join(current))
        return out

    def chunks(self, title: str, text: str, chunk_tokens: int) -> list[str]:
        """Chunk strings ``title\\n\\nparagraphs\\n\\n`` of at most about
        ``chunk_tokens`` tokens: split on blank lines, a longer paragraph on
        words and a word longer than the budget by characters (text without
        spaces).  The title counts toward each chunk's budget."""
        head = f"{title}\n\n" if title else ""
        limit = max(1, chunk_tokens - len(self.encode(head)) - 4)
        units: list[str] = []
        for para in (p.strip() for p in text.split("\n\n")):
            if para:
                units.extend(self._split_paragraph(para, limit))
        groups: list[list[str]] = []
        size = 0
        start = len(self.encode(head)) + 2
        for u in units:
            n = len(self.encode(u)) + 2
            if not groups or size + n > chunk_tokens:
                groups.append([])
                size = start
            groups[-1].append(u)
            size += n
        return [head + "\n\n".join(g) + "\n\n" for g in groups]


class ProphetRAG:
    """Documents' KV kept in memory (least recently used dropped past
    ``max_cached_tokens``) and questions answered over them."""

    def __init__(self, engine: BlendEngine, prompter: Prompter, model_name: str,
                 chunk_tokens: int = 512, max_cached_tokens: int = 40_000,
                 max_context_tokens: int | None = None, eos_ids=()):
        if chunk_tokens < 1 or max_cached_tokens < 1:
            raise ValueError("chunk_tokens and max_cached_tokens must be positive")
        self.engine = engine
        self.prompter = prompter
        self.model_name = model_name
        self.chunk_tokens = chunk_tokens
        self.max_cached_tokens = max_cached_tokens
        limit = getattr(engine.model.config, "max_position_embeddings", None)
        self.max_context_tokens = max_context_tokens or limit
        self.eos_ids = set(eos_ids)
        self.device = next(engine.model.parameters()).device
        self.docs: OrderedDict[str, dict] = OrderedDict()
        self._head_cache: dict[tuple, tuple] = {}
        self._cached_tokens = 0

    # ------------------------------------------------------------ documents
    def _ids(self, ids: list[int]) -> torch.Tensor:
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def cached_tokens(self) -> int:
        """Tokens of KV held now (an integer kept under the server lock)."""
        return self._cached_tokens

    def doc_count(self) -> int:
        return len(self.docs)

    def add_document(self, title: str, text: str) -> dict:
        _clean_text(title, "title")
        _clean_text(text, "text")
        if not text.strip():
            raise RequestError("text must be a non-empty string")
        digest = hashlib.sha256(f"{self.model_name}\x00{title}\x00{text}".encode()).hexdigest()[:16]
        doc_id = f"doc-{digest}"
        if doc_id in self.docs:
            self.docs.move_to_end(doc_id)
            d = self.docs[doc_id]
            return {"id": doc_id, "tokens": d["tokens"], "chunks": len(d["ids"]), "cached": True}
        ids = [self.prompter.encode(c) for c in self.prompter.chunks(title, text, self.chunk_tokens)]
        tokens = sum(map(len, ids))
        if tokens > self.max_cached_tokens:
            raise RequestError(f"document has {tokens} tokens; the cache holds {self.max_cached_tokens}", 413)
        # evict first, so the cache never holds more than max_cached_tokens (even briefly)
        while self._cached_tokens + tokens > self.max_cached_tokens and self.docs:
            _, old = self.docs.popitem(last=False)
            self._cached_tokens -= old["tokens"]
        t0 = time.perf_counter()
        tensors = [self._ids(c) for c in ids]
        states = [self.engine.chunk_kv(t) for t in tensors]
        self._sync()
        self.docs[doc_id] = {"title": title, "ids": tensors, "states": states, "tokens": tokens}
        self._cached_tokens += tokens
        return {"id": doc_id, "tokens": tokens, "chunks": len(ids), "cached": False,
                "read_ms": round(1000 * (time.perf_counter() - t0), 1)}

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    # ------------------------------------------------------------ questions
    def ask(self, question: str, doc_ids: list[str], mode: str = "prophetkv", p: float = 0.3,
            max_new_tokens: int = 128) -> dict:
        """Answer one question over the cached documents.  ``recomputed_context_tokens``
        is the context rows recomputed in the final state: the whole context for
        ``full``, none for ``naive``, the selected set for ``prophetkv`` / ``cacheblend``
        (for ``cacheblend`` the full prefill of the layers up to the check layer is
        not counted)."""
        _clean_text(question, "question")
        if not question.strip():
            raise RequestError("the question is empty")
        if mode not in MODES:
            raise RequestError(f"mode must be one of {', '.join(MODES)}")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
            raise RequestError("p must be a number in [0, 1]")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 2048:
            raise RequestError("max_tokens must be an integer in [1, 2048]")
        if not isinstance(doc_ids, list) or not doc_ids or not all(isinstance(d, str) for d in doc_ids):
            raise RequestError("documents must be a non-empty list of document ids")
        missing = [d for d in doc_ids if d not in self.docs]
        if missing:
            raise RequestError(f"unknown documents (add them again): {missing}", 404)
        head, tail = self.prompter.pieces(question.strip())
        docs = [self.docs[d] for d in doc_ids]
        for d in doc_ids:
            self.docs.move_to_end(d)
        chunk_ids = [t for d in docs for t in d["ids"]]
        ctx_len = len(head) + sum(int(t.numel()) for t in chunk_ids)
        total = ctx_len + len(tail) + max_new_tokens
        if self.max_context_tokens and total > self.max_context_tokens:
            raise RequestError(f"{total} tokens exceed the model's {self.max_context_tokens}", 413)
        head_t, query = self._ids(head), self._ids(tail)
        key = tuple(head)
        if key not in self._head_cache:
            self._head_cache[key] = self.engine.chunk_kv(head_t)
        self._sync()
        t0 = time.perf_counter()
        ctx_ids = torch.cat([head_t] + chunk_ids)
        if mode == "full":
            r = self.engine.full(ctx_ids, query)
        else:
            states = [self._head_cache[key]] + [s for d in docs for s in d["states"]]
            ctx_k, ctx_v = self.engine.assemble_context(states)
            if mode == "prophetkv":
                r = self.engine.prophetkv(ctx_k, ctx_v, ctx_ids, query, p=p)
            elif mode == "cacheblend":
                r = self.engine.cacheblend(ctx_k, ctx_v, ctx_ids, query, check_layer=1, recomp_ratio=p)
            else:
                r = self.engine.naive(ctx_k, ctx_v, query)
        self._sync()
        t1 = time.perf_counter()
        ids = self.engine.greedy_generate(r["logits"], r["k"], r["v"], max_new_tokens=max_new_tokens,
                                          eos_token_ids=self.eos_ids)
        self._sync()
        t2 = time.perf_counter()
        finish = "stop" if ids and ids[-1] in self.eos_ids else "length"
        if finish == "stop":
            ids = ids[:-1]
        text = self.prompter.tok.decode(ids, skip_special_tokens=True)
        selected = r.get("selected")
        return {
            "text": text, "finish_reason": finish,
            "prompt_tokens": ctx_len + len(tail), "completion_tokens": len(ids),
            "mode": mode, "p": p if mode in ("prophetkv", "cacheblend") else None,
            "context_tokens": ctx_len,
            "recomputed_context_tokens": (ctx_len if mode == "full" else 0 if selected is None else int(selected.numel())),
            "first_token_ms": round(1000 * (t1 - t0), 1), "generate_ms": round(1000 * (t2 - t1), 1),
        }


def _clean_text(value, what: str) -> str:
    """A str that can be encoded as UTF-8 (no lone surrogates)."""
    if not isinstance(value, str):
        raise RequestError(f"{what} must be a string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise RequestError(f"{what} contains an invalid character")
    return value


def _completion(rag: ProphetRAG, body: dict) -> dict:
    if body.get("stream") not in (None, False):
        raise RequestError("stream is not supported")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    users = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    if not users or not isinstance(users[-1].get("content"), str):
        raise RequestError("the last user message needs a text content")
    r = rag.ask(_clean_text(users[-1]["content"], "the question"), body.get("documents"),
                body.get("mode", "prophetkv"), body.get("p", 0.3), body.get("max_tokens", 128))
    usage = {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]}
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    extra = {k: r[k] for k in ("mode", "p", "context_tokens", "recomputed_context_tokens",
                               "first_token_ms", "generate_ms")}
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
            "model": rag.model_name, "usage": usage, "prophetkv": extra,
            "choices": [{"index": 0, "finish_reason": r["finish_reason"],
                         "message": {"role": "assistant", "content": r["text"]}}]}


def make_server(rag: ProphetRAG, host: str = "127.0.0.1", port: int = 8077) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # no request bodies in logs
            pass

        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _drain(self, length: int) -> None:
            """Read and discard (a bounded part of) an oversized body so the client
            receives the 413 reply instead of a reset connection."""
            remaining = min(length, MAX_DRAIN)
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
            if length > MAX_DRAIN:
                self.close_connection = True

        def _body(self) -> dict:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise RequestError("a JSON body is required")
            try:
                length = int(raw_len)
            except ValueError:
                raise RequestError("Content-Length must be an integer")
            if length <= 0:
                raise RequestError("a JSON body is required")
            if length > MAX_BODY:
                self._drain(length)
                raise RequestError("the request is too large", 413)
            data = self.rfile.read(length)
            try:
                body = json.loads(data)
            except ValueError:
                raise RequestError("the body is not valid JSON")
            if not isinstance(body, dict):
                raise RequestError("the body must be a JSON object")
            return body

        def do_GET(self):
            try:
                if self.path == "/health":
                    self._send(200, {"ok": True, "model": rag.model_name, "documents": rag.doc_count(),
                                     "cached_tokens": rag.cached_tokens()})
                elif self.path == "/v1/documents":
                    with lock:
                        docs = [{"id": k, "title": d["title"], "tokens": d["tokens"]} for k, d in rag.docs.items()]
                    self._send(200, {"documents": docs})
                else:
                    self._send(404, {"error": {"message": "not found"}})
            except Exception as e:  # noqa: BLE001 - report, keep serving
                self._send(500, {"error": {"message": f"{type(e).__name__}: {e}"}})

        def do_POST(self):
            try:
                if self.path == "/v1/documents":
                    body = self._body()
                    with lock:
                        out = rag.add_document(body.get("title", ""), body.get("text"))
                elif self.path == "/v1/chat/completions":
                    body = self._body()
                    with lock:
                        out = _completion(rag, body)
                else:
                    self._send(404, {"error": {"message": "not found"}})
                    return
            except RequestError as e:
                self._send(e.status, {"error": {"message": str(e)}})
                return
            except Exception as e:  # noqa: BLE001 - report, keep serving
                self._send(500, {"error": {"message": f"{type(e).__name__}: {e}"}})
                return
            self._send(200, out)

    return ThreadingHTTPServer((host, port), Handler)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Local RAG server with ProphetKV.")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--layout", default="auto", choices=["auto", "chat", "raw"])
    ap.add_argument("--chunk-tokens", type=int, default=512)
    ap.add_argument("--max-cached-tokens", type=int, default=40_000)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float32"])
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32,
             "auto": torch.bfloat16 if device.type == "cuda" else torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    eos = set()
    for src in (tok.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, (list, tuple)):
            eos.update(int(x) for x in src if x is not None)
        elif src is not None:
            eos.add(int(src))
    rag = ProphetRAG(BlendEngine(model), Prompter(tok, args.layout), args.model,
                     chunk_tokens=args.chunk_tokens, max_cached_tokens=args.max_cached_tokens, eos_ids=eos)
    server = make_server(rag, args.host, args.port)
    print(f"serving {args.model} on http://{args.host}:{server.server_address[1]} ({device.type}, {rag.prompter.layout} layout)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
