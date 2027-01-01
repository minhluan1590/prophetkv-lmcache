"""prophetkv/serve.py: the local RAG server over cached document KV.

Tiny random Qwen2 model + a character-level stub tokenizer (id = ord(c), all
ids below the tiny model's 256-token vocabulary); no pretrained weights.
"""

import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import prophetkv.serve as serve_mod
from prophetkv.hf_engine import BlendEngine
from prophetkv.serve import INSTRUCTION, Prompter, ProphetRAG, RequestError, make_server, parse_args
from tests.test_engine_small import make_model


class StubTokenizer:
    """Character-level tokenizer: one token per character (ord(c) < 256)."""

    def __init__(self, chat=True, eos_token_id=2):
        self.chat_template = "stub" if chat else None
        self.eos_token_id = eos_token_id

    def __call__(self, text, add_special_tokens=False):
        class Out:
            pass

        out = Out()
        out.input_ids = [ord(c) for c in text]
        return out

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) if (32 <= i < 127 or i == 10) else "?" for i in ids)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        system, user = messages[0]["content"], messages[1]["content"]
        return f"<s>S:{system}</s><s>U:{user}</s><s>A:"


def make_rag(**kw):
    kw.setdefault("chunk_tokens", 24)
    kw.setdefault("max_cached_tokens", 200)
    return ProphetRAG(BlendEngine(make_model()), Prompter(StubTokenizer(chat=False)), "tiny", **kw)


DOC_TEXT = "alpha beta gamma delta epsilon zeta eta theta iota kappa."


class TestPrompter(unittest.TestCase):
    def test_raw_pieces(self):
        p = Prompter(StubTokenizer(chat=False), "auto")
        self.assertEqual(p.layout, "raw")
        head, tail = p.pieces("Who won?")
        self.assertEqual(head, p.encode(f"{INSTRUCTION}\nPassages:\n"))
        self.assertEqual(tail, p.encode("\nQuestion: Who won?\nAnswer:"))
        self.assertNotIn("\x00", p.tok.decode(head))
        self.assertNotIn("\x00", p.tok.decode(tail))

    def test_chat_layout_splits_the_template_around_the_slot(self):
        p = Prompter(StubTokenizer(chat=True), "auto")
        self.assertEqual(p.layout, "chat")
        head, tail = p.pieces("Who won?")
        self.assertTrue(p.tok.decode(head).startswith("<s>S:Please answer"))
        self.assertTrue(p.tok.decode(head).endswith("Passages:\n"))
        self.assertTrue(p.tok.decode(tail).startswith("\nQuestion: Who won?"))
        self.assertTrue(p.tok.decode(tail).endswith("<s>A:"))
        with self.assertRaises(ValueError):
            Prompter(StubTokenizer(chat=True), "bogus")

    def test_chunks_keep_title_and_paragraphs(self):
        p = Prompter(StubTokenizer(chat=False), "auto")
        text = "first paragraph.\n\nsecond paragraph is here.\n\n\n\nthird one."
        chunks = p.chunks("My Title", text, chunk_tokens=30)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertTrue(c.startswith("My Title\n\n"))
            self.assertTrue(c.endswith("\n\n"))
            self.assertLessEqual(len(c), len("My Title\n\n") + 30 + 2)
        bodies = " ".join(c[len("My Title\n\n"):].strip() for c in chunks)
        self.assertIn("first paragraph.", bodies)
        self.assertIn("third one.", bodies)

    def test_long_paragraph_is_split_by_words(self):
        p = Prompter(StubTokenizer(chat=False), "auto")
        text = " ".join(f"w{i:02d}" for i in range(40))
        chunks = p.chunks("T", text, chunk_tokens=20)
        self.assertGreaterEqual(len(chunks), 2)
        joined = " ".join(c[len("T\n\n"):].strip() for c in chunks).split()
        self.assertEqual(joined, text.split())
        for c in chunks:
            self.assertLessEqual(len(c), 20)

    def test_text_without_spaces_is_split_by_characters(self):
        p = Prompter(StubTokenizer(chat=False), "auto")
        text = "x" * 100  # one "word": the tokenizer sees characters
        chunks = p.chunks("T", text, chunk_tokens=30)
        self.assertGreaterEqual(len(chunks), 4)
        self.assertEqual("".join(c[len("T\n\n"):].strip() for c in chunks), text)
        for c in chunks:
            self.assertLessEqual(len(p.encode(c)), 30)
        # the title counts toward the chunk budget
        with_title = p.chunks("A much longer title here", "y" * 100, chunk_tokens=30)
        for c in with_title:
            self.assertLessEqual(len(p.encode(c)), 30)


class TestProphetRAG(unittest.TestCase):
    def test_add_document_and_answer(self):
        rag = make_rag()
        d = rag.add_document("Doc", DOC_TEXT)
        self.assertFalse(d["cached"])
        self.assertTrue(d["id"].startswith("doc-"))
        self.assertGreaterEqual(d["chunks"], 2)
        self.assertEqual(d["tokens"], sum(int(t.numel()) for t in rag.docs[d["id"]]["ids"]))
        again = rag.add_document("Doc", DOC_TEXT)
        self.assertTrue(again["cached"])
        self.assertEqual(again["id"], d["id"])
        out = rag.ask("alpha?", [d["id"]], mode="prophetkv", p=0.5, max_new_tokens=3)
        self.assertEqual(out["mode"], "prophetkv")
        self.assertEqual(out["p"], 0.5)
        self.assertIn(out["finish_reason"], ("stop", "length"))
        self.assertEqual(out["completion_tokens"] + (1 if out["finish_reason"] == "stop" else 0) <= 3, True)
        self.assertEqual(out["context_tokens"], len(rag.prompter.pieces("alpha?")[0]) + d["tokens"])
        self.assertEqual(out["prompt_tokens"], out["context_tokens"] + len(rag.prompter.pieces("alpha?")[1]))
        self.assertLessEqual(out["recomputed_context_tokens"], out["context_tokens"])
        self.assertGreaterEqual(out["first_token_ms"], 0.0)

    def test_modes(self):
        rag = make_rag()
        d = rag.add_document("Doc", DOC_TEXT)["id"]
        full = rag.ask("alpha?", [d], mode="full", max_new_tokens=2)
        self.assertEqual(full["recomputed_context_tokens"], full["context_tokens"])
        self.assertIsNone(full["p"])
        naive = rag.ask("alpha?", [d], mode="naive", max_new_tokens=2)
        self.assertEqual(naive["recomputed_context_tokens"], 0)
        self.assertIsNone(naive["p"])
        pk = rag.ask("alpha?", [d], mode="prophetkv", p=1.0, max_new_tokens=2)
        self.assertEqual(pk["recomputed_context_tokens"], pk["context_tokens"])
        self.assertEqual(pk["text"], full["text"])
        pk0 = rag.ask("alpha?", [d], mode="prophetkv", p=0.0, max_new_tokens=2)
        self.assertEqual(pk0["recomputed_context_tokens"], 0)
        self.assertEqual(pk0["text"], naive["text"])
        cb = rag.ask("alpha?", [d], mode="cacheblend", p=0.5, max_new_tokens=2)
        self.assertEqual(cb["p"], 0.5)
        self.assertLessEqual(cb["recomputed_context_tokens"], cb["context_tokens"])

    def test_two_documents_and_question_change(self):
        rag = make_rag()
        a = rag.add_document("A", "first doc about rivers and lakes.")["id"]
        b = rag.add_document("B", "second doc about mountains.")["id"]
        o1 = rag.ask("rivers?", [a, b], max_new_tokens=2)
        o2 = rag.ask("mountains?", [a, b], max_new_tokens=2)
        self.assertEqual(o1["context_tokens"], o2["context_tokens"])
        self.assertEqual(o1["context_tokens"], len(rag.prompter.pieces("rivers?")[0])
                         + sum(d["tokens"] for d in rag.docs.values()))
        # asking again does not re-read the documents
        o3 = rag.ask("rivers?", [a, b], max_new_tokens=2)
        self.assertEqual(o1["text"], o3["text"])

    def test_lru_eviction(self):
        rag = make_rag(max_cached_tokens=110)
        ids = [rag.add_document(f"T{i}", DOC_TEXT)["id"] for i in range(4)]
        self.assertLessEqual(rag.cached_tokens(), 110)
        self.assertNotIn(ids[0], rag.docs)
        self.assertIn(ids[-1], rag.docs)
        with self.assertRaises(RequestError) as cm:
            rag.ask("alpha?", [ids[0]], max_new_tokens=2)
        self.assertEqual(cm.exception.status, 404)

    def test_asking_again_does_not_reread_documents(self):
        rag = make_rag()
        calls = {"n": 0}
        orig = rag.engine.chunk_kv

        def counting(ids):
            calls["n"] += 1
            return orig(ids)

        rag.engine.chunk_kv = counting
        d = rag.add_document("Doc", DOC_TEXT)["id"]
        after_add = calls["n"]
        rag.ask("alpha?", [d], max_new_tokens=2)
        rag.ask("alpha?", [d], max_new_tokens=2)
        self.assertEqual(calls["n"], after_add + 1)  # the instruction head, once; never a chunk

    def test_asking_refreshes_recency(self):
        # A 74 tokens, B 94, C 74: with 230 A (refreshed by the question) survives, B is evicted
        rag = make_rag(max_cached_tokens=230)
        a = rag.add_document("A", DOC_TEXT)["id"]
        b = rag.add_document("B", DOC_TEXT + " more words here")["id"]
        self.assertIn(a, rag.docs)
        self.assertIn(b, rag.docs)
        rag.ask("alpha?", [a], max_new_tokens=2)
        c = rag.add_document("C", DOC_TEXT)["id"]
        self.assertIn(a, rag.docs)
        self.assertIn(c, rag.docs)
        self.assertNotIn(b, rag.docs)
        self.assertLessEqual(rag.cached_tokens(), 230)
        self.assertEqual(rag.cached_tokens(), sum(d["tokens"] for d in rag.docs.values()))

    def test_health_counters_survive_concurrent_writes(self):
        rag = make_rag(max_cached_tokens=500)
        errors = []
        stop = threading.Event()

        def reader():
            try:
                while not stop.is_set():
                    rag.cached_tokens()
                    rag.doc_count()
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        t = threading.Thread(target=reader)
        t.start()
        try:
            for i in range(8):
                rag.add_document(f"T{i}", DOC_TEXT)
        finally:
            stop.set()
            t.join(timeout=10)
        self.assertEqual(errors, [])
        self.assertLessEqual(rag.cached_tokens(), 500)
        self.assertEqual(rag.cached_tokens(), sum(d["tokens"] for d in rag.docs.values()))

    def test_validation(self):
        rag = make_rag(max_context_tokens=60)
        d = rag.add_document("Doc", DOC_TEXT)["id"]
        for args, status in (
            (("", [d]), 400),
            (("q", []), 400),
            (("q", ["missing"]), 404),
            (("q", [d], "bogus"), 400),
            (("q", [d], "prophetkv", 1.5), 400),
            (("q", [d], "prophetkv", True), 400),
            (("q", [d], "prophetkv", 0.5), 413),
        ):
            with self.assertRaises(RequestError, msg=str(args)) as cm:
                rag.ask(*args, max_new_tokens=50)
            self.assertEqual(cm.exception.status, status, args)
        with self.assertRaises(RequestError) as cm:
            rag.ask("q", [d], max_new_tokens=0)
        self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(RequestError) as cm:
            rag.add_document("", "  ")
        self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(RequestError) as cm:
            rag.add_document(5, "text")
        self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(RequestError) as cm:
            rag.add_document("T", "x" * 500)
        self.assertEqual(cm.exception.status, 413)
        with self.assertRaises(RequestError) as cm:
            rag.add_document("T", "bad \ud800 text")
        self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(RequestError) as cm:
            rag.ask("bad \ud800 question", [d], max_new_tokens=2)
        self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(RequestError) as cm:
            rag.add_document("bad \ud800 title", "text")
        self.assertEqual(cm.exception.status, 400)


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = make_rag()
        cls.server = make_server(cls.rag, "127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _req(self, method, path, body=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_end_to_end(self):
        status, health = self._req("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["model"], "tiny")
        status, doc = self._req("POST", "/v1/documents", {"title": "Doc", "text": DOC_TEXT})
        self.assertEqual(status, 200)
        self.assertIn("id", doc)
        status, listed = self._req("GET", "/v1/documents")
        self.assertEqual(status, 200)
        self.assertIn(doc["id"], [d["id"] for d in listed["documents"]])
        status, r = self._req("POST", "/v1/chat/completions", {
            "documents": [doc["id"]], "max_tokens": 3,
            "messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "alpha?"}]})
        self.assertEqual(status, 200)
        self.assertEqual(r["object"], "chat.completion")
        self.assertEqual(r["choices"][0]["message"]["role"], "assistant")
        self.assertIsInstance(r["choices"][0]["message"]["content"], str)
        self.assertEqual(r["prophetkv"]["mode"], "prophetkv")
        self.assertEqual(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"],
                         r["usage"]["total_tokens"])
        status, full = self._req("POST", "/v1/chat/completions", {
            "documents": [doc["id"]], "max_tokens": 2, "mode": "full",
            "messages": [{"role": "user", "content": "alpha?"}]})
        self.assertEqual(status, 200)
        self.assertEqual(full["prophetkv"]["mode"], "full")

    def test_errors(self):
        status, e = self._req("GET", "/nope")
        self.assertEqual(status, 404)
        self.assertIn("error", e)
        status, _ = self._req("GET", "/v1/chat/completions")
        self.assertEqual(status, 404)
        status, e = self._req("POST", "/v1/documents", raw=b"{not json")
        self.assertEqual((status, "error" in e), (400, True))
        status, e = self._req("POST", "/v1/documents", {"title": "t"})
        self.assertEqual(status, 400)
        status, e = self._req("POST", "/v1/chat/completions", {"documents": ["x"], "messages": []})
        self.assertEqual(status, 400)
        status, e = self._req("POST", "/v1/chat/completions", {
            "documents": ["missing"], "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(status, 404)
        status, e = self._req("POST", "/v1/chat/completions", {
            "documents": [], "messages": [{"role": "user", "content": "q"}]})
        self.assertEqual(status, 400)


    def test_stream_is_refused(self):
        status, doc = self._req("POST", "/v1/documents", {"title": "Doc", "text": DOC_TEXT})
        status, r = self._req("POST", "/v1/chat/completions", {
            "documents": [doc["id"]], "stream": True, "max_tokens": 2,
            "messages": [{"role": "user", "content": "alpha?"}]})
        self.assertEqual(status, 400)
        self.assertIn("stream", r["error"]["message"])

    def test_oversized_body_gets_413(self):
        with patch.object(serve_mod, "MAX_BODY", 100):
            status, r = self._req("POST", "/v1/documents", {"title": "Doc", "text": "x" * 500})
        self.assertEqual(status, 413)
        self.assertIn("too large", r["error"]["message"])

    def test_bad_content_length_is_400(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as sock:
            sock.sendall(b"POST /v1/documents HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n"
                         b"Connection: close\r\n\r\n{}")
            data = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        self.assertTrue(data.startswith(b"HTTP/1.0 400") or data.startswith(b"HTTP/1.1 400"), data[:80])
        self.assertIn(b"Content-Length", data)

    def test_health_reflects_documents(self):
        status, doc = self._req("POST", "/v1/documents", {"title": "Doc", "text": DOC_TEXT + " unique one"})
        status, h = self._req("GET", "/health")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(h["documents"], 1)
        self.assertEqual(h["cached_tokens"], self.rag.cached_tokens())


class TestCli(unittest.TestCase):
    def test_defaults(self):
        a = parse_args([])
        self.assertEqual((a.host, a.port), ("127.0.0.1", 8077))
        self.assertNotEqual(a.port, 8765)  # the owner's demo server
        self.assertEqual(a.model, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual((a.layout, a.chunk_tokens, a.max_cached_tokens), ("auto", 512, 40000))
        b = parse_args(["--port", "9001", "--layout", "raw", "--dtype", "float32"])
        self.assertEqual((b.port, b.layout, b.dtype), (9001, "raw", "float32"))


if __name__ == "__main__":
    unittest.main()
