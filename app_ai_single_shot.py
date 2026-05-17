#!/usr/bin/env python3
"""Tiny command-line RAG chatbot for the /dev/color technical assessment."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import sys
import textwrap
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_CORPUS_PATH = Path(__file__).with_name("devcolorfaq.txt")
DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_PROMPTS = [
    "How can /dev/color help me develop my career?",
    "How can I contribute to /dev/color?",
    "In which cities is /dev/color located?",
]

STOP_WORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "of",
    "on",
    "or",
    "the",
    "to",
    "which",
    "with",
    "your",
}


@dataclass(frozen=True)
class CorpusEntry:
    """A searchable chunk from the FAQ corpus."""

    entry_id: int
    text: str


@dataclass(frozen=True)
class RetrievedEntry:
    """A chunk selected for a query."""

    entry: CorpusEntry
    score: float


def tokenize(text: str) -> list[str]:
    """Normalize text into terms used by the local retriever."""

    raw_tokens = re.findall(r"/?[a-z0-9][a-z0-9'/*+-]*", text.lower())
    tokens = []
    for token in raw_tokens:
        token = token.strip("'")
        if len(token) <= 1 or token in STOP_WORDS:
            continue
        tokens.append(token)
        if token.startswith("/"):
            tokens.append(token[1:])
    return tokens


def load_corpus(path: Path) -> list[CorpusEntry]:
    """Load the FAQ file and treat each question block as one data entry."""

    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Corpus file is empty: {path}")

    blocks = re.split(r"\n\s*\n+", content)
    entries = [block.strip() for block in blocks if block.strip()]

    if len(entries) == 1:
        entries = _split_loose_faq_entries(content)

    return [CorpusEntry(entry_id=index + 1, text=entry) for index, entry in enumerate(entries)]


def _split_loose_faq_entries(content: str) -> list[str]:
    """Fallback parser for FAQ files without blank lines between questions."""

    entries: list[str] = []
    current: list[str] = []
    question_start = re.compile(r"^(q(uestion)?[:.)\s-]|[-*]\s*q[:.)\s-])", re.I)

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if current and question_start.match(stripped):
            entries.append("\n".join(current).strip())
            current = [stripped]
        else:
            current.append(stripped)

    if current:
        entries.append("\n".join(current).strip())
    return entries


class BM25Retriever:
    """Small BM25 retriever implemented from scratch for this assessment."""

    def __init__(self, entries: Iterable[CorpusEntry], k1: float = 1.5, b: float = 0.75):
        self.entries = list(entries)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(entry.text) for entry in self.entries]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_length = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.term_frequencies = [self._count_terms(tokens) for tokens in self.doc_tokens]
        self.document_frequencies = self._document_frequencies()

    @staticmethod
    def _count_terms(tokens: Iterable[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        return counts

    def _document_frequencies(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for tokens in self.doc_tokens:
            for token in set(tokens):
                counts[token] = counts.get(token, 0) + 1
        return counts

    def search(self, query: str, top_k: int = 3) -> list[RetrievedEntry]:
        query_terms = tokenize(query)
        scored = [
            RetrievedEntry(entry=entry, score=self._score(query_terms, index))
            for index, entry in enumerate(self.entries)
        ]
        scored.sort(key=lambda result: result.score, reverse=True)

        positive = [result for result in scored if result.score > 0]
        return (positive or scored)[:top_k]

    def _score(self, query_terms: list[str], doc_index: int) -> float:
        if not query_terms:
            return 0.0

        score = 0.0
        doc_count = len(self.entries)
        doc_length = self.doc_lengths[doc_index]
        term_counts = self.term_frequencies[doc_index]

        for term in set(query_terms):
            frequency = term_counts.get(term, 0)
            if frequency == 0:
                continue

            doc_frequency = self.document_frequencies.get(term, 0)
            idf = math.log(1 + (doc_count - doc_frequency + 0.5) / (doc_frequency + 0.5))
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * doc_length / max(self.avg_doc_length, 1)
            )
            score += idf * (frequency * (self.k1 + 1)) / denominator

        return score


class LMStudioClient:
    """Minimal OpenAI-compatible chat client for LM Studio's local server."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str | None = None,
        api_key: str | None = None,
        timeout: int = 30,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def complete(
        self,
        *,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 500,
    ) -> str:
        model = self.model or self._first_available_model()
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = self._request_json("POST", "/chat/completions", payload)
        return data["choices"][0]["message"]["content"].strip()

    def _first_available_model(self) -> str:
        data = self._request_json("GET", "/models")
        models = data.get("data", [])
        if not models:
            raise RuntimeError("LM Studio returned no loaded models from /v1/models.")

        for model in models:
            model_id = model["id"]
            if not re.search(r"\b(embed|embedding)\b", model_id, flags=re.I):
                return model_id
        return models[0]["id"]

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
    ) -> dict[str, object]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            url=f"{self.base_url}{path}",
            data=body,
            headers=headers,
            method=method,
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"LM Studio request failed: HTTP {error.code} {error.reason}\n{detail}"
            ) from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                "Could not reach the LM Studio OpenAI-compatible API at "
                f"{self.base_url}. Start LM Studio's Local Server or set "
                "LM_STUDIO_BASE_URL to the correct /v1 endpoint."
            ) from error
        except (TimeoutError, socket.timeout) as error:
            raise RuntimeError(
                "Timed out waiting for the LM Studio OpenAI-compatible API at "
                f"{self.base_url}. Check that a chat model is loaded and responding."
            ) from error


def build_messages(query: str, retrieved: list[RetrievedEntry]) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"[Entry {result.entry.entry_id}]\n{result.entry.text}" for result in retrieved
    )
    user_prompt = f"""
    Use the FAQ context below to answer the user's question.

    FAQ context:
    {context}

    User question: {query}
    """

    return [
        {
            "role": "system",
            "content": (
                "You are a concise RAG assistant. Answer only from the provided "
                "FAQ context. If the context does not contain the answer, say that "
                "the FAQ does not provide enough information. Mention the relevant "
                "entry numbers at the end."
            ),
        },
        {"role": "user", "content": textwrap.dedent(user_prompt).strip()},
    ]


def answer_query(
    query: str,
    retriever: BM25Retriever,
    client: LMStudioClient,
    top_k: int,
    temperature: float,
    max_tokens: int,
) -> tuple[str, list[RetrievedEntry]]:
    retrieved = retriever.search(query, top_k=top_k)
    messages = build_messages(query, retrieved)
    answer = client.complete(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return answer, retrieved


def print_answer(query: str, answer: str, retrieved: list[RetrievedEntry], show_context: bool) -> None:
    print(f"\nUser: {query}")
    if show_context:
        source_list = ", ".join(
            f"Entry {result.entry.entry_id} (score {result.score:.3f})" for result in retrieved
        )
        print(f"Retrieved: {source_list}")
    print(f"Bot: {answer}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Command-line RAG chatbot backed by a local LM Studio server."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help=f"FAQ corpus path. Default: {DEFAULT_CORPUS_PATH}",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LM_STUDIO_BASE_URL", DEFAULT_BASE_URL),
        help="OpenAI-compatible base URL, including /v1.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("LM_STUDIO_MODEL"),
        help="Model id loaded in LM Studio. If omitted, the first /models result is used.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=int(os.environ.get("RAG_TOP_K", "3")),
        help="Number of retrieved FAQ entries to pass to the LLM.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.environ.get("RAG_TEMPERATURE", "0.2")),
        help="LLM sampling temperature.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=int(os.environ.get("RAG_MAX_TOKENS", "500")),
        help="Maximum response tokens.",
    )
    parser.add_argument(
        "--ask",
        help="Ask one question and exit. Without this flag, the app starts a REPL.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the three assessment questions and exit.",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Print retrieved entry ids and scores before each answer.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    entries = load_corpus(args.corpus)
    retriever = BM25Retriever(entries)
    client = LMStudioClient(
        base_url=args.base_url,
        model=args.model,
        api_key=os.environ.get("LM_STUDIO_API_KEY"),
    )

    try:
        if args.demo:
            for query in DEFAULT_PROMPTS:
                answer, retrieved = answer_query(
                    query,
                    retriever,
                    client,
                    args.top_k,
                    args.temperature,
                    args.max_tokens,
                )
                print_answer(query, answer, retrieved, args.show_context)
            return 0

        if args.ask:
            answer, retrieved = answer_query(
                args.ask,
                retriever,
                client,
                args.top_k,
                args.temperature,
                args.max_tokens,
            )
            print_answer(args.ask, answer, retrieved, args.show_context)
            return 0

        print("RAG chatbot ready. Type a question, or type 'exit' to quit.")
        while True:
            query = input("\nYou: ").strip()
            if query.lower() in {"exit", "quit", "q"}:
                print("Goodbye.")
                return 0
            if not query:
                continue
            answer, retrieved = answer_query(
                query,
                retriever,
                client,
                args.top_k,
                args.temperature,
                args.max_tokens,
            )
            print_answer(query, answer, retrieved, args.show_context)
    except (RuntimeError, FileNotFoundError, ValueError, KeyError, IndexError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
