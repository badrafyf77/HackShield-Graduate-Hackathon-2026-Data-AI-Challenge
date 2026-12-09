"""Section-aware indexing and retrieval of policy evidence."""

from collections.abc import Callable, Sequence
from pathlib import Path

from markdown_it import MarkdownIt
from rank_bm25 import BM25Plus

from vericlaim.schemas import Evidence

Embed = Callable[[list[str]], Sequence[Sequence[float]]]
Rerank = Callable[[str, list[str]], Sequence[float]]


def read_clauses(path: Path, root: Path) -> dict[str, Evidence]:
    source_ref = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tokens = MarkdownIt().parse(text)
    headings = [
        (token.map, tokens[index + 1].content)
        for index, token in enumerate(tokens)
        if token.type == "heading_open" and token.tag in {"h1", "h2"} and token.map
    ]
    clauses: dict[str, Evidence] = {}
    for index, ((_, body_start), heading) in enumerate(headings):
        if not heading.startswith("Clause C-"):
            continue
        clause_id, _, title = heading.removeprefix("Clause ").partition(" - ")
        number = clause_id.removeprefix("C-")
        if not number.isascii() or not number.isdigit():
            continue
        if clause_id in clauses:
            raise ValueError("Duplicate clause ID in the contract.")
        end = headings[index + 1][0][0] if index + 1 < len(headings) else len(lines)
        body = "\n".join(lines[body_start:end]).strip()
        if body:
            clauses[clause_id] = Evidence(
                evidence_id=f"ev-contract-{clause_id.lower()}", source_type="contract", confidence=1,
                claim=body, source_ref=f"{source_ref}#{clause_id}", attributes={"clause_id": clause_id, "title": title},
            )
    return clauses


def _words(text: str) -> list[str]:
    return "".join(character if character.isalnum() else " " for character in text.casefold()).split()


class ClauseIndex:
    def __init__(self, clauses: dict[str, Evidence], *, embed: Embed | None = None, rerank: Rerank | None = None):
        self.clauses = clauses
        self.ids = list(clauses)
        self.texts = [f"{item.attributes.get('title', '')}\n{item.claim}" for item in clauses.values()]
        self.lexical = BM25Plus([_words(text) for text in self.texts]) if self.texts else None
        self.embed = embed
        self.rerank = rerank
        self.vectors = embed(self.texts) if embed and self.texts else ()

    def retrieve(self, query: str, required: list[str], *, limit: int = 3) -> list[Evidence]:
        if self.lexical is None:
            return []
        scores = self.lexical.get_scores(_words(query))
        indices = sorted(range(len(self.ids)), key=lambda index: (-scores[index], self.ids[index]))
        if self.embed:
            query_vector, = self.embed([query])
            semantic = sorted(indices, key=lambda index: -sum(
                a * b for a, b in zip(query_vector, self.vectors[index], strict=True)
            ))
            lexical_ranks = {index: rank for rank, index in enumerate(indices, start=1)}
            semantic_ranks = {index: rank for rank, index in enumerate(semantic, start=1)}
            indices = sorted(indices, key=lambda index: -(1 / (60 + lexical_ranks[index]) + 1 / (60 + semantic_ranks[index])))
        if self.rerank:
            candidates = indices[:max(limit * 2, 1)]
            scores = self.rerank(query, [self.texts[index] for index in candidates])
            indices = [index for index, _ in sorted(zip(candidates, scores, strict=True), key=lambda item: -item[1])]
        ids = dict.fromkeys([*required, *(self.ids[index] for index in indices[:limit])])
        return [self.clauses[clause_id] for clause_id in ids if clause_id in self.clauses]
