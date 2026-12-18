
import re
import json
import numpy as np
import pandas as pd
import chromadb

from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


class FinancialRetriever:

    def __init__(self):

        self.chunks_df = pd.read_parquet(
            PROCESSED_DIR / "financial_chunks.parquet"
        )

        self.chunk_lookup = self.chunks_df.set_index(
            "chunk_id"
        )

        with open(
            MODELS_DIR / "embedding_config.json",
            "r"
        ) as file:

            self.config = json.load(file)

        self.chroma_client = chromadb.PersistentClient(
            path=str(MODELS_DIR / "chroma_db")
        )

        self.collection = self.chroma_client.get_collection(
            name="finvariety_financial_documents",
            embedding_function=None
        )

        assert self.collection.count() == len(self.chunks_df)

        self.embedding_model = SentenceTransformer(
            self.config["model_name"],
            device="cpu"
        )

        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            device="cpu",
            max_length=512
        )

        self.query_instruction = (
            "Represent this sentence for searching relevant passages: "
        )

        tokenized_corpus = [
            self.tokenize(text)
            for text in self.chunks_df["chunk_text"]
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

    @staticmethod
    def tokenize(text):

        return re.findall(
            r"[a-z0-9]+(?:[.,][0-9]+)*",
            text.casefold()
        )

    def bm25_search(self, question, top_k=60):

        scores = self.bm25.get_scores(
            self.tokenize(question)
        )

        indices = np.argsort(
            -scores,
            kind="stable"
        )

        indices = indices[
            scores[indices] > 0
        ][:top_k]

        return self.chunks_df.iloc[indices][
            "chunk_id"
        ].tolist()

    def semantic_search(self, question, top_k=30):

        query_embedding = self.embedding_model.encode(
            self.query_instruction + question,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count())
        )

        return results["ids"][0]

    def retrieve(self, question, top_k=5):

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        bm25_ids = self.bm25_search(
            question,
            top_k=60
        )

        semantic_ids = self.semantic_search(
            question,
            top_k=30
        )

        candidate_ids = list(
            dict.fromkeys(bm25_ids + semantic_ids)
        )

        candidates = self.chunk_lookup.loc[
            candidate_ids
        ].reset_index()

        pairs = [
            [question, text]
            for text in candidates["chunk_text"]
        ]

        candidates["reranker_score"] = (
            self.reranker.predict(
                pairs,
                batch_size=8,
                show_progress_bar=False
            )
        )

        results = (
            candidates
            .sort_values(
                "reranker_score",
                ascending=False
            )
            .drop_duplicates(subset=["context_id"])
            .head(top_k)
            .reset_index(drop=True)
        )

        results["rank"] = range(
            1, len(results) + 1
        )

        return results


    # Phase 15C: optional evidence expansion. The original retrieve()
    # is unchanged, so the original retrieval benchmark remains comparable.
    COMPANY_ALIASES = {
        "Apple": r"\b(?:apple(?:\s+inc\.?)?|aapl)\b",
        "Microsoft": r"\b(?:microsoft|msft)\b",
        "Alphabet": r"\b(?:alphabet|google|googl|goog)\b",
        "Verizon": r"\b(?:verizon|vz)\b",
        "Lyft": r"\blyft\b",
        "Goldman Sachs": r"\bgoldman\s+sachs\b",
        "BlackRock": r"\bblackrock\b",
        "UBS": r"\bubs\b",
    }

    @classmethod
    def named_companies(cls, question):
        matches = []
        for company, pattern in cls.COMPANY_ALIASES.items():
            match = re.search(pattern, question, flags=re.IGNORECASE)
            if match:
                matches.append((match.start(), company))
        return [company for _, company in sorted(matches)]

    def _evidence_anchors(self, question, top_k):
        companies = self.named_companies(question)
        if not 2 <= len(companies) <= min(3, top_k):
            return self.retrieve(question, top_k=top_k)

        # Heuristic query decomposition, not verified company filtering.
        # Retrieve independently for each named company, then interleave.
        ranked = [self.retrieve(
            f"{company}. {question} Focus on {company}'s disclosures.",
            top_k=top_k
        ) for company in companies]
        selected = []
        seen = set()
        for rank in range(top_k):
            for result in ranked:
                if rank >= len(result):
                    continue
                row = result.iloc[rank].to_dict()
                if row["context_id"] in seen:
                    continue
                selected.append(row)
                seen.add(row["context_id"])
                if len(selected) == top_k:
                    return pd.DataFrame(selected)
        return pd.DataFrame(selected, columns=ranked[0].columns)

    def retrieve_expanded(self, question, top_k=5):
        """Return up to three original chunks per selected parent context.

        Each source remains a verbatim indexed chunk with its own ID.
        Neighbors are scored separately; only anchor ranking determines
        parent selection. No additional documents are loaded from disk.
        """
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        anchors = self._evidence_anchors(question, top_k)
        rows = []
        seen = set()
        # Work only with the active corpus (including copied eval retrievers).
        groups = self.chunks_df.groupby("context_id", sort=False)
        for parent_rank, anchor in enumerate(anchors.to_dict("records"), 1):
            parent = groups.get_group(anchor["context_id"])
            order_column = next((col for col in (
                "start_char", "chunk_number", "chunk_index", "chunk_order"
            ) if col in parent.columns and parent[col].notna().all()), None)
            if order_column:
                parent = parent.sort_values(order_column, kind="stable")
            parent = parent.reset_index(drop=True)
            positions = parent.index[parent["chunk_id"].eq(anchor["chunk_id"])].tolist()
            if not positions:
                raise ValueError("Anchor not present in active corpus")
            pos = positions[0]
            # Short parents: all chunks. Long parents: anchor plus immediate neighbors.
            indices = [pos]
            if len(parent) <= 3:
                indices.extend(i for i in range(len(parent)) if i != pos)
            else:
                indices.extend(i for i in (pos - 1, pos + 1) if 0 <= i < len(parent))
            for i in indices:
                row = parent.iloc[i].to_dict()
                if row["chunk_id"] in seen:
                    continue
                seen.add(row["chunk_id"])
                row["parent_rank"] = parent_rank
                row["evidence_role"] = "anchor" if i == pos else "neighbor"
                row["anchor_chunk_id"] = anchor["chunk_id"]
                row["reranker_score"] = float(anchor["reranker_score"]) if i == pos else 0.0
                rows.append(row)
        if not rows:
            return anchors
        # Score all chunks against the original question, so scores do not
        # mix the company-focused query scores with the neighbor scores.
        scores = self.reranker.predict(
            [[question, row["chunk_text"]] for row in rows],
            batch_size=8, show_progress_bar=False
        )
        for rank, (row, score) in enumerate(zip(rows, scores), 1):
            row["rank"] = rank
            row["reranker_score"] = float(score)
        return pd.DataFrame(rows)
