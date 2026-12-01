"""A/B единого поиска: BM25, EmbeddingGemma, +Kasya/+Giga, +Horizon.

Запуск (из backend):
    python tools/compare_search.py --data eval/search/seed.json \
        --device cpu --json /tmp/opencode/search_ab.json

Набор синтетический. Метрики показывают инженерную регрессию/направление, но
не доказывают качество на реальных Telegram-запросах. Модели кандидатов
грузятся по одной; EmbeddingGemma остаётся общей для текста/медиа/риска.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.services import model_registry, runtime  # noqa: E402
from app.services.unified_search import search_chat  # noqa: E402


def _release(*roles: str) -> None:
    for role in roles:
        model_registry.release_role(role)
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _ndcg(relevant: dict[int, int], indexes: list[int], k: int) -> float:
    dcg = sum(
        relevant.get(index, 0) / math.log2(rank + 2)
        for rank, index in enumerate(indexes[:k])
    )
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(value / math.log2(rank + 2) for rank, value in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def _metrics(queries: list[dict], hits_by_query: dict[str, list[int]]) -> dict:
    ndcgs, recalls10, recalls50, mrrs, zero = [], [], [], [], []
    for query in queries:
        relevant = {int(key): int(value) for key, value in query["relevant"].items()}
        indexes = hits_by_query[query["id"]]
        ndcgs.append(_ndcg(relevant, indexes, 10))
        recalls10.append(
            sum(index in relevant for index in indexes[:10]) / len(relevant)
        )
        recalls50.append(
            sum(index in relevant for index in indexes[:50]) / len(relevant)
        )
        first = next(
            (rank for rank, index in enumerate(indexes, start=1) if index in relevant),
            0,
        )
        mrrs.append(1.0 / first if first else 0.0)
        zero.append(not indexes)
    return {
        "queries": len(queries),
        "nDCG@10": round(float(np.mean(ndcgs)), 4),
        "Recall@10": round(float(np.mean(recalls10)), 4),
        "Recall@50": round(float(np.mean(recalls50)), 4),
        "MRR": round(float(np.mean(mrrs)), 4),
        "zeroResultRate": round(float(np.mean(zero)), 4),
    }


def _run_arm(
    name: str,
    chat: dict,
    queries: list[dict],
    *,
    mode: str = "auto",
    text_encoder=None,
    reranker=None,
) -> dict:
    hits_by_query: dict[str, list[int]] = {}
    elapsed: list[int] = []
    diagnostics = []
    for query in queries:
        kwargs = {}
        if text_encoder is not None:
            kwargs["text_encoder"] = text_encoder
        if reranker is not None:
            kwargs["reranker"] = reranker
        result = search_chat(
            chat,
            query["query"],
            mode=mode,
            top_k=50,
            min_score=0.15,
            **kwargs,
        )
        hits_by_query[query["id"]] = [hit["messageIndex"] for hit in result["hits"]]
        elapsed.append(int(result["elapsedMs"]))
        diagnostics.append(
            {
                "queryId": query["id"],
                "semanticText": result.get("semanticText"),
                "rerank": result.get("rerank"),
                "error": result.get("error", ""),
            }
        )
    warm = elapsed[1:] or elapsed
    return {
        "metrics": _metrics(queries, hits_by_query),
        "latencyMs": {
            "coldFirstQuery": elapsed[0] if elapsed else 0,
            "warmP50": int(np.percentile(warm, 50)),
            "warmP95": int(np.percentile(warm, 95)),
        },
        "hits": hits_by_query,
        "diagnostics": diagnostics,
    }


def _paired_bootstrap(
    left: dict,
    right: dict,
    queries: list[dict],
    runs: int,
    seed: int,
) -> dict:
    """Paired bootstrap по запросам: right−left для nDCG@10 и MRR."""
    ids = [query["id"] for query in queries]
    left_ndcg, right_ndcg, left_mrr, right_mrr = [], [], [], []
    for query in queries:
        relevant = {int(key): int(value) for key, value in query["relevant"].items()}
        for arm, ndcg_values, mrr_values in (
            (left, left_ndcg, left_mrr),
            (right, right_ndcg, right_mrr),
        ):
            indexes = arm["hits"][query["id"]]
            ndcg_values.append(_ndcg(relevant, indexes, 10))
            first = next(
                (rank for rank, index in enumerate(indexes, start=1) if index in relevant),
                0,
            )
            mrr_values.append(1.0 / first if first else 0.0)
    rng = np.random.default_rng(seed)
    ndcg_deltas, mrr_deltas = [], []
    for _ in range(runs):
        selected = rng.integers(0, len(ids), len(ids))
        ndcg_deltas.append(
            float(np.mean(np.asarray(right_ndcg)[selected] - np.asarray(left_ndcg)[selected]))
        )
        mrr_deltas.append(
            float(np.mean(np.asarray(right_mrr)[selected] - np.asarray(left_mrr)[selected]))
        )
    return {
        "nDCG@10Delta": round(float(np.mean(ndcg_deltas)), 4),
        "nDCG@10DeltaCI95": [
            round(float(value), 4)
            for value in np.percentile(ndcg_deltas, [2.5, 97.5])
        ],
        "mrrDelta": round(float(np.mean(mrr_deltas)), 4),
        "mrrDeltaCI95": [
            round(float(value), 4)
            for value in np.percentile(mrr_deltas, [2.5, 97.5])
        ],
    }


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="eval/search/seed.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    path = Path(args.data)
    raw = path.read_bytes()
    data = json.loads(raw)
    corpus = data["corpus"]
    queries = data["queries"]
    chat = {
        "messages": [
            {"id": row["id"] + 1, "type": "message", "text": row["text"]}
            for row in corpus
        ]
    }
    selection = runtime.resolve_request(args.device)
    arms: dict[str, dict] = {}
    manifest = {
        "dataset": str(path),
        "datasetSha256": hashlib.sha256(raw).hexdigest(),
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "compute": runtime.describe(selection),
        "primary": {
            "model": settings.embedding_model_name,
            "revision": settings.embedding_model_revision,
        },
        "candidates": {},
        "limitations": [
            "Синтетический smoke-набор, не held-out Telegram-разметка.",
            "RRF/score не являются вероятностями.",
            "Первый запрос каждого arm отделён как cold; warm p50/p95 описательные.",
        ],
    }

    # Ambient env flags не должны превращать baseline в уже расширенный arm.
    # Явные callbacks ниже всё равно включают нужный кандидат в своём прогоне.
    with (
        runtime.compute_scope(selection),
        patch.object(settings, "search_text_enabled", False),
        patch.object(settings, "search_reranker_enabled", False),
    ):
        # Baseline без моделей.
        arms["bm25"] = _run_arm("bm25", chat, queries, mode="keywords")

        # Основная EmbeddingGemma грузится один раз и остаётся для всех arm.
        primary = model_registry.get_embedding_model()
        if primary is None:
            raise SystemExit("EmbeddingGemma недоступна; A/B остановлен")
        manifest["primary"]["rssAfterLoadMb"] = _rss_mb()
        arms["embeddinggemma"] = _run_arm("embeddinggemma", chat, queries)

        for key, model_name, revision, trust_remote in (
            (
                "kasya",
                "Quakeer444/Kasya-embed-150M",
                "5c24c9a2f9055e4696950ea118143b572e5e1bb5",
                False,
            ),
            (
                "giga",
                "ai-sage/Giga-Embeddings-instruct-480M-0826",
                "1763d603adac8057bd6482a708001b0ed2e0a903",
                True,
            ),
        ):
            try:
                with patch.object(settings, "search_text_model_name", model_name), patch.object(
                    settings, "search_text_model_revision", revision
                ), patch.object(
                    settings, "search_text_trust_remote_code", trust_remote
                ):
                    try:
                        encoder = model_registry.get_search_text_encoder()
                        if encoder is None:
                            raise RuntimeError("candidate encoder unavailable")
                        manifest["candidates"][key] = {
                            "model": model_name,
                            "revision": encoder.revision,
                            "rssAfterLoadMb": _rss_mb(),
                        }
                        arms[f"embeddinggemma+{key}"] = _run_arm(
                            f"embeddinggemma+{key}",
                            chat,
                            queries,
                            text_encoder=encoder,
                        )
                    finally:
                        # Release пока patch ещё активен: иначе variant key
                        # вернётся к default Kasya и Giga останется в памяти.
                        _release("search_text")
            except Exception as exc:
                manifest["candidates"][key] = {
                    "model": model_name,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                arms[f"embeddinggemma+{key}"] = {"error": type(exc).__name__}

        try:
            reranker = model_registry.get_search_reranker()
            if reranker is None:
                raise RuntimeError("Horizon unavailable")
            manifest["candidates"]["horizon"] = {
                "model": reranker.model_name,
                "revision": reranker.revision,
                "rssAfterLoadMb": _rss_mb(),
            }
            arms["embeddinggemma+horizon"] = _run_arm(
                "embeddinggemma+horizon",
                chat,
                queries,
                reranker=reranker,
            )
            _release("search_reranker")
        except Exception as exc:
            manifest["candidates"]["horizon"] = {
                "model": settings.search_reranker_model_name,
                "error": f"{type(exc).__name__}: {exc}",
            }
            arms["embeddinggemma+horizon"] = {"error": type(exc).__name__}
            _release("search_reranker")
        _release("embedding", "risk_embed")

    baseline = arms["embeddinggemma"]
    paired = {
        name: _paired_bootstrap(
            baseline, arm, queries, args.bootstrap, args.seed
        )
        for name, arm in arms.items()
        if name.startswith("embeddinggemma+") and "error" not in arm
    }
    payload = {
        **manifest,
        "arms": arms,
        "pairedCandidateMinusBaseline": paired,
        "conclusion": "Только направление A/B на синтетике; замены модели не approved.",
    }
    if args.json:
        output = Path(args.json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Dataset: {path} (queries={len(queries)}, corpus={len(corpus)})")
    print("arm                         nDCG@10 Recall@10 Recall@50    MRR zero%  p50/p95 ms")
    for name, arm in arms.items():
        if "error" in arm:
            print(f"{name:27s} ERROR {arm['error']}")
            continue
        metrics = arm["metrics"]
        latency = arm["latencyMs"]
        print(
            f"{name:27s} {metrics['nDCG@10']:8.4f} {metrics['Recall@10']:9.4f} "
            f"{metrics['Recall@50']:9.4f} {metrics['MRR']:7.4f} "
            f"{metrics['zeroResultRate'] * 100:5.1f} {latency['warmP50']:5d}/{latency['warmP95']:<5d}"
        )
    for name, delta in paired.items():
        print(
            f"{name:27s} nDCG delta={delta['nDCG@10Delta']:+.4f} "
            f"CI95={delta['nDCG@10DeltaCI95']}"
        )
    if args.json:
        print(f"JSON: {args.json}")


if __name__ == "__main__":
    main()
