"""Аудит текущих сигналов возраста и интересов."""

import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")

from app.config import settings
from app.services import demographics as D
from app.services import interests_free as F

lines = []
lines.append("ВОЗРАСТ — сигналы:")
lines.append("  числовых регулярок : 2 (_AGE_NUM_RE, _AGE_LITERAL_RE)")
kw = sum(len(p.split("|")) for _l, p, _c in D._AGE_STAGE_MARKERS)
lines.append(f"  этапных маркеров   : {len(D._AGE_STAGE_MARKERS)} групп, ключевых слов: {kw}")
lines.append(f"  категорий          : {len(D.AGE_BANDS)}")
lines.append("  моделей не используется: 0")

lines.append("ИНТЕРЕСЫ — параметры:")
lines.append(f"  MIN_CLUSTER_SIZE={F.MIN_CLUSTER_SIZE} MIN_COHESION={F.MIN_COHESION}")
lines.append(f"  LABEL_TERMS={F.LABEL_TERMS} MAX_INTERESTS={F.MAX_INTERESTS}")
lines.append(f"  кластеров          : {settings.interests_cluster_count} (фиксировано)")
lines.append(f"  выборка сообщений  : {settings.interests_cluster_sample}")
lines.append(f"  эмбеддинги        : {settings.embedding_model_name}")
lines.append("  алгоритм          : KMeans, число кластеров подбирается эвристикой")

print("\n".join(lines))
