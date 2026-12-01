# backend/Dockerfile

# Используем официальный образ Python
FROM python:3.11-slim

# ca-certificates: обновляем до актуального из репозитория Debian.
# Актуальный пакет (20250419+deb13u1) выкидывает из системного хранилища
# emSign ECC Root CA - G3 и Comodo AAA Services root — перекрёстно
# подписанные корни скомпрометированного eMudhra
# (https://emudhra.we-have-a-problem.com/). Без этого контейнер продолжит
# доверять цепочке, через которую можно подделать TLS-сертификат.
# Проверка в конце слоя: если в базе снова появится скомпрометированный
# корень — сборка упадёт, а не молча поедет с дырой.
# fonts-dejavu-core: TTF с кириллицей для PDF-экспорта (reportlab без
# встроенного шрифта рисует вместо русских букв пустые прямоугольники).
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates fonts-dejavu-core ffmpeg && \
    rm -rf /var/lib/apt/lists/* && \
    ! grep -q 'emSign_ECC_Root_CA_-_G3\|Comodo_AAA_Services_root' /etc/ca-certificates.conf

# Устанавливаем рабочую директорию внутри контейнера
WORKDIR /app

# Сеть до files.pythonhosted.org рвётся на больших колёсах (torch ~174 МБ).
# Дефолтный таймаут pip — 15 с, из-за него сборка падала на ReadTimeoutError.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=10

# Копируем файл зависимостей и устанавливаем их
COPY requirements.txt .
# ВАЖНО: сначала ставим CPU-only torch с PyTorch-индекса.
# Дефолтный torch с PyPI тащит CUDA-библиотеки nvidia-* (~2.5 ГБ+),
# которые на CPU-сервере мёртвый груз: именно они раздували образ
# до ~10 ГБ и давали 8-минутный export слоёв.
# Ставим torch ОТДЕЛЬНЫМ шагом до requirements, чтобы pip увидел
# "torch уже есть" и не переставил CUDA-сборку как зависимость
# sentence_transformers / accelerate.
# Отдельный слой нужен ещё и по скорости: правка requirements.txt больше
# не перекачивает torch (174 МБ) — пересобирается только следующий слой.
#
# Два режима сборки:
#   CPU (по умолчанию): TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
#   GPU:                TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
# Для GPU удобнее `docker compose -f docker-compose.yml -f docker-compose.gpu.yml build`.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --upgrade pip && \
    pip install --no-cache-dir torch --index-url ${TORCH_INDEX_URL}

# pip обновляется до свежего (26.2.2) — в старых версиях были CVE.
RUN pip install --no-cache-dir -r requirements.txt

# Опция quality-режима: 4-битные веса LLM (RISK_LLM_QUANT=nf4).
# На GPU с 6 ГБ bf16-модель 2B не влезает, когда свободной видеопамяти
# недостаточно, и загрузчик честно откатывается на CPU (минуты
# на профиль). NF4 даёт пик ~2.4 ГБ при тех же вердиктах (замер
# 2026-11-11), поэтому quality-сборка ставит пакет, а базовая — нет.
ARG INSTALL_BITSANDBYTES=0
RUN if [ "$INSTALL_BITSANDBYTES" = "1" ]; then \
      pip install --no-cache-dir bitsandbytes==0.50.2; \
    fi

# Русская spaCy-модель для NER-подтверждения локации (~50 МБ).
# Версия зафиксирована явно: `spacy download ru_core_news_md` тянул mutable main.
# Отдельный слой ПОСЛЕ requirements: не инвалидируется правками кода.
# Без неё location.py молча работает только по газетиру (graceful None).
RUN pip install --no-cache-dir \
      https://github.com/explosion/spacy-models/releases/download/ru_core_news_md-3.8.0/ru_core_news_md-3.8.0-py3-none-any.whl

# Копируем весь остальной код бэкенда
COPY . .

# Открываем порт (предположим, у тебя FastAPI работает на 8000)
EXPOSE 8000

# Команда для запуска сервера: app/main.py -> app.main:app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
