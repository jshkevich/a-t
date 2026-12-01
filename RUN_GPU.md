# Запуск на Ubuntu с GPU

Проверено для Ubuntu 22.04/24.04. Нужны NVIDIA-драйвер, Docker Engine с
плагином compose и NVIDIA Container Toolkit.

## 1. Драйвер

```bash
ubuntu-drivers devices
sudo ubuntu-drivers autoinstall      # или: sudo apt install nvidia-driver-550
sudo reboot
nvidia-smi                            # должна показаться карта
```

## 2. Docker

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2 unzip
sudo usermod -aG docker $USER         # перелогиниться, чтобы работало без sudo
docker compose version
```

## 3. NVIDIA Container Toolkit

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Проверка, что контейнер видит GPU:

```bash
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi
```

## 4. Распаковка и запуск

```bash
mkdir -p ~/apps && cd ~/apps
unzip a-t-run.zip
cd a-t

docker compose -f docker-compose.yml -f docker-compose.gpu.yml build backend
docker compose build frontend
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

Первый старт скачивает веса (EmbeddingGemma 2, GLiNER, Laya) и ставит
`sentence-transformers==6.1.0` / `transformers==5.22.2` — это требование
`embeddinggemma-2`; на старых версиях падает
`ModuleNotFoundError: sentence_transformers.base`. Занимает 5–15 минут.
Интерфейс: http://localhost:3000

## 5. Проверка режима

```bash
curl http://localhost:8000/models/status
```

Ожидается:

```json
"compute": {
  "mode": "cuda",
  "device": "cuda",
  "dtype": "float32",
  "scanAll": false,
  "embeddingTextOnly": true,
  "mediaEmbeddings": false
}
```

Если `mode: cpu` — контейнер не видит GPU: проверьте пункты 1 и 3
(`nvidia-ctk ...`, перезапуск docker, перелогин после `usermod`).

## 6. Quality-режим (максимум качества, скорость не важна)

Обычный профиль считает риск по кандидатам словаря и только GLiNER. Quality
включает LLM-адъюдикатор Qwen3.5-2B и семантический шортлист кандидатов,
а модели загружает по очереди: GLiNER → выгрузка → LLM → выгрузка, поэтому
пик VRAM — `max(GLiNER, LLM)`, а не сумма.

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml \
               -f docker-compose.quality.yml up -d --build
```

Проверка и подробности — `RUN_QUALITY.md`. На CPU тот же режим работает, но
2B считает ~70–90 с на сообщение: это допустимо, если скорость не важна.

## 7. Медиа в поиске

EmbeddingGemma 2 ищет фото, видео и аудио по содержимому. После выбора папки
экспорта браузер **автоматически** отправляет выбранные файлы во временную
сессию, и один и тот же запрос находит, например, машину на фото или лай собаки
в голосовом. Отдельное нажатие не требуется. Без файлов (или без
`EXPORT_MEDIA_DIR`) работает поиск по подписи, имени файла, типу и дате.

Поиск по цвету работает для фото и видео без embedding-модели: «красный»,
«синяя машина», «зелёное видео» отбирают файлы по доминирующей палитре.
Аудио и документы цветовой слой не индексирует.

Текстовый бэкбон грузится сразу; vision/audio добавляются лениво.
`MEDIA_ENCODER_DEVICE=auto` использует GPU, если свободной VRAM достаточно,
иначе CPU; `cpu|cuda` фиксирует устройство. Следите за свободной памятью рядом
с GLiNER/LLM. Видео семплируется до 32 кадров, аудио — до 12 окон по 10 с.
`media.embeddings=false` без файлов — честный статус, а не ошибка.

## 8. Если драйвер старее CUDA 12.6

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 \
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build backend
```

## 9. Логи и остановка

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs -f backend
docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
```

## 10. После первого запуска

Пороги подобраны на публичной выборке и пересчитаны под текстовый
EmbeddingGemma 2. Перепроверить на своей машине:

```bash
docker compose exec -T backend python tools/risk_embed_probe.py --calibrate
docker compose exec -T backend python tools/risk_cascade_eval.py
docker compose exec -T backend python tools/eval_risk_public.py --help
docker compose exec -T backend python tools/eval_risk_llm.py --help
```

## Состав архива

- `backend/` — код FastAPI, тесты, инструменты замеров, `requirements.txt`
- `frontend/` — React/Vite (зависимости ставятся при сборке)
- `docker-compose.yml` — обычный запуск (CPU)
- `docker-compose.gpu.yml` — GPU: torch cu126, `COMPUTE_MODE=cuda`, проброс устройств
- `docker-compose.quality.yml` — quality-режим: LLM-адъюдикатор, sequential VRAM
- `README.md`, `AGENTS.md` — архитектура, инварианты, ограничения
- `RUN_CPU.md` — запуск без видеокарты
- `RUN_QUALITY.md` — quality-режим и замеры

Не входит (создаётся само): `.venv`, `node_modules`, `dist`, кэш весов,
экспорты Telegram.
