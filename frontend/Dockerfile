# frontend/Dockerfile

# Этап 1: Сборка проекта
#
# Node 24 LTS ("Jod"). Релиз 24.22.1 (2026-10-21) — security-выпуск:
#   * CVE-2026-106069 / CVE-2026-106072 — TLS: обход проверки имени хоста
#     для неканонических IPv4 и DNS SAN, разрешающих подмену IP-эндпоинта;
#   * CVE-2026-111497 — Brotli-декодер: выход за границы буфера (RCE);
#   * CVE-2026-105482 — dns.resolve: обрезка имени с NUL-символом;
#   * корневые сертификаты обновлены до NSS 3.131.1 (NSS убрал
#     скомпрометированный корень eMudhra, см. https://emudhra.we-have-a-problem.com/).
# node:20-alpine больше не используется: ветка 20 EOL и security-патчей
# не получает — там остаются все перечисленные CVE.
FROM node:24.22.1-alpine AS build

# ca-certificates 20261020-r0 — убирает из системного хранилища
# emSign ECC Root CA - G3 и Comodo AAA Services root (перекрёстно
# подписанные корни скомпрометированного eMudhra). Alpine 3.24 в базовом
# образе отстаёт (20260909-r0), поэтому обновляем явно.
RUN apk update && \
    apk upgrade --no-cache ca-certificates && \
    ! grep -q 'emSign_ECC_Root_CA_-_G3\|Comodo_AAA_Services_root' /etc/ca-certificates.conf

WORKDIR /app
COPY package*.json ./
# npm ci — установка строго по package-lock.json (воспроизводимо),
# в отличие от npm install, который молча двигает версии транзитивных пакетов.
RUN npm ci

COPY . .
RUN npm run build

# Этап 2: Раздача статики через Nginx
FROM nginx:alpine

# Тот же обновлённый CA-bundle (20261020-r0): nginx/openssl не должны
# доверять скомпрометированным корням eMudhra.
RUN apk update && \
    apk upgrade --no-cache ca-certificates && \
    ! grep -q 'emSign_ECC_Root_CA_-_G3\|Comodo_AAA_Services_root' /etc/ca-certificates.conf

# nginx.conf: проксирует API на контейнер backend + SPA-fallback.
# Дефолтный конфиг не знает ни про бэкенд, ни про роутинг SPA.
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Копируем собранные файлы из папки dist (Vite собирает туда) в папку nginx
COPY --from=build /app/dist /usr/share/nginx/html

# Открываем 80 порт
EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
