import { formatHttpError, formatNetworkError, isNetworkFailure } from '../utils/errorText.js';

// Тот же origin, что и у страницы: nginx контейнера фронта проксирует API
// на backend (frontend/nginx.conf). Прежний дефолт 'http://localhost:8000'
// вшивался в бандл и на любом хосте, кроме localhost посетителя, ломал API.
// Переопределить на другой бэкенд — VITE_API_URL при сборке.
const API_URL = import.meta.env.VITE_API_URL ?? '';
const LINK_PREVIEW_CACHE = new Map();
const LINK_PREVIEW_CACHE_LIMIT = 100;

async function apiFetch(path, options, fallbackDetail) {
  try {
    return await fetch(`${API_URL}${path}`, options);
  } catch (error) {
    if (error?.name === 'AbortError') throw error;
    if (isNetworkFailure(error)) throw new Error(formatNetworkError(API_URL, fallbackDetail));
    throw error;
  }
}

export async function analyzeProfile(username, messages) {
  const fallbackDetail = 'Не удалось выполнить анализ профиля';
  const response = await apiFetch('/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, messages }),
  }, fallbackDetail);

  if (!response.ok) {
    throw await readError(response, fallbackDetail);
  }

  return response.json();
}

export async function semanticSearch(messages, query, topK = 5, minScore = 0.15) {
  const fallbackDetail = 'Не удалось выполнить семантический поиск';
  const response = await apiFetch('/semantic-search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages, query, topK, minScore }),
  }, fallbackDetail);

  if (!response.ok) {
    throw await readError(response, fallbackDetail);
  }

  return response.json();
}

export async function telegramAnalyze(chat, userId, username, chatIndex = null, useCache = true, computeMode = 'auto', scope = 'user') {
  const fallbackDetail = 'Не удалось запустить анализ';
  const response = await apiFetch('/telegram/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ chat, userId, username, chatIndex, useCache, computeMode, scope }),
  }, fallbackDetail);

  if (!response.ok) {
    throw await readError(response, fallbackDetail);
  }

  return response.json();
}

// Анализ как фоновая задача: сервер считает профиль, а мы опрашиваем стадию
// и процент. Один длинный POST не даёт понять, идёт расчёт или всё встало,
// поэтому здесь два коротких запроса вместо одного многоминутного.
const JOB_POLL_INTERVAL_MS = 700;

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Прервано', 'AbortError'));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener?.('abort', onAbort);
      resolve();
    }, ms);
    function onAbort() {
      clearTimeout(timer);
      reject(new DOMException('Прервано', 'AbortError'));
    }
    signal?.addEventListener?.('abort', onAbort, { once: true });
  });
}

async function readError(response, fallbackDetail) {
  let detail = '';
  try {
    const body = await response.json();
    detail = body?.detail ?? body?.error ?? body?.message ?? '';
  } catch {
    // Прокси (502/503/504) или nginx могут вернуть HTML/пустой ответ — статус
    // всё равно даёт точную причину «бэкенд недоступен».
  }
  const error = new Error(formatHttpError(response.status, detail, fallbackDetail));
  error.status = response.status;
  return error;
}

/**
 * Запустить анализ фоном и дождаться результата.
 *
 * onProgress({ status, stageLabel, progress, elapsedMs }) вызывается на каждом
 * опросе — по нему UI рисует полосу, стадию и таймер. Отмена — через signal.
 * Готовая задача возвращает `{ profile, document, documentError }`: DOCX уже
 * сформирован backend и не требует отдельного запроса с Telegram JSON.
 */
export async function telegramAnalyzeWithProgress(
  chat,
  userId,
  username,
  chatIndex = null,
  useCache = true,
  { onProgress = null, signal = null, computeMode = 'auto', scope = 'user' } = {},
) {
  const startResponse = await apiFetch('/telegram/analyze-job', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ chat, userId, username, chatIndex, useCache, computeMode, scope }),
    signal,
  }, 'Не удалось запустить расчёт профиля');
  if (!startResponse.ok) {
    throw await readError(startResponse, 'Не удалось запустить расчёт профиля');
  }
  const started = await startResponse.json();
  const jobId = started?.jobId;
  if (!jobId) {
    throw new Error('Ошибка запуска расчёта: сервер не вернул идентификатор задачи');
  }
  onProgress?.({ status: 'starting', stageLabel: 'Запускаем расчёт...', progress: 0, elapsedMs: 0 });

  // Пока ждём, отдаём управление браузеру: так React успевает отрисовать
  // экран загрузки до первого опроса.
  for (;;) {
    await sleep(JOB_POLL_INTERVAL_MS, signal);
    const response = await apiFetch(
      `/telegram/analyze-job/${jobId}`,
      { signal },
      'Не удалось получить состояние анализа',
    );
    if (!response.ok) {
      throw await readError(response, 'Не удалось получить состояние анализа');
    }
    const job = await response.json();
    onProgress?.({
      status: job.status,
      stageLabel: job.stageLabel,
      stage: job.stage,
      progress: Number(job.progress) || 0,
      elapsedMs: Number(job.elapsedMs) || 0,
    });
    if (job.status === 'done' && job.profile) {
      return {
        profile: job.profile,
        document: job.document || null,
        documentError: job.documentError || '',
      };
    }
    if (job.status === 'error') {
      throw new Error(job.error || 'Ошибка расчёта профиля: сервер не вернул описание ошибки');
    }
  }
}


export async function telegramCacheStatus(chat, userId, username = null, chatIndex = null, computeMode = 'auto', scope = 'user') {
  return postJson(
    '/telegram/cache-status',
    { chat, userId, username, chatIndex, computeMode, scope },
    'Не удалось проверить сохранённые результаты',
  );
}

async function telegramReportFile(format, profile, { signal = null } = {}) {
  const fallbackDetail = `Не удалось сформировать отчёт ${String(format).toUpperCase()}`;
  const response = await apiFetch(`/telegram/report.${format}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    // Экспорт получает уже рассчитанный профиль. Telegram JSON и модели здесь
    // не участвуют: файл не может «уехать» в другой анализ и не ждёт кэш.
    body: JSON.stringify({ profile }),
    signal,
  }, fallbackDetail);

  if (!response.ok) {
    throw await readError(response, fallbackDetail);
  }

  return response.blob();
}

/** Base64-документ из завершённой задачи анализа → Blob для истории и preview. */
export function jobDocumentBlob(document) {
  if (!document?.base64 || document.format !== 'docx') return null;
  try {
    const binary = atob(document.base64);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
    if (!bytes.length) return null;
    return new Blob([bytes], {
      type: document.mimeType || 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    });
  } catch {
    return null;
  }
}

/** DOCX для уже рассчитанного профиля: без повторного анализа и без rawChat. */
export async function telegramReportDocx(profile, { signal = null } = {}) {
  const blob = await telegramReportFile('docx', profile, { signal });
  if (Object.prototype.toString.call(blob) !== '[object Blob]' || blob.size === 0) {
    throw new Error('Сервер вернул пустой DOCX-файл');
  }
  return blob;
}

/** PDF — дополнительный экспорт того же document model, что и показываемый DOCX. */
export async function telegramReportPdf(profile, { signal = null } = {}) {
  const blob = await telegramReportFile('pdf', profile, { signal });
  if (Object.prototype.toString.call(blob) !== '[object Blob]' || blob.size === 0) {
    throw new Error('Сервер вернул пустой PDF-файл');
  }
  return blob;
}

export async function telegramChats(chat) {
  const fallbackDetail = 'Не удалось прочитать список чатов Telegram';
  const response = await apiFetch('/telegram/chats', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(chat?.messages || chat?.chats ? chat : { messages: [] }),
  }, fallbackDetail);

  if (!response.ok) {
    throw await readError(response, fallbackDetail);
  }

  return response.json();
}

export async function telegramParticipants(chat, chatIndex = null) {
  const fallbackDetail = 'Не удалось прочитать список участников чата';
  const payload = chat?.messages || chat?.chats ? { ...chat, chatIndex } : { messages: [], chatIndex };
  const response = await apiFetch('/telegram/participants', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }, fallbackDetail);

  if (!response.ok) {
    throw await readError(response, fallbackDetail);
  }

  return response.json();
}

export function downloadFile(filename, blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export async function telegramSemanticSearch(chat, query, topUsers = 5, perUserK = 2, minScore = 0.15, computeMode = 'auto') {
  const fallbackDetail = 'Не удалось выполнить семантический поиск по участникам';
  const response = await apiFetch('/telegram/semantic-search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ chat, query, topUsers, perUserK, minScore, computeMode }),
  }, fallbackDetail);

  if (!response.ok) {
    throw await readError(response, fallbackDetail);
  }

  return response.json();
}

export function getApiBaseUrl() {
  return API_URL;
}

export async function getModelsStatus() {
  const fallbackDetail = 'Не удалось получить состояние backend (/models/status)';
  const response = await apiFetch('/models/status', {}, fallbackDetail);
  if (!response.ok) throw await readError(response, fallbackDetail);
  return response.json();
}

export async function telegramMediaCapabilities() {
  const fallbackDetail = 'Не удалось проверить поддержку поиска по медиа';
  const response = await apiFetch('/telegram/media-capabilities', {}, fallbackDetail);
  if (!response.ok) throw await readError(response, fallbackDetail);
  return response.json();
}

export async function telegramMediaIndex(entries, { signal } = {}) {
  const fallbackDetail = 'Не удалось подготовить медиа для поиска';
  const form = new FormData();
  form.append('manifest', JSON.stringify(entries.map(({ sourcePath, path, kind }) => ({ sourcePath, path, kind }))));
  entries.forEach((entry, index) => form.append('files', entry.file, entry.file.name || `media-${index}`));
  const response = await apiFetch('/telegram/media-index', { method: 'POST', body: form, signal }, fallbackDetail);
  if (!response.ok) throw await readError(response, fallbackDetail);
  return response.json();
}

export async function telegramDeleteMediaIndex(sessionId) {
  if (!sessionId) return { deleted: false };
  const fallbackDetail = 'Не удалось удалить временную медиа-сессию';
  const response = await apiFetch(`/telegram/media-index/${encodeURIComponent(sessionId)}`, { method: 'DELETE' }, fallbackDetail);
  if (!response.ok) throw await readError(response, fallbackDetail);
  return response.json();
}

/**
 * Единый поиск: ключевые слова + смысл + медиа + цвет одним запросом.
 * mode: auto | keywords | semantic | media.
 */
export async function telegramSearch(chat, query, options = {}) {
  const { mode = 'auto', topK = 20, minScore = 0.15, chatIndex = null, computeMode = 'auto', mediaSessionId = null, signal = null } = options;
  return postJson(
    '/telegram/search',
    { chat, query, mode, topK, minScore, chatIndex, computeMode, mediaSessionId },
    'Не удалось выполнить поиск',
    signal,
  );
}

async function postJson(path, payload, fallbackDetail, signal = null) {
  const response = await apiFetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  }, fallbackDetail);

  if (!response.ok) {
    throw await readError(response, fallbackDetail);
  }

  return response.json();
}

export async function telegramLinkPreview(url, { force = false } = {}) {
  if (!force && LINK_PREVIEW_CACHE.has(url)) {
    const cached = LINK_PREVIEW_CACHE.get(url);
    LINK_PREVIEW_CACHE.delete(url);
    LINK_PREVIEW_CACHE.set(url, cached);
    return cached;
  }
  const request = postJson('/telegram/link-preview', { url }, 'Не удалось загрузить предпросмотр ссылки');
  LINK_PREVIEW_CACHE.set(url, request);
  while (LINK_PREVIEW_CACHE.size > LINK_PREVIEW_CACHE_LIMIT) {
    LINK_PREVIEW_CACHE.delete(LINK_PREVIEW_CACHE.keys().next().value);
  }
  try {
    return await request;
  } catch (error) {
    if (LINK_PREVIEW_CACHE.get(url) === request) LINK_PREVIEW_CACHE.delete(url);
    throw error;
  }
}

export async function telegramCustomQuery(chat, userId, { question = null, tag = null, criteria = null, scoreLevels = null } = {}, chatIndex = null) {
  return postJson('/telegram/custom-query', { chat, userId, question, tag, criteria, score_levels: scoreLevels, chatIndex }, 'Ошибка custom-запроса');
}

/**
 * Единый запрос: поиск по переписке или вопрос профайлу.
 * force: auto | search | question. Намерение сервер определяет сам и
 * возвращает в intent/reason.
 */
export async function telegramQuery(chat, userId, options = {}) {
  const { query = '', mode = 'auto', force = 'auto', topK = 20, minScore = 0.15, chatIndex = null, computeMode = 'auto', scope = 'user' } = options;
  return postJson(
    '/telegram/query',
    { chat, userId, query, mode, force, topK, minScore, chatIndex, computeMode, scope },
    'Не удалось выполнить запрос',
  );
}

export async function telegramSuggestTags(chat, userId, chatIndex = null) {
  return postJson('/telegram/suggest-tags', { chat, userId, chatIndex }, 'Ошибка подбора тем');
}

