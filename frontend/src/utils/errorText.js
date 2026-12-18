const FIELD_LABELS = {
  chat: 'чат (chat)',
  userId: 'идентификатор пользователя (userId)',
  username: 'имя пользователя (username)',
  chatIndex: 'индекс чата (chatIndex)',
  scope: 'область анализа (scope)',
  computeMode: 'режим вычислений (computeMode)',
  useCache: 'использование кэша (useCache)',
  utcOffset: 'смещение UTC (utcOffset)',
  query: 'поисковый запрос (query)',
  mode: 'режим поиска (mode)',
  topK: 'число результатов (topK)',
  minScore: 'минимальный порог (minScore)',
  messages: 'сообщения (messages)',
};

function fieldLabel(part) {
  if (typeof part === 'number' || /^\d+$/.test(String(part))) return `[${part}]`;
  return FIELD_LABELS[part] || String(part);
}

function translateValidationMessage(message) {
  let text = String(message || '').replace(/^Value error,\s*/i, '').trim();
  if (/^Field required$/i.test(text)) return 'обязательное поле не заполнено';
  if (/^Input should be a valid string$/i.test(text)) return 'ожидается строка';
  if (/^Input should be a valid integer$/i.test(text)) return 'ожидается целое число';
  if (/^Input should be a valid dictionary or instance of/i.test(text)) return 'ожидается JSON-объект';
  if (/^Input should be 'user' or 'chat'$/i.test(text)) return 'допустимые значения: user или chat';
  if (/^Input should be 'auto', 'cpu' or 'cuda'$/i.test(text)) return 'допустимые значения: auto, cpu или cuda';
  if (/^Extra inputs are not permitted$/i.test(text)) return 'лишнее неизвестное поле';
  return text;
}

/** Превратить `detail` из FastAPI/Pydantic в читаемую строку без `[object Object]`. */
export function formatApiErrorDetail(detail) {
  if (detail === null || detail === undefined) return '';
  if (typeof detail === 'string') return detail.trim();
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (typeof item === 'string') return item.trim();
        if (!item || typeof item !== 'object') return String(item);
        const loc = Array.isArray(item.loc) ? item.loc.slice() : [];
        if (loc[0] === 'body' || loc[0] === 'query' || loc[0] === 'path') loc.shift();
        const field = loc.map(fieldLabel).join(' → ');
        const message = translateValidationMessage(item.msg || item.message || JSON.stringify(item));
        return field ? `поле «${field}»: ${message}` : message;
      })
      .filter(Boolean)
      .join('; ');
  }
  if (typeof detail === 'object') {
    if (typeof detail.message === 'string') return detail.message;
    if (typeof detail.error === 'string') return detail.error;
    try {
      return JSON.stringify(detail);
    } catch {
      return String(detail);
    }
  }
  return String(detail);
}

export function formatHttpError(status, detail, fallbackDetail = 'Ошибка запроса') {
  const code = Number(status) || 0;
  const reason = formatApiErrorDetail(detail);
  const fallback = String(fallbackDetail || '').trim() || 'Ошибка запроса';

  // 502/503/504 в dev-прокси Vite или nginx означают, что фронтенд жив, а
  // FastAPI не отвечает. Показываем это прямо, иначе пользователь видит
  // бесполезное «Не удалось получить состояние анализа».
  if (code === 502 || code === 503 || code === 504) {
    const gateway = code === 502
      ? '502 Bad Gateway'
      : code === 503 ? '503 Service Unavailable' : '504 Gateway Timeout';
    return `Бэкенд недоступен (${gateway}). ${fallback}: прокси не получил ответ от FastAPI. `
      + 'Запустите backend (docker compose up или uvicorn на порту 8000) и повторите действие.';
  }
  if (code === 422) {
    return reason
      ? `Ошибка проверки запроса (HTTP 422): ${reason}`
      : `Ошибка проверки запроса (HTTP 422): ${fallback}`;
  }
  if (code >= 500) {
    return reason
      ? `Ошибка сервера (HTTP ${code}): ${reason}`
      : `Ошибка сервера (HTTP ${code}): ${fallback}`;
  }
  if (code === 404) {
    return reason
      ? `Ресурс API не найден (HTTP 404): ${reason}`
      : `Ресурс API не найден (HTTP 404): ${fallback}`;
  }
  if (code === 413) {
    return reason
      ? `Слишком большой запрос или файл (HTTP 413): ${reason}`
      : `Слишком большой запрос или файл (HTTP 413): ${fallback}`;
  }
  if (code === 400) {
    if (reason && /^Ошибка(?:\s|:)/.test(reason)) return reason;
    return reason ? `Ошибка запроса (HTTP 400): ${reason}` : `Ошибка запроса (HTTP 400): ${fallback}`;
  }
  if (reason) return `${fallback}: ${reason}`;
  return code ? `${fallback} (HTTP ${code})` : fallback;
}

export function isNetworkFailure(error) {
  const message = String(error?.message || error || '');
  return /failed to fetch|fetch failed|networkerror|network error|load failed|econnrefused|err_connection_refused/i.test(message);
}

export function formatNetworkError(apiBase, fallbackDetail = 'Ошибка запроса') {
  const base = String(apiBase || '').trim();
  const target = base || (typeof window !== 'undefined' && window.location?.origin ? window.location.origin : 'http://localhost:8000');
  return `Бэкенд недоступен (нет соединения с API ${target}). ${fallbackDetail}: не удалось подключиться к FastAPI. `
    + 'Проверьте, что backend запущен (docker compose up или uvicorn на порту 8000) и прокси Vite/nginx указывает на него.';
}

export function formatJsonParseError(error) {
  const raw = String(error?.message || error || '').trim();
  if (/unexpected end of json|end of data|unterminated/i.test(raw)) {
    return 'JSON обрывается: не хватает закрывающих скобок или файл выгружен не полностью';
  }
  if (/unexpected token|expected property name|expected .* after|invalid character/i.test(raw)) {
    return `синтаксическая ошибка JSON (${raw})`;
  }
  return raw || 'не удалось разобрать JSON';
}
