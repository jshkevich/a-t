/**
 * История отчётов в IndexedDB браузера.
 *
 * Метаданные и полезная нагрузка лежат в разных stores: список в боковой
 * панели не должен читать сырые экспорты. В payload находится rawChat, чтобы
 * после перезагрузки можно было открыть отчёт, перейти к материалу и скачать
 * DOCX/PDF без повторного импорта. Автоматически созданный DOCX хранится здесь
 * же Blob-ом и привязан к ID отчёта. На сервер история не отправляется.
 */
const DB_NAME = 'a-t-report-history';
const DB_VERSION = 2;
const META_STORE = 'reports';
const PAYLOAD_STORE = 'payloads';
const REPORT_TEXT_PREFIX = 'a-t:report-text:';
let dbPromise = null;

function removeReportText(id) {
  if (typeof localStorage === 'undefined') return;
  try {
    const prefix = `${REPORT_TEXT_PREFIX}${id}:`;
    for (let index = localStorage.length - 1; index >= 0; index -= 1) {
      const key = localStorage.key(index);
      if (key?.startsWith(prefix)) localStorage.removeItem(key);
    }
  } catch {
    // Приватный режим может запрещать localStorage; история IndexedDB всё равно очищается.
  }
}

function clearReportText() {
  if (typeof localStorage === 'undefined') return;
  try {
    for (let index = localStorage.length - 1; index >= 0; index -= 1) {
      const key = localStorage.key(index);
      if (key?.startsWith(REPORT_TEXT_PREFIX)) localStorage.removeItem(key);
    }
  } catch {
    // Приватный режим может запрещать localStorage; история IndexedDB всё равно очищается.
  }
}

function storageAvailable() {
  return typeof indexedDB !== 'undefined';
}

function openDatabase() {
  if (!storageAvailable()) return Promise.reject(new Error('IndexedDB недоступен'));
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(META_STORE)) db.createObjectStore(META_STORE, { keyPath: 'id' });
      if (!db.objectStoreNames.contains(PAYLOAD_STORE)) db.createObjectStore(PAYLOAD_STORE, { keyPath: 'id' });
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error('Не удалось открыть историю отчётов'));
    request.onblocked = () => reject(new Error('История отчётов открыта в другой вкладке'));
  });
  return dbPromise;
}

function requestResult(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error('Ошибка локального хранилища'));
  });
}

function transactionDone(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = resolve;
    transaction.onerror = () => reject(transaction.error || new Error('Ошибка локального хранилища'));
    transaction.onabort = () => reject(transaction.error || new Error('Запись в локальное хранилище отменена'));
  });
}

export function newReportId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  return `report-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function reportMeta(report) {
  return {
    id: String(report.id),
    title: String(report.title || report.username || 'Отчёт'),
    username: String(report.username || ''),
    createdAt: String(report.createdAt || ''),
    updatedAt: String(report.updatedAt || report.createdAt || ''),
    messageCount: Number(report.messageCount || 0),
    computeMode: String(report.computeMode || 'CPU'),
    usedCache: Boolean(report.usedCache),
    hasRawChat: Boolean(report.rawChat),
    demo: Boolean(report.demo),
    analyzedScope: report.analyzedScope === 'chat' ? 'chat' : 'user',
    analyzedUserId: report.analyzedUserId ?? null,
    analyzedChatIndex: report.analyzedChatIndex ?? null,
    chatIndexes: Array.from(new Set([
      ...(report.chatList || []).map((chat) => chat?.index).filter(Number.isInteger),
      ...(Number.isInteger(report.activeChatIndex) ? [report.activeChatIndex] : []),
    ])).sort((a, b) => a - b),
    scopeName: String(report.scopeName || ''),
  };
}

export function reportForContentTarget(reports = [], target = {}, activeReportId = null) {
  const candidates = (reports || []).filter((item) => item.hasRawChat);
  const exact = target.reportId ? candidates.find((item) => item.id === target.reportId
    && (!Number.isInteger(target.chatIndex)
      || (item.chatIndexes || []).includes(target.chatIndex)
      || item.analyzedChatIndex === target.chatIndex)) : null;
  if (exact) return exact;
  // Ссылка с ID отчёта не должна молча открывать другой экспорт: локальные
  // messageId/messageIndex в разных выгрузках могут совпасть.
  if (target.reportId) return null;
  const activeMatch = candidates.find((item) => item.id === activeReportId
    && (!Number.isInteger(target.chatIndex)
      || (item.chatIndexes || []).includes(target.chatIndex)
      || item.analyzedChatIndex === target.chatIndex));
  if (activeMatch) return activeMatch;
  // Старая ссылка без reportId однозначна только при единственном отчёте.
  // При нескольких выгрузках совпадающие messageId/index не доказывают, что
  // это тот же чат: лучше попросить повторный импорт, чем открыть чужой.
  if (candidates.length === 1 && (!Number.isInteger(target.chatIndex)
    || (candidates[0].chatIndexes || []).includes(target.chatIndex)
    || candidates[0].analyzedChatIndex === target.chatIndex)) return candidates[0];
  return null;
}

function splitReport(report) {
  const meta = reportMeta(report);
  const payload = {
    id: meta.id,
    data: report.data || null,
    rawChat: report.rawChat || null,
    // Старые payload этого поля не имеют: null допустим и означает, что DOCX
    // нужно подготовить по действию пользователя.
    docxBlob: report.docxBlob || null,
    mediaFiles: report.mediaFiles || [],
    subscriptions: report.subscriptions || [],
    importSources: report.importSources || [],
    importSummary: report.importSummary || null,
    chatList: report.chatList || [],
    participants: report.participants || [],
    activeChatIndex: report.activeChatIndex ?? null,
    analyzedUserId: report.analyzedUserId ?? null,
    analyzedChatIndex: report.analyzedChatIndex ?? null,
    analyzedScope: report.analyzedScope === 'chat' ? 'chat' : 'user',
  };
  return { meta, payload };
}

async function repairReportMetadata(db, rows) {
  const missing = rows.filter((row) => !Array.isArray(row.chatIndexes) || !('analyzedChatIndex' in row));
  if (!missing.length) return rows;
  // Совместимость с историей v1 и уже обновлённой БД, где versionchange-
  // миграция не сработала. Payload читается только для старых записей и
  // один раз; после появления координат список снова работает без сырого чата.
  const transaction = db.transaction([META_STORE, PAYLOAD_STORE], 'readwrite');
  const metaStore = transaction.objectStore(META_STORE);
  const payloadStore = transaction.objectStore(PAYLOAD_STORE);
  const repaired = new Map();
  for (const row of missing) {
    const payload = await requestResult(payloadStore.get(row.id));
    if (!payload) continue;
    const meta = { ...row, ...reportMeta({ ...row, ...payload }) };
    metaStore.put(meta);
    repaired.set(row.id, meta);
  }
  await transactionDone(transaction);
  return rows.map((row) => repaired.get(row.id) || row);
}

export async function listReports() {
  if (!storageAvailable()) return [];
  try {
    const db = await openDatabase();
    const transaction = db.transaction(META_STORE, 'readonly');
    let rows = await requestResult(transaction.objectStore(META_STORE).getAll());
    await transactionDone(transaction);
    try {
      rows = await repairReportMetadata(db, rows);
    } catch (error) {
      console.warn('Не удалось обновить метаданные истории:', error);
    }
    return rows.sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt)));
  } catch {
    return [];
  }
}

export async function saveReport(report) {
  if (!storageAvailable()) throw new Error('IndexedDB недоступен');
  const { meta, payload } = splitReport(report);
  const db = await openDatabase();
  const transaction = db.transaction([META_STORE, PAYLOAD_STORE], 'readwrite');
  transaction.objectStore(META_STORE).put(meta);
  transaction.objectStore(PAYLOAD_STORE).put(payload);
  await transactionDone(transaction);
  return meta;
}

export async function loadReport(id) {
  if (!storageAvailable()) return null;
  try {
    const db = await openDatabase();
    const transaction = db.transaction([META_STORE, PAYLOAD_STORE], 'readonly');
    const metaRequest = transaction.objectStore(META_STORE).get(id);
    const payloadRequest = transaction.objectStore(PAYLOAD_STORE).get(id);
    const [meta, payload] = await Promise.all([requestResult(metaRequest), requestResult(payloadRequest)]);
    await transactionDone(transaction);
    return meta && payload ? { ...meta, ...payload } : null;
  } catch {
    return null;
  }
}

export async function deleteReport(id) {
  removeReportText(String(id));
  if (!storageAvailable()) return;
  const db = await openDatabase();
  const transaction = db.transaction([META_STORE, PAYLOAD_STORE], 'readwrite');
  transaction.objectStore(META_STORE).delete(id);
  transaction.objectStore(PAYLOAD_STORE).delete(id);
  await transactionDone(transaction);
}

export async function clearReports() {
  clearReportText();
  if (!storageAvailable()) return;
  const db = await openDatabase();
  const transaction = db.transaction([META_STORE, PAYLOAD_STORE], 'readwrite');
  transaction.objectStore(META_STORE).clear();
  transaction.objectStore(PAYLOAD_STORE).clear();
  await transactionDone(transaction);
}

export async function storageEstimate() {
  if (!storageAvailable() || !navigator.storage?.estimate) return null;
  try {
    const value = await navigator.storage.estimate();
    return { usage: Number(value.usage || 0), quota: Number(value.quota || 0) };
  } catch {
    return null;
  }
}
