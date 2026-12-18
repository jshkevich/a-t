import React, { useCallback, useEffect, useRef, useState } from 'react';
import './App.css';
import {
  downloadFile,
  getApiBaseUrl,
  getModelsStatus,
  jobDocumentBlob,
  telegramAnalyzeWithProgress,
  telegramCacheStatus,
  telegramChats,
  telegramParticipants,
  telegramReportDocx,
  telegramReportPdf,
} from './api/analyzeClient.js';
import AppShell from './components/AppShell.jsx';
import NotificationBanner from './components/NotificationBanner.jsx';
import ContentPage from './components/pages/ContentPage.jsx';
import ImportPage from './components/pages/ImportPage.jsx';
import ReportPage from './components/pages/ReportPage.jsx';
import SearchPage from './components/pages/SearchPage.jsx';
import SettingsPage from './components/pages/SettingsPage.jsx';
import { mockProfileData } from './constants/mockProfileData.js';
import {
  createDemoImportFiles,
  createDemoMediaFiles,
  demoActiveChatIndex,
  demoChatList,
  demoParticipants,
  demoRawChat,
  demoSubscriptions,
  demoUserId,
} from './constants/demoWorkspace.js';
import { getChatListLocal, getChatTextMessages, getParticipants, getSubscriptionsLocal, getUserMessages, hasNameOnlyAuthors, iterChatsLocal } from './utils/chat.js';
import { mergeExports } from './utils/importWorkspace.js';
import { formatJsonParseError } from './utils/errorText.js';
import { collectMediaFiles, deserializeMediaFiles, serializeMediaFiles } from './utils/mediaFiles.js';
import { applyTheme, readPreferences, savePreferences } from './utils/preferences.js';
import { contentUrl, contentWithoutSource, parseContentTarget } from './utils/contentTarget.js';
import {
  clearReports as clearStoredReports,
  deleteReport as deleteStoredReport,
  listReports,
  loadReport,
  newReportId,
  reportForContentTarget,
  reportMeta,
  saveReport,
  storageEstimate,
} from './utils/reportStore.js';

// Дать браузеру один кадр: после setStatus('loading') React рисует экран
// только на следующем кадре. Без паузы синхронный JSON.stringify большого
// экспорта начинался раньше, чем пользователь видел хоть какую-то реакцию.
function nextPaint() {
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => setTimeout(finish, 0));
    }
    // Страховка для фоновой вкладки: requestAnimationFrame там не вызывается,
    // и без таймера анализ не стартовал бы вовсе.
    setTimeout(finish, 50);
  });
}

// Разбор экспорта — в Web Worker: JSON.parse файла на десятки мегабайт
// занимает главный поток на сотни миллисекунд, и страница на это время
// перестаёт отвечать. Без Worker — обычный разбор.
function parseExportJson(text) {
  if (typeof Worker === 'undefined') {
    try {
      return Promise.resolve(JSON.parse(text));
    } catch (error) {
      return Promise.reject(error);
    }
  }
  return new Promise((resolve, reject) => {
    let worker;
    try {
      worker = new Worker(new URL('./workers/parseJsonWorker.js', import.meta.url), { type: 'module' });
    } catch {
      try {
        resolve(JSON.parse(text));
      } catch (parseError) {
        reject(parseError);
      }
      return;
    }
    worker.onmessage = (event) => {
      worker.terminate();
      if (event.data?.ok) resolve(event.data.data);
      else reject(new Error(event.data?.error || 'Не удалось разобрать JSON'));
    };
    worker.onerror = (event) => {
      worker.terminate();
      reject(new Error(event?.message || 'Не удалось разобрать JSON'));
    };
    worker.postMessage(text);
  });
}

function formatCacheTime(isoString) {
  if (!isoString) return '—';
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return '—';
  return date.toLocaleString('ru-RU', {
    day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit',
  });
}

function formatCacheAge(ageSeconds) {
  const seconds = Number(ageSeconds);
  if (!Number.isFinite(seconds) || seconds < 0) return '';
  if (seconds < 60) return 'меньше минуты назад';
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} мин назад`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} ч назад`;
  return `${Math.floor(hours / 24)} дн назад`;
}

function formatElapsed(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  if (total < 60) return `${total} с`;
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  if (minutes < 60) return `${minutes} мин ${rest.toString().padStart(2, '0')} с`;
  return `${Math.floor(minutes / 60)} ч ${(minutes % 60).toString().padStart(2, '0')} мин`;
}

function isBlob(value) {
  return value != null
    && typeof value.size === 'number'
    && Object.prototype.toString.call(value) === '[object Blob]';
}

function reportFilename(data, format) {
  const safe = String(data?.username || 'profile').replace(/[^\wа-яё-]+/gi, '_').slice(0, 40);
  return `report_${safe}.${format}`;
}

function readRoute() {
  let path = String(window.location.pathname || '/').replace(/\/+$/, '') || '/';
  try {
    path = decodeURIComponent(path);
  } catch {
    // Битая кодировка пути — считаем, что открыт импорт.
  }
  if (path === '/from:') return '/search';
  return ['/import', '/search', '/content', '/report', '/settings'].includes(path) ? path : '/import';
}

function describeAuthorWarning(json, chatIndex, participantsList) {
  if (!getChatTextMessages(json, chatIndex).length) return '';
  if (!participantsList?.length) {
    return 'Предупреждение импорта: в JSON нет from_id и from — авторы не определены. '
      + 'Чат загружен: откройте его и нажмите «Профиль чата».';
  }
  if (hasNameOnlyAuthors(json, chatIndex)) {
    return 'Предупреждение импорта: в JSON нет from_id/username — участники определены по имени из поля from; '
      + 'возможны совпадения однофамильцев. Профиль чата доступен кнопкой «Профиль чата».';
  }
  return '';
}

function TabEmpty({ title, text, actionLabel, onAction }) {
  return (
    <section className="a-page">
      <div className="a-empty">
        <h1>{title}</h1>
        <p>{text}</p>
        <button className="a-btn a-btn--dark" type="button" onClick={onAction}>{actionLabel}</button>
      </div>
    </section>
  );
}

function App() {
  const [status, setStatus] = useState('idle');
  const [loadingView, setLoadingView] = useState('sources');
  const [loadingStep, setLoadingStep] = useState('Извлечение текстовых данных...');
  const [data, setData] = useState(null);
  const [participants, setParticipants] = useState([]);
  const [chatList, setChatList] = useState([]);
  const [subscriptions, setSubscriptions] = useState([]);
  const [importSources, setImportSources] = useState([]);
  const [importSummary, setImportSummary] = useState(null);
  const [activeChatIndex, setActiveChatIndex] = useState(null);
  const [rawChat, setRawChat] = useState(null);
  const [mediaFiles, setMediaFiles] = useState(new Map());
  const [analyzedUserId, setAnalyzedUserId] = useState(null);
  const [analyzedChatIndex, setAnalyzedChatIndex] = useState(null);
  const [analyzedScope, setAnalyzedScope] = useState('user');
  const [error, setError] = useState('');
  const [exportState, setExportState] = useState({ status: 'idle', format: null, message: '' });
  const [docxBlob, setDocxBlob] = useState(null);
  const [pendingSelection, setPendingSelection] = useState(null);
  const [cacheInfo, setCacheInfo] = useState(null);
  const busyRef = useRef(false);
  const [busyUser, setBusyUser] = useState(null);
  const [busyChat, setBusyChat] = useState(null);
  const [analysisProgress, setAnalysisProgress] = useState({
    status: 'idle', stageLabel: '', progress: 0, elapsedMs: 0,
  });
  const [route, setRoute] = useState(readRoute);
  const [locationSearch, setLocationSearch] = useState(() => window.location.search);
  const [preferences, setPreferences] = useState(readPreferences);
  const [reports, setReports] = useState([]);
  const [historyReady, setHistoryReady] = useState(false);
  const [activeReportId, setActiveReportIdState] = useState(() => {
    try {
      return localStorage.getItem('a-t:active-report') || null;
    } catch {
      return null;
    }
  });
  const [storageAvailable, setStorageAvailable] = useState(typeof indexedDB !== 'undefined');
  const [storageInfo, setStorageInfo] = useState(null);
  const [computeStatus, setComputeStatus] = useState(null);
  const [computeStatusError, setComputeStatusError] = useState('');
  // Если IndexedDB запрещён или отключён в настройках, отчёты всё равно
  // остаются отдельными и переключаются в рамках текущей сессии.
  const sessionReports = useRef(new Map());
  const activeReportRef = useRef(null);
  const activeReportIdRef = useRef(activeReportId);
  const knownReportIdsRef = useRef(new Set());
  const docxGenerationRef = useRef(new Map());
  const docxAbortRef = useRef(new Map());
  const docxPendingRef = useRef(new Set());
  const demoLoadRef = useRef(0);
  const exportResetTimerRef = useRef(null);

  const setActiveReportId = useCallback((id) => {
    const value = id ? String(id) : null;
    activeReportIdRef.current = value;
    setActiveReportIdState(value);
  }, []);

  const invalidateDocxGeneration = useCallback((id) => {
    if (!id) return;
    const key = String(id);
    docxGenerationRef.current.set(key, (docxGenerationRef.current.get(key) || 0) + 1);
    docxAbortRef.current.get(key)?.abort();
    docxAbortRef.current.delete(key);
    docxPendingRef.current.delete(key);
  }, []);

  const clearExportResetTimer = useCallback(() => {
    if (exportResetTimerRef.current !== null) {
      window.clearTimeout(exportResetTimerRef.current);
      exportResetTimerRef.current = null;
    }
  }, []);

  const finishExportState = useCallback((id, format, message) => {
    clearExportResetTimer();
    setExportState({ status: 'done', format, message });
    exportResetTimerRef.current = window.setTimeout(() => {
      exportResetTimerRef.current = null;
      if (activeReportIdRef.current === String(id)) {
        setExportState({ status: 'idle', format: null, message: '' });
      }
    }, 5000);
  }, [clearExportResetTimer]);

  useEffect(() => () => {
    demoLoadRef.current += 1;
    activeReportIdRef.current = null;
    activeReportRef.current = null;
    clearExportResetTimer();
    docxAbortRef.current.forEach((controller) => controller.abort());
    docxAbortRef.current.clear();
  }, [clearExportResetTimer]);

  const refreshStorageInfo = async () => {
    const info = await storageEstimate();
    if (info) setStorageInfo(info);
  };

  useEffect(() => {
    applyTheme(preferences.theme);
  }, [preferences.theme]);

  useEffect(() => {
    let cancelled = false;
    listReports().then((rows) => {
      if (cancelled) return;
      knownReportIdsRef.current = new Set([
        ...knownReportIdsRef.current,
        ...rows.map((row) => String(row.id)),
      ]);
      // Первичная загрузка IndexedDB может завершиться после того, как пользователь
      // уже создал демо-отчёт. Не затираем свежие записи устаревшим снимком.
      setReports((previous) => {
        const merged = new Map(rows.map((row) => [String(row.id), row]));
        for (const row of previous) {
          const current = merged.get(String(row.id));
          if (!current || String(row.updatedAt) > String(current.updatedAt)) {
            merged.set(String(row.id), row);
          }
        }
        return Array.from(merged.values())
          .sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt)));
      });
      setHistoryReady(true);
      refreshStorageInfo();
    });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    let cancelled = false;
    getModelsStatus()
      .then((status) => {
        if (!cancelled) {
          setComputeStatus(status);
          setComputeStatusError('');
        }
      })
      .catch((statusError) => {
        if (cancelled) return;
        const message = statusError?.message || 'Не удалось подключиться к backend.';
        setComputeStatusError(message);
        setError((current) => current || `Ошибка запуска backend: ${message}`);
      });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (route !== '/content' || !rawChat) return;
    const target = parseContentTarget(locationSearch);
    if (Number.isInteger(target.chatIndex) && iterChatsLocal(rawChat)[target.chatIndex]) {
      setActiveChatIndex(target.chatIndex);
    }
  }, [route, locationSearch, rawChat]);

  useEffect(() => {
    const onPop = () => {
      setRoute(readRoute());
      setLocationSearch(window.location.search);
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const navigate = useCallback((target) => {
    const value = String(target || '/');
    const [pathname] = value.split('?');
    const current = String(window.location.pathname || '/').replace(/\/+$/, '') || '/';
    if (current !== pathname || window.location.search) window.history.pushState({}, '', value);
    setRoute(pathname);
    setLocationSearch(value.includes('?') ? `?${value.split('?').slice(1).join('?')}` : '');
  }, []);

  const updatePreferences = (nextValue) => {
    const next = savePreferences(nextValue);
    setPreferences(next);
    applyTheme(next.theme);
    if (next.persistReports && !preferences.persistReports) {
      Promise.all(Array.from(sessionReports.current.values()).map((report) => saveReport(report)))
        .then(() => {
          setStorageAvailable(true);
          refreshStorageInfo();
        })
        .catch((storageError) => {
          setStorageAvailable(false);
          console.warn('Не удалось сохранить историю после включения:', storageError);
        });
    }
  };

  const clearActiveWorkspace = () => {
    demoLoadRef.current += 1;
    invalidateDocxGeneration(activeReportIdRef.current);
    clearExportResetTimer();
    setStatus('idle');
    setData(null);
    setParticipants([]);
    setChatList([]);
    setSubscriptions([]);
    setImportSources([]);
    setImportSummary(null);
    setActiveChatIndex(null);
    setRawChat(null);
    setMediaFiles(new Map());
    setAnalyzedUserId(null);
    setAnalyzedChatIndex(null);
    setAnalyzedScope('user');
    setPendingSelection(null);
    setCacheInfo(null);
    activeReportRef.current = null;
    setDocxBlob(null);
    setActiveReportId(null);
    setError('');
    setExportState({ status: 'idle', format: null, message: '' });
    setBusyUser(null);
    setBusyChat(null);
    setAnalysisProgress({ status: 'idle', stageLabel: '', progress: 0, elapsedMs: 0 });
    try {
      localStorage.removeItem('a-t:active-report');
    } catch {
      // ignore
    }
  };

  const resetWorkspace = () => {
    clearActiveWorkspace();
    navigate('/import');
  };

  const persistReport = async (record) => {
    const meta = reportMeta(record);
    knownReportIdsRef.current.add(meta.id);
    sessionReports.current.set(meta.id, record);
    if (activeReportIdRef.current === meta.id) activeReportRef.current = record;
    setReports((previous) => [meta, ...previous.filter((item) => item.id !== meta.id)]
      .sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt))));
    try {
      if (activeReportIdRef.current === meta.id) localStorage.setItem('a-t:active-report', meta.id);
    } catch {
      // История в IndexedDB всё равно позволит выбрать последний отчёт.
    }
    if (preferences.persistReports) {
      try {
        await saveReport(record);
        sessionReports.current.delete(meta.id);
        setStorageAvailable(true);
      } catch (storageError) {
        setStorageAvailable(false);
        console.warn('Не удалось сохранить отчёт в IndexedDB:', storageError);
      }
    } else {
      // Пересчёт старого отчёта при выключенном сохранении не должен оставлять
      // в IndexedDB устаревший payload, который вернётся после перезагрузки.
      try {
        await deleteStoredReport(meta.id);
      } catch {
        // В текущей сессии отчёт всё равно доступен через sessionReports.
      }
    }
    refreshStorageInfo();
    return meta;
  };

  const prepareDocx = async (record, { download = false, automatic = false } = {}) => {
    const id = String(record?.id || '');
    if (!id || !record?.data || record.demo) return null;
    if (!knownReportIdsRef.current.has(id)) return null;

    const token = (docxGenerationRef.current.get(id) || 0) + 1;
    docxGenerationRef.current.set(id, token);
    docxAbortRef.current.get(id)?.abort();
    const controller = new AbortController();
    docxAbortRef.current.set(id, controller);
    docxPendingRef.current.add(id);
    const isCurrent = () => knownReportIdsRef.current.has(id) && docxGenerationRef.current.get(id) === token;
    const isActive = () => activeReportIdRef.current === id;

    if (isActive()) {
      clearExportResetTimer();
      setExportState({ status: 'working', format: 'docx', message: 'Готовим DOCX…' });
    }

    try {
      const blob = await telegramReportDocx(record.data, { signal: controller.signal });
      if (!isCurrent()) return null;

      const updated = { ...record, docxBlob: blob };
      await persistReport(updated);
      if (!isCurrent()) return null;

      if (isActive()) {
        setDocxBlob(blob);
        const filename = reportFilename(record.data, 'docx');
        if (download) downloadFile(filename, blob);
        finishExportState(
          id,
          'docx',
          download
            ? `${filename} — файл готов и отправлен в загрузки браузера`
            : 'DOCX готов и сохранён в истории. Выбор DOCX в кнопке «Скачать» использует готовый файл.',
        );
      }
      return blob;
    } catch (docxError) {
      if (docxError?.name === 'AbortError' || !isCurrent()) return null;
      const message = docxError?.message || 'Не удалось подготовить DOCX';
      if (isActive()) {
        setExportState({
          status: 'error',
          format: 'docx',
          message: `${message}. Нажмите «Скачать» и выберите «Скачать DOCX», чтобы повторить.`,
        });
      }
      if (automatic) console.warn('Не удалось автоматически подготовить DOCX:', docxError);
      else console.error(docxError);
      return null;
    } finally {
      if (docxAbortRef.current.get(id) === controller) docxAbortRef.current.delete(id);
      if (docxGenerationRef.current.get(id) === token) docxPendingRef.current.delete(id);
    }
  };

  const loadParticipantsForChat = useCallback(async (json, chatIndex) => {
    try {
      const response = await telegramParticipants(json, chatIndex);
      return response?.participants ?? [];
    } catch {
      return getParticipants(json, chatIndex);
    }
  }, []);

  const openReport = useCallback(async (id, destination = '/report') => {
    if (!id) return;
    setStatus('loading');
    setLoadingView('report');
    setLoadingStep('Открываем отчёт из локальной истории...');
    setError('');
    try {
      const record = sessionReports.current.get(id) || await loadReport(id);
      if (!record?.data) {
        invalidateDocxGeneration(id);
        knownReportIdsRef.current.delete(String(id));
        sessionReports.current.delete(id);
        activeReportRef.current = null;
        setDocxBlob(null);
        setReports((previous) => previous.filter((item) => item.id !== id));
        throw new Error('Отчёт не найден в локальной истории. Импортируйте экспорт заново.');
      }
      knownReportIdsRef.current.add(String(id));
      activeReportRef.current = record;
      setActiveReportId(id);
      setDocxBlob(isBlob(record.docxBlob) ? record.docxBlob : null);
      clearExportResetTimer();
      if (docxPendingRef.current.has(String(id))) {
        setExportState({ status: 'working', format: 'docx', message: 'Готовим DOCX…' });
      } else {
        setExportState({ status: 'idle', format: null, message: '' });
      }
      setData(record.data);
      setRawChat(record.rawChat || null);
      setMediaFiles(deserializeMediaFiles(record.mediaFiles));
      setSubscriptions(record.subscriptions || []);
      setImportSources(record.importSources || []);
      setImportSummary(record.importSummary || null);
      setChatList(record.chatList || []);
      const destinationTarget = destination.startsWith('/content') ? parseContentTarget(destination.split('?').slice(1).join('?')) : null;
      const destinationChatIndex = Number.isInteger(destinationTarget?.chatIndex)
        && iterChatsLocal(record.rawChat)[destinationTarget.chatIndex]
        ? destinationTarget.chatIndex
        : record.activeChatIndex ?? null;
      const destinationParticipants = destinationChatIndex !== null
        && destinationChatIndex !== (record.activeChatIndex ?? null)
        ? await loadParticipantsForChat(record.rawChat, destinationChatIndex)
        : record.participants || [];
      setParticipants(destinationParticipants);
      setActiveChatIndex(destinationChatIndex);
      setAnalyzedUserId(record.analyzedUserId ?? null);
      setAnalyzedChatIndex(record.analyzedChatIndex ?? null);
      setAnalyzedScope(record.analyzedScope || (record.analyzedUserId ? 'user' : 'chat'));
      setPendingSelection(null);
      setCacheInfo(null);
      try {
        localStorage.setItem('a-t:active-report', id);
      } catch {
        // ignore
      }
      setStatus('report');
      navigate(destination);
    } catch (openError) {
      setError(openError?.message || 'Не удалось открыть отчёт');
      setStatus(data ? 'report' : 'idle');
      navigate(data ? destination : '/import');
    }
  }, [data, navigate, loadParticipantsForChat, invalidateDocxGeneration, clearExportResetTimer, setActiveReportId]);

  useEffect(() => {
    if (!historyReady || route !== '/report' || data || status === 'loading') return;
    const target = reports.find((item) => item.id === activeReportId) || reports[0];
    if (target) openReport(target.id);
  }, [route, historyReady, activeReportId, data, status, reports, openReport]);

  useEffect(() => {
    if (!historyReady || route !== '/content' || rawChat || status === 'loading') return;
    const target = parseContentTarget(locationSearch);
    const report = reportForContentTarget(reports, target, activeReportId);
    if (report) openReport(report.id, `/content${locationSearch}`);
    else setError(target.reportId
      ? 'Отчёт для этой ссылки не найден в локальной истории. Импортируйте исходный экспорт заново.'
      : 'Ссылка не привязана к сохранённому отчёту. Импортируйте исходный экспорт заново.');
  }, [route, historyReady, locationSearch, rawChat, status, reports, activeReportId, openReport]);

  const handleDeleteReport = async (id) => {
    const report = reports.find((item) => item.id === id);
    if (!report) return;
    if (!window.confirm(`Удалить отчёт «${report.title}» из локальной истории?`)) return;
    invalidateDocxGeneration(id);
    knownReportIdsRef.current.delete(String(id));
    try {
      await deleteStoredReport(id);
    } catch (storageError) {
      console.warn('Не удалось удалить отчёт из IndexedDB:', storageError);
    }
    sessionReports.current.delete(id);
    const remaining = reports.filter((item) => item.id !== id);
    setReports(remaining);
    refreshStorageInfo();
    if (activeReportId === id) {
      clearActiveWorkspace();
      if (remaining[0]) await openReport(remaining[0].id);
      else navigate('/import');
    }
  };

  const handleClearHistory = async () => {
    if (!window.confirm('Удалить всю локальную историю отчётов и сохранённые экспорты?')) return;
    Array.from(docxAbortRef.current.keys()).forEach(invalidateDocxGeneration);
    knownReportIdsRef.current.clear();
    try {
      await clearStoredReports();
    } catch (storageError) {
      console.warn('Не удалось очистить IndexedDB:', storageError);
    }
    sessionReports.current.clear();
    setReports([]);
    setStorageInfo(null);
    resetWorkspace();
  };

  const handleDemoLoad = async () => {
    clearActiveWorkspace();
    const token = demoLoadRef.current;
    setError('');
    setStatus('loading');
    setLoadingView('report');
    setLoadingStep('Загрузка синтетического демонстрационного профиля...');
    const mediaFiles = createDemoMediaFiles();
    const record = {
      id: newReportId(),
      title: mockProfileData.username,
      username: mockProfileData.username,
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      messageCount: mockProfileData.meta?.processedMessages || 0,
      computeMode: 'Demo',
      analyzedScope: 'user',
      analyzedUserId: demoUserId,
      analyzedChatIndex: demoActiveChatIndex,
      usedCache: false,
      rawChat: demoRawChat,
      data: mockProfileData,
      demo: true,
      mediaFiles: serializeMediaFiles(mediaFiles),
      subscriptions: demoSubscriptions,
      chatList: demoChatList,
      participants: demoParticipants,
      activeChatIndex: demoActiveChatIndex,
    };

    await nextPaint();
    setLoadingStep('Готовим итоговый DOCX — тот же файл, который можно скачать...');
    try {
      // Демо использует обычный export endpoint без моделей и Telegram JSON.
      // Поэтому preview и кнопка «Скачать DOCX» работают с одним и тем же файлом.
      record.docxBlob = await telegramReportDocx(mockProfileData);
    } catch (docxError) {
      if (demoLoadRef.current !== token) return;
      setError(`${docxError?.message || 'Не удалось подготовить DOCX'}. Показана текстовая версия; DOCX можно подготовить кнопкой «Скачать».`);
    }
    if (demoLoadRef.current !== token) return;

    setData(mockProfileData);
    setSubscriptions(demoSubscriptions);
    setRawChat(demoRawChat);
    setMediaFiles(mediaFiles);
    setChatList(demoChatList);
    setParticipants(demoParticipants);
    setActiveChatIndex(demoActiveChatIndex);
    setAnalyzedUserId(demoUserId);
    setAnalyzedChatIndex(demoActiveChatIndex);
    setAnalyzedScope('user');
    setDocxBlob(isBlob(record.docxBlob) ? record.docxBlob : null);
    activeReportRef.current = record;
    setActiveReportId(record.id);
    await persistReport(record);
    if (demoLoadRef.current !== token) return;
    setStatus('report');
    navigate('/report');
  };

  const handleFilesSelected = async (fileList) => {
    const allFiles = Array.from(fileList || []);
    const files = allFiles.filter((file) => file && file.name.toLowerCase().endsWith('.json'));
    if (!files.length) {
      setError('Ошибка импорта: выберите JSON-файл экспорта Telegram Desktop (result.json или message*.json).');
      return;
    }

    clearActiveWorkspace();
    setMediaFiles(collectMediaFiles(allFiles));
    setStatus('loading');
    setLoadingView('sources');
    setLoadingStep(`Читаем ${files.length} файл(а/ов)...`);

    try {
      const items = [];
      const parseErrors = [];
      for (let index = 0; index < files.length; index += 1) {
        const file = files[index];
        setLoadingStep(`Разбираем ${index + 1} из ${files.length}: ${file.name}`);
        try {
          const json = await parseExportJson(await file.text());
          items.push({ file, data: json });
        } catch (parseError) {
          parseErrors.push(`Ошибка разбора JSON [${file.name}]: ${formatJsonParseError(parseError)}`);
        }
      }

      const workspace = mergeExports(items);
      const warnings = [...parseErrors, ...workspace.warnings];
      if (!workspace.summary.chats) {
        const details = warnings.length ? ` Детали: ${warnings.join('; ')}` : '';
        throw new Error(`Ошибка импорта: в выбранных JSON не найдено ни одного чата Telegram (нет поля messages или chats.list).${details}`);
      }

      setLoadingStep('Собираем чаты и подписки...');
      let chats = [];
      let subs = [];
      let backendIssue = null;
      try {
        const response = await telegramChats(workspace.rawChat);
        chats = response?.chats ?? [];
        subs = response?.subscriptions ?? [];
      } catch (error) {
        backendIssue = error;
        chats = getChatListLocal(workspace.rawChat);
        subs = getSubscriptionsLocal(workspace.rawChat);
      }
      if (backendIssue) {
        const reason = backendIssue?.message || 'сервер не отвечает';
        warnings.push(`Ошибка подключения к backend: ${reason}. Использован локальный разбор JSON; анализ доступен после запуска backend.`);
      }

      setRawChat(workspace.rawChat);
      setSubscriptions(subs);
      setImportSources(workspace.sources);
      setImportSummary(workspace.summary);
      setChatList(chats);
      setParticipants([]);
      setActiveChatIndex(null);
      if (warnings.length) setError(warnings.join(' · '));

      if (chats.length === 1) {
        setLoadingStep('Проверяем текстовые сообщения и участников...');
        const chatIndex = chats[0].index;
        const chatName = chats[0].name || `Чат ${chatIndex + 1}`;
        const chatTexts = getChatTextMessages(workspace.rawChat, chatIndex);
        if (!chatTexts.length) {
          setError(`Ошибка импорта чата «${chatName}»: нет текстовых сообщений для анализа — служебные сообщения и вложения без подписей не учитываются.`);
          setStatus('idle');
          navigate('/import');
          return;
        }
        const usersList = await loadParticipantsForChat(workspace.rawChat, chatIndex);
        setActiveChatIndex(chatIndex);
        setParticipants(usersList);
        const authorWarning = describeAuthorWarning(workspace.rawChat, chatIndex, usersList);
        if (authorWarning) setError(authorWarning);
        setStatus('picking_user');
        navigate('/search');
        return;
      }

      setStatus('picking_chat');
      navigate('/search');
    } catch (fileError) {
      setError(fileError?.message || 'Ошибка формата файла Telegram JSON. Убедитесь, что это корректный дамп (single-chat или result.json).');
      setStatus('idle');
      navigate('/import');
      console.error(fileError);
    }
  };

  const handleDemoImport = () => {
    void handleFilesSelected(createDemoImportFiles());
  };

  const handleChatSelect = async (chatIndex) => {
    if (busyRef.current || !rawChat) return;
    const chat = chatList.find((item) => item.index === chatIndex);
    const chatName = chat?.name || `Чат ${chatIndex + 1}`;
    if (!getChatTextMessages(rawChat, chatIndex).length) {
      setError(`Ошибка выбора чата «${chatName}»: нет текстовых сообщений для анализа — служебные сообщения и вложения без подписей не учитываются.`);
      return;
    }
    navigate('/search');
    busyRef.current = true;
    setBusyChat(chatIndex);
    setError('');
    try {
      await nextPaint();
      const usersList = await loadParticipantsForChat(rawChat, chatIndex);
      setActiveChatIndex(chatIndex);
      setParticipants(usersList);
      const authorWarning = describeAuthorWarning(rawChat, chatIndex, usersList);
      if (authorWarning) setError(authorWarning);
      setStatus('picking_user');
      navigate('/search');
    } finally {
      busyRef.current = false;
      setBusyChat(null);
    }
  };

  const handleOpenContent = async (target) => {
    if (!rawChat) return;
    const chatIndex = Number.isInteger(target?.chatIndex) ? target.chatIndex : activeChatIndex;
    if (chatIndex === null) return;
    setError('');
    if (chatIndex !== activeChatIndex) {
      setBusyChat(chatIndex);
      try {
        const usersList = await loadParticipantsForChat(rawChat, chatIndex);
        setParticipants(usersList);
      } catch {
        // Переписка открывается и без списка участников.
      } finally {
        setBusyChat(null);
      }
    }
    setActiveChatIndex(chatIndex);
    setPendingSelection(null);
    setCacheInfo(null);
    setStatus('picking_user');
    navigate(contentUrl({ ...target, chatIndex, reportId: target.reportId || activeReportId }));
  };

  const requestAnalysis = async (selection, useCache = true, step = null, reportId = null) => {
    const scope = selection?.scope === 'chat' ? 'chat' : 'user';
    const userId = scope === 'user' ? selection?.userId : null;
    const targetChatIndex = selection?.chatIndex ?? activeChatIndex;
    const scopeName = chatList.find((chat) => chat.index === targetChatIndex)?.name || selection?.name || '';
    const displayName = scope === 'chat' ? scopeName : selection?.name || selection?.userName || '';
    invalidateDocxGeneration(activeReportIdRef.current);
    clearExportResetTimer();
    setDocxBlob(null);
    setExportState({ status: 'idle', format: null, message: '' });
    setError('');
    setStatus('loading');
    setLoadingView('analysis');
    setLoadingStep(step || (useCache
      ? 'Открываем сохранённый профиль...'
      : 'Считаем профиль заново. Это может занять несколько минут...'));
    setAnalysisProgress({
      status: 'starting', stageLabel: 'Готовим сообщения к анализу...', progress: 0, elapsedMs: 0,
    });

    const workspace = {
      rawChat,
      activeChatIndex: targetChatIndex,
      chatList,
      participants,
      subscriptions: scope === 'chat' ? [] : subscriptions,
      importSources,
      importSummary,
      mediaFiles: serializeMediaFiles(mediaFiles),
    };
    const messages = scope === 'chat'
      ? getChatTextMessages(workspace.rawChat, targetChatIndex)
      : getUserMessages(workspace.rawChat, userId, targetChatIndex);
    if (messages.length === 0) {
      setError(scope === 'chat'
        ? `Ошибка анализа чата «${scopeName || chatList.find((item) => item.index === targetChatIndex)?.name || 'Чат'}»: нет текстовых сообщений для анализа — служебные сообщения и вложения без подписей не учитываются.`
        : `Ошибка анализа участника «${displayName || `user:${userId}`}»: нет текстовых сообщений для анализа.`);
      setStatus('picking_user');
      setAnalysisProgress({ status: 'idle', stageLabel: '', progress: 0, elapsedMs: 0 });
      return;
    }

    try {
      await nextPaint();
      const analysis = await telegramAnalyzeWithProgress(
        workspace.rawChat,
        userId,
        displayName,
        targetChatIndex,
        useCache,
        {
          onProgress: (state) => setAnalysisProgress(state),
          computeMode: preferences.computeMode || 'auto',
          scope,
        },
      );
      const result = analysis.profile;
      const initialDocx = jobDocumentBlob(analysis.document);
      if (workspace.subscriptions?.length && !result.subscriptions) {
        result.subscriptions = workspace.subscriptions.slice(0, 12);
      }
      const now = new Date().toISOString();
      const id = reportId || newReportId();
      const record = {
        ...workspace,
        id,
        title: displayName || result.username || (scope === 'chat' ? 'Чат' : `user:${userId}`),
        username: result.username || displayName || (scope === 'chat' ? 'Чат' : `user:${userId}`),
        scopeName,
        createdAt: reportId ? reports.find((item) => item.id === reportId)?.createdAt || now : now,
        updatedAt: now,
        messageCount: result.meta?.processedMessages || messages.length,
        computeMode: result.meta?.computeMode || 'CPU',
        usedCache: Boolean(result.meta?.usedCache),
        analyzedUserId: userId,
        analyzedChatIndex: targetChatIndex,
        analyzedScope: scope,
        data: result,
        docxBlob: initialDocx,
        demo: false,
      };
      setAnalyzedUserId(userId);
      setAnalyzedChatIndex(targetChatIndex);
      setAnalyzedScope(scope);
      setActiveChatIndex(targetChatIndex);
      setData(result);
      setDocxBlob(initialDocx);
      activeReportRef.current = record;
      setActiveReportId(id);
      setPendingSelection(null);
      setCacheInfo(null);
      await persistReport(record);
      setStatus('report');
      navigate('/report');
      if (initialDocx) {
        finishExportState(id, 'docx', 'Итоговый DOCX сформирован вместе с анализом и сохранён в истории.');
      } else if (analysis.documentError) {
        setExportState({
          status: 'error',
          format: 'docx',
          message: `${analysis.documentError}. Нажмите «Скачать» и выберите «Скачать DOCX», чтобы повторить оформление.`,
        });
      } else {
        // Совместимость с сервером предыдущей версии: задача ещё не умела
        // возвращать документ. Для нового backend эта ветка не выполняется.
        void prepareDocx(record, { automatic: true });
      }
    } catch (analysisError) {
      const message = analysisError?.message && !/failed to fetch|networkerror|load failed/i.test(analysisError.message)
        ? analysisError.message
        : `Бэкенд недоступен: не удалось связаться с API (${getApiBaseUrl() || window.location.origin}). Проверьте, что FastAPI запущен (docker compose up или uvicorn на порту 8000), и повторите расчёт.`;
      setError(message);
      if (data) {
        setStatus('report');
        navigate('/report');
      } else {
        setStatus('picking_user');
        navigate('/search');
      }
      console.error(analysisError);
    } finally {
      setAnalysisProgress({ status: 'idle', stageLabel: '', progress: 0, elapsedMs: 0 });
    }
  };

  const analyzeSelection = async (selection) => {
    if (busyRef.current || !rawChat) return;
    busyRef.current = true;
    const chatScope = selection.scope === 'chat';
    if (chatScope) setBusyChat(selection.chatIndex);
    else setBusyUser({ id: selection.userId, name: selection.name, chatIndex: selection.chatIndex });
    setError('');
    setLoadingStep('Проверяем сохранённый профиль...');

    try {
      const targetChatIndex = selection.chatIndex ?? activeChatIndex;
      if (targetChatIndex !== activeChatIndex) {
        const usersList = await loadParticipantsForChat(rawChat, targetChatIndex);
        setActiveChatIndex(targetChatIndex);
        setParticipants(usersList);
        setStatus('picking_user');
      }
      let info = null;
      try {
        info = await telegramCacheStatus(
          rawChat,
          chatScope ? null : selection.userId,
          selection.name,
          targetChatIndex,
          preferences.computeMode || 'auto',
          selection.scope,
        );
      } catch (cacheError) {
        console.warn('Не удалось проверить кэш профиля:', cacheError);
      }
      if (info?.available) {
        setPendingSelection(selection);
        setCacheInfo(info);
        setStatus('cache_choice');
        navigate('/search');
        return;
      }
      await requestAnalysis(
        selection,
        true,
        chatScope ? 'Считаем профиль всего чата. Первый расчёт занимает несколько минут...' : 'Считаем профиль. Первый расчёт занимает несколько минут...',
      );
    } catch (selectionError) {
      setError(selectionError?.message || 'Не удалось открыть чат');
      setStatus(rawChat ? 'picking_user' : 'idle');
    } finally {
      busyRef.current = false;
      setBusyChat(null);
      setBusyUser(null);
    }
  };

  const analyzeSelectedUser = (userId, userName, chatIndex = activeChatIndex) => analyzeSelection({
    scope: 'user', userId, name: userName, chatIndex,
  });

  const analyzeSelectedChat = (chatIndex = activeChatIndex) => {
    if (chatIndex === null || chatIndex === undefined) return;
    const chat = chatList.find((item) => item.index === chatIndex);
    return analyzeSelection({ scope: 'chat', userId: null, name: chat?.name || 'Чат', chatIndex });
  };

  const reanalyzeCurrent = () => {
    if (analyzedChatIndex === null || !activeReportId) return;
    requestAnalysis(
      { scope: analyzedScope, userId: analyzedUserId, name: data?.username, chatIndex: analyzedChatIndex },
      false,
      'Пересчитываем профиль заново. Это может занять несколько минут...',
      activeReportId,
    );
  };

  const handleExport = async (format) => {
    if (!data) return;
    const id = activeReportIdRef.current;
    const record = activeReportRef.current;
    setError('');
    clearExportResetTimer();

    if (record?.demo) {
      setExportState({ status: 'working', format, message: '' });
      try {
        let blob;
        if (format === 'docx') {
          blob = isBlob(record.docxBlob) ? record.docxBlob : docxBlob;
          if (!blob) {
            blob = await telegramReportDocx(data);
            const updated = { ...record, docxBlob: blob };
            activeReportRef.current = updated;
            setDocxBlob(blob);
            await persistReport(updated);
          }
        } else {
          blob = await telegramReportPdf(data);
        }
        const filename = reportFilename(data, format);
        downloadFile(filename, blob);
        finishExportState(id, format, `${filename} — файл готов и отправлен в загрузки браузера`);
      } catch (exportError) {
        const message = exportError.message || 'Не удалось скачать демонстрационный отчёт';
        setExportState({ status: 'error', format, message });
        setError(message);
        console.error('Не удалось подготовить демонстрационный отчёт:', exportError);
      }
      return;
    }

    if (format === 'docx') {
      const saved = isBlob(record?.docxBlob) ? record.docxBlob : docxBlob;
      if (saved) {
        const filename = reportFilename(data, 'docx');
        downloadFile(filename, saved);
        finishExportState(id, 'docx', `${filename} — файл готов и отправлен в загрузки браузера`);
        return;
      }
      // Старый отчёт мог быть сохранён до автоматической генерации. В этом
      // случае файл готовится по нажатию из сохранённого profile payload.
      if (!record || record.demo) return;
      await prepareDocx(record, { download: true });
      return;
    }

    if (!data || record?.demo) return;
    setExportState({ status: 'working', format, message: '' });
    try {
      const blob = await telegramReportPdf(data);
      const filename = reportFilename(data, format);
      downloadFile(filename, blob);
      finishExportState(id, format, `${filename} — файл готов и отправлен в загрузки браузера`);
    } catch (exportError) {
      const message = exportError.message || 'Не удалось скачать отчёт';
      setExportState({ status: 'error', format, message });
      setError(message);
      console.error(exportError);
    }
  };

  const upgradeLegacyDocx = () => {
    const id = activeReportIdRef.current;
    const record = activeReportRef.current;
    if (!id || !record || record.demo || docxPendingRef.current.has(String(id))) return;
    void prepareDocx(record, { automatic: true });
  };

  const handleBackFromReport = () => {
    if (rawChat) {
      setStatus('picking_user');
      navigate('/search');
    } else {
      resetWorkspace();
    }
  };

  const handleSourceClick = async (source) => {
    if (!rawChat || !source || !Number.isInteger(source.chatIndex)) return;
    await handleOpenContent({
      kind: 'conversation',
      chatIndex: source.chatIndex,
      messageId: source.kind === 'message' ? source.messageId : undefined,
      messageIndex: source.kind === 'message' ? source.messageIndex : undefined,
    });
  };

  const contentTarget = parseContentTarget(locationSearch);
  const shellProps = {
    route,
    onNavigate: navigate,
    reportAvailable: Boolean(data),
    reports,
    activeReportId,
    onSelectReport: openReport,
    onDeleteReport: handleDeleteReport,
    historyBusy: status === 'loading',
  };

  if (status !== 'loading') {
    let content;
    // SearchPage остаётся смонтированным на других маршрутах: возврат из
    // /content не теряет запрос, выдачу и временную медиа-сессию.
    const searchPage = rawChat && status !== 'cache_choice' ? (
      <SearchPage
        key={activeReportId || 'workspace'}
        participants={participants}
        chats={chatList}
        activeChatIndex={activeChatIndex}
        rawChat={rawChat}
        mediaFiles={mediaFiles}
        selectedUserId={analyzedChatIndex === activeChatIndex ? analyzedUserId : null}
        selectedChatIndex={analyzedChatIndex}
        analyzedScope={analyzedScope}
        computeMode={preferences.computeMode || 'auto'}
        onChatSelect={handleChatSelect}
        onOpenContent={handleOpenContent}
        onSelect={analyzeSelectedUser}
        onImport={() => navigate('/import')}
        busyUser={busyUser}
        busyChat={busyChat}
      />
    ) : null;

    if (route === '/content') {
      content = (
        <ContentPage
          rawChat={rawChat}
          participants={participants}
          activeChatIndex={activeChatIndex}
          profileData={data}
          analyzedChatIndex={analyzedChatIndex}
          analyzedUserId={analyzedUserId}
          mediaFiles={mediaFiles}
          target={contentTarget}
          onBack={() => navigate('/search')}
          onSearch={() => navigate('/search')}
          onAnalyzeChat={analyzeSelectedChat}
          onAnalyzeParticipant={(person) => analyzeSelectedUser(person.id, person.name, contentTarget.chatIndex ?? activeChatIndex)}
          onOpenContent={handleOpenContent}
          onSourceClear={() => handleOpenContent(contentWithoutSource(contentTarget))}
          onOpenReport={() => navigate('/report')}
          busyChat={busyChat}
        />
      );
    } else if (route === '/report') {
      content = data ? (
        <ReportPage
          key={`${activeReportId}:${data?.meta?.processedMessages || 0}`}
          data={data}
          reportId={activeReportId}
          docxBlob={docxBlob}
          createdAt={reports.find((item) => item.id === activeReportId)?.createdAt || ''}
          onBack={handleBackFromReport}
          onDocxUpgrade={upgradeLegacyDocx}
          onReset={resetWorkspace}
          onExportDocx={docxBlob || (rawChat && analyzedChatIndex !== null) ? () => handleExport('docx') : null}
          onExportPdf={rawChat && analyzedChatIndex !== null ? () => handleExport('pdf') : null}
          exportState={exportState}
          error={error}
          onReanalyze={analyzedChatIndex !== null ? reanalyzeCurrent : null}
          onSourceClick={handleSourceClick}
        />
      ) : (
        <TabEmpty
          title="Профиль не выбран"
          text="Выберите отчёт в боковой панели или импортируйте новый экспорт."
          actionLabel="К импорту"
          onAction={() => navigate('/import')}
        />
      );
    } else if (route === '/settings') {
      content = (
        <SettingsPage
          preferences={preferences}
          onChange={updatePreferences}
          reportCount={reports.length}
          storageInfo={storageInfo}
          storageAvailable={storageAvailable}
          onClearHistory={handleClearHistory}
          computeStatus={computeStatus}
          computeStatusError={computeStatusError}
        />
      );
    } else if (route === '/search') {
      if (status === 'cache_choice' && pendingSelection) {
        const age = formatCacheAge(cacheInfo?.ageSeconds);
        const chatScope = pendingSelection.scope === 'chat';
        content = (
          <section className="a-page cache-page">
            <div className="cache-card">
              <div className="cache-card__avatar">{(cacheInfo?.username || pendingSelection?.name || '?').charAt(0).toUpperCase()}</div>
              <div className="a-eyebrow">Сохранённый результат</div>
              <h1>{chatScope ? 'Профиль чата уже посчитан' : 'Профиль уже посчитан'}</h1>
              <p>{cacheInfo?.username || pendingSelection?.name}{cacheInfo?.messageCount ? ` · ${cacheInfo.messageCount} сообщений` : ''}</p>
              <div className="cache-card__info">
                <span>Создан {formatCacheTime(cacheInfo?.createdAt)}{age ? ` · ${age}` : ''}</span>
                <small>Кэш сервера хранится в памяти. История этого браузера — отдельно.</small>
              </div>
              <div className="cache-card__actions">
                <button className="a-btn a-btn--dark" type="button" onClick={() => requestAnalysis(pendingSelection, true, 'Открываем сохранённый профиль...')}>Открыть из кэша</button>
                <button className="a-btn a-btn--ghost" type="button" onClick={() => requestAnalysis(pendingSelection, false, 'Пересчитываем профиль. Это может занять несколько минут...')}>Пересчитать заново</button>
              </div>
              <button className="cache-card__back" type="button" onClick={() => { setPendingSelection(null); setCacheInfo(null); setStatus('picking_user'); }}>Назад к выбору области</button>
            </div>
          </section>
        );
      } else {
        content = null;
      }
    } else {
      content = (
        <ImportPage
          onFilesSelected={handleFilesSelected}
          onDemoLoad={handleDemoLoad}
          onDemoImport={handleDemoImport}
          onContinue={() => navigate('/search')}
          onError={setError}
          sources={importSources}
          summary={importSummary}
        />
      );
    }

    return (
      <>
        <NotificationBanner message={error} />
        <AppShell {...shellProps}>
          {searchPage ? <div hidden={route !== '/search'}>{searchPage}</div> : null}
          {content}
        </AppShell>
      </>
    );
  }

  if (status === 'loading') {
    const isAnalysis = loadingView === 'analysis';
    const pct = Math.round((analysisProgress.progress || 0) * 100);
    const elapsedSeconds = Math.round((analysisProgress.elapsedMs || 0) / 1000);
    return (
      <AppShell {...shellProps}>
        <section className="a-page loading-page">
          <div className="loading-orbit" aria-hidden="true"><span /><span /><span /></div>
          <div className="a-eyebrow">A-T работает</div>
          <h1>{isAnalysis ? 'Строим профиль' : loadingView === 'report' ? 'Открываем отчёт' : 'Собираем источники'}</h1>
          <p>{isAnalysis && analysisProgress.stageLabel ? analysisProgress.stageLabel : loadingStep}</p>
          {isAnalysis ? (
            <>
              <div className="a-progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow={pct}>
                <span style={{ width: `${Math.max(pct, 2)}%` }} />
              </div>
              <small>{analysisProgress.status === 'queued' ? 'В очереди на расчёт' : `${pct}%`}{elapsedSeconds > 0 ? ` · прошло ${formatElapsed(elapsedSeconds)}` : ''}</small>
              <span className="loading-page__hint">Экран обновляется сам. На большой переписке расчёт занимает несколько минут.</span>
            </>
          ) : null}
        </section>
      </AppShell>
    );
  }

  return null;
}

export default App;
