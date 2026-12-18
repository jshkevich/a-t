import { Blob as NodeBlob } from 'node:buffer';
import { IDBFactory } from 'fake-indexeddb';
import { afterEach, beforeEach, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';

import App from './App.jsx';
import { mockProfileData } from './constants/mockProfileData.js';
import { clearReports, loadReport, saveReport } from './utils/reportStore.js';
import { sourceAnchor } from './utils/reportSources.js';

vi.mock('./components/DocxDocumentPreview.jsx', () => ({
  default: ({ blob, onSourceLink }) => (
    <div role="document" aria-label="Итоговый документ отчёта" data-testid="docx-preview" data-bytes={blob.size}>
      Итоговый DOCX
      <button type="button" onClick={() => onSourceLink(document.body.dataset.sourceAnchor)}>Источник из DOCX</button>
    </div>
  ),
}));

const testIndexedDB = new IDBFactory();
const DOCX_TYPE = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function docxResponse(content) {
  const blob = new NodeBlob([content], { type: DOCX_TYPE });
  return { ok: true, status: 200, blob: async () => blob };
}

function blobText(blob) {
  if (typeof blob?.text === 'function') return blob.text();
  if (typeof blob?.arrayBuffer === 'function') {
    return blob.arrayBuffer().then((buffer) => new TextDecoder().decode(buffer));
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error || new Error('Не удалось прочитать Blob'));
    reader.readAsText(blob);
  });
}

function makeProfile(username = 'Иван') {
  const profile = JSON.parse(JSON.stringify(mockProfileData));
  return {
    ...profile,
    username,
    report: { ...profile.report, summary: `Отчёт: ${username}` },
    meta: {
      ...profile.meta,
      processedMessages: 1,
      computeMode: 'cpu',
      computeRequested: 'cpu',
      scope: 'user',
      usedCache: false,
      riskStatus: 'completed',
      synthetic: false,
    },
  };
}

function exportJson() {
  const json = JSON.stringify({
    name: 'Чат', type: 'personal_chat', id: 1,
    messages: [{ id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'рыбалка у реки' }],
  });
  const file = new File([json], 'message1.json', { type: 'application/json' });
  Object.defineProperty(file, 'text', { value: async () => json });
  return file;
}

function mockDemoFetch(onDocx = () => docxResponse('demo docx')) {
  const fetchMock = vi.fn((url) => {
    const path = String(url);
    if (path.endsWith('/models/status')) {
      return Promise.resolve(jsonResponse({ compute: { mode: 'cpu', device: 'cpu' } }));
    }
    if (path.endsWith('/telegram/report.docx')) {
      return Promise.resolve().then(onDocx);
    }
    return Promise.resolve(jsonResponse({}));
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

function mockAnalysisFetch(onDocx, jobExtra = {}) {
  const fetchMock = vi.fn((url) => {
    const path = String(url);
    if (path.endsWith('/models/status')) {
      return Promise.resolve(jsonResponse({ compute: { mode: 'cpu', device: 'cpu' } }));
    }
    if (path.endsWith('/telegram/chats')) {
      return Promise.resolve(jsonResponse({ chats: [{ index: 0, name: 'Чат', type: 'personal_chat', textMessageCount: 1 }], subscriptions: [] }));
    }
    if (path.endsWith('/telegram/participants')) {
      return Promise.resolve(jsonResponse({ participants: [{ id: 'u1', name: 'Иван', messageCount: 1 }] }));
    }
    if (path.endsWith('/telegram/cache-status')) {
      return Promise.resolve(jsonResponse({ available: false }));
    }
    if (path.endsWith('/telegram/analyze-job')) {
      return Promise.resolve(jsonResponse({ jobId: 'job-1' }));
    }
    if (path.endsWith('/telegram/analyze-job/job-1')) {
      return Promise.resolve(jsonResponse({ status: 'done', stage: 'done', progress: 1, profile: makeProfile(), ...jobExtra }));
    }
    if (path.endsWith('/telegram/report.docx')) {
      return Promise.resolve().then(onDocx);
    }
    return Promise.resolve(jsonResponse({}));
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

async function startParticipantAnalysis(container) {
  fireEvent.change(container.querySelector('input[accept=".json,application/json"]'), { target: { files: [exportJson()] } });
  fireEvent.click(await screen.findByRole('button', { name: /Пользователи/ }));
  const personCard = (await screen.findAllByText('Иван')).map((node) => node.closest('button')).find(Boolean);
  expect(personCard).toBeTruthy();
  fireEvent.click(personCard);
  fireEvent.click(await screen.findByRole('button', { name: /Профиль участника/ }));
}

async function waitForCalculatedReport() {
  await waitFor(() => {
    expect(
      screen.queryByRole('document', { name: 'Итоговый документ отчёта' })
      || screen.queryByRole('heading', { name: /ПСИХОЛОГИЧЕСКИЙ/ }),
    ).toBeTruthy();
  }, { timeout: 5000 });
  return screen.queryByRole('document', { name: 'Итоговый документ отчёта' })
    || screen.queryByRole('heading', { name: /ПСИХОЛОГИЧЕСКИЙ/ });
}

function historyRecord(id, username, extra = {}) {
  const rawChat = {
    name: 'Чат', type: 'personal_chat', id: 1,
    messages: [{ id: 1, type: 'message', from: username, from_id: 'u1', date: '2026-11-24T10:00:00', text: 'сообщение' }],
  };
  return {
    id,
    title: username,
    username,
    createdAt: '2026-11-24T10:00:00.000Z',
    updatedAt: '2026-11-24T10:01:00.000Z',
    messageCount: 1,
    computeMode: 'cpu',
    usedCache: false,
    rawChat,
    data: makeProfile(username),
    chatList: [{ index: 0, name: 'Чат', type: 'personal_chat', textMessageCount: 1 }],
    participants: [{ id: 'u1', name: username, messageCount: 1 }],
    activeChatIndex: 0,
    analyzedUserId: 'u1',
    analyzedChatIndex: 0,
    analyzedScope: 'user',
    demo: false,
    ...extra,
  };
}

describe('App smoke and automatic DOCX tests', () => {
  beforeEach(async () => {
    localStorage.clear();
    window.history.replaceState({}, '', '/import');
    document.documentElement.dataset.theme = 'light';
    vi.stubGlobal('indexedDB', testIndexedDB);
    // fake-indexeddb structured-clones Node Blob корректно; jsdom Blob в этом
    // тестовом окружении превращается в пустой объект.
    vi.stubGlobal('Blob', NodeBlob);
    await clearReports();
    Object.defineProperty(URL, 'createObjectURL', { configurable: true, writable: true, value: vi.fn(() => 'blob:report') });
    Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, writable: true, value: vi.fn() });
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('renders import page and settings navigation', () => {
    render(<App />);
    expect(screen.getAllByText('A-T').length).toBeGreaterThan(0);
    expect(screen.getByText(/Выберите экспорт Telegram или целую папку/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Выбрать файлы/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Выбрать папку/ })).toBeInTheDocument();
    expect(document.querySelector('input[webkitdirectory]')).not.toHaveAttribute('accept');
    expect(screen.getAllByRole('button', { name: 'Настройки' }).length).toBeGreaterThan(0);
    const importButton = screen.getAllByRole('button', { name: /Импорт/ })
      .find((button) => button.classList.contains('a-nav__item--import'));
    expect(importButton.closest('.a-sidebar__bottom')).not.toBeNull();
    expect(importButton).toHaveClass('a-nav__item--import');
    expect(screen.queryByText('РАБОЧЕЕ ПРОСТРАНСТВО')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Новый анализ' })).not.toBeInTheDocument();
  });

  it('shows the exported synthetic DOCX and keeps each report separate', async () => {
    const fetchMock = mockDemoFetch();
    render(<App />);
    fireEvent.click(screen.getByText(/Открыть синтетический демо-профиль/));
    expect(await screen.findByRole('document', { name: 'Итоговый документ отчёта' }, { timeout: 3000 })).toBeInTheDocument();
    expect(screen.getByTestId('docx-preview')).toHaveAttribute('data-bytes', String('demo docx'.length));
    expect(screen.getByText(/Синтетический демонстрационный профиль/)).toBeInTheDocument();
    expect(screen.getByRole('navigation', { name: 'Основная навигация' })).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'История отчётов' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Редактировать/ })).not.toBeInTheDocument();
    expect(screen.queryByRole('textbox', { name: 'Текст отчёта' })).not.toBeInTheDocument();
    expect(screen.queryByText(/ОСНОВНЫЕ ПОКАЗАТЕЛИ/)).not.toBeInTheDocument();
    expect(screen.queryByText(/АНАЛИТИЧЕСКАЯ ЗАМЕТКА/)).not.toBeInTheDocument();
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(1);
    const firstId = localStorage.getItem('a-t:active-report');
    expect((await loadReport(firstId)).docxBlob.size).toBe('demo docx'.length);

    fireEvent.click(screen.getAllByRole('button', { name: /Импорт/ })[0]);
    fireEvent.click(screen.getByText(/Открыть синтетический демо-профиль/));
    await screen.findByRole('document', { name: 'Итоговый документ отчёта' }, { timeout: 3000 });
    await waitFor(() => expect(screen.getAllByTitle('Дмитрий Ковалёв')).toHaveLength(2));
    expect(localStorage.getItem('a-t:active-report')).not.toBe(firstId);
  });

  it('opens an exact demo source from the exported DOCX and returns to the synthetic search workspace', async () => {
    mockDemoFetch();
    render(<App />);
    fireEvent.click(screen.getByText(/Открыть синтетический демо-профиль/));
    await waitForCalculatedReport();
    document.body.dataset.sourceAnchor = sourceAnchor('communication.profanity');
    fireEvent.click(screen.getByRole('button', { name: 'Источник из DOCX' }));
    expect((await screen.findAllByText('Чёрт, опять тест упал на пустом наборе данных.'))[0]).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Назад к поиску' }));
    expect(await screen.findByRole('textbox', { name: 'Поиск по экспорту' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Переписки/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Медиа/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Данные/ })).toBeInTheDocument();
  });

  it('loads the synthetic export through the regular import path', async () => {
    const fetchMock = vi.fn((url) => {
      const path = String(url);
      if (path.endsWith('/models/status')) return Promise.resolve(jsonResponse({ compute: { mode: 'cpu', device: 'cpu' } }));
      if (path.endsWith('/telegram/chats')) return Promise.resolve(jsonResponse({
        chats: [{ index: 0, id: 'chat-100', name: 'Дмитрий Ковалёв', type: 'personal_chat', textMessageCount: 73 }],
        subscriptions: [],
      }));
      if (path.endsWith('/telegram/participants')) return Promise.resolve(jsonResponse({
        participants: [{ id: 'u100', name: 'Дмитрий Ковалёв', messageCount: 73 }],
      }));
      if (path.endsWith('/telegram/media-capabilities')) return Promise.resolve(jsonResponse({ enabled: false }));
      if (path.endsWith('/telegram/link-preview')) return Promise.resolve(jsonResponse({ status: 'unsupported' }));
      return Promise.resolve(jsonResponse({}));
    });
    vi.stubGlobal('fetch', fetchMock);
    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: /Загрузить демо-экспорт/ }));
    expect(await screen.findByRole('textbox', { name: 'Поиск по экспорту' })).toBeInTheDocument();
    expect((await screen.findAllByText('Дмитрий Ковалёв'))[0]).toBeInTheDocument();
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith('/telegram/chats'))).toBe(true);
  });

  it('switches to the Telegram dark theme from settings', () => {
    render(<App />);
    fireEvent.click(screen.getAllByRole('button', { name: /Настройки/ })[0]);
    fireEvent.click(screen.getByRole('button', { name: /Тёмная/ }));
    expect(document.documentElement.dataset.theme).toBe('dark');
    fireEvent.click(screen.getByRole('button', { name: /Светлая/ }));
    expect(document.documentElement.dataset.theme).toBe('light');
  });

  it('moves settings to the bottom and offers a real compute choice', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({
      compute: { mode: 'cuda', device: 'cuda', gpu: 'NVIDIA Test', vramTotalMB: 6144 },
    }));
    render(<App />);
    const settingsButton = screen.getAllByRole('button', { name: /Настройки/ })[0];
    expect(settingsButton.closest('.a-sidebar__bottom')).not.toBeNull();
    expect(screen.queryByText('Локальный анализ')).not.toBeInTheDocument();
    const navigation = screen.getByRole('navigation', { name: 'Основная навигация' });
    expect(within(navigation).queryByRole('button', { name: /Настройки/ })).not.toBeInTheDocument();

    fireEvent.click(settingsButton);
    expect(await screen.findByText('Сервер: GPU')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /CPU.*Совместимый режим/ }));
    expect(JSON.parse(localStorage.getItem('a-t:preferences')).computeMode).toBe('cpu');
    expect(screen.getByRole('button', { name: /CPU.*Совместимый режим/ })).toHaveAttribute('aria-pressed', 'true');
  });

  it('keeps the last search result when returning from content', async () => {
    const fetchMock = vi.fn((url) => {
      const path = String(url);
      const body = path.endsWith('/models/status')
        ? { compute: { mode: 'cpu', device: 'cpu' } }
        : path.endsWith('/telegram/chats')
          ? { chats: [{ index: 0, name: 'Чат', type: 'personal_chat', textMessageCount: 1 }], subscriptions: [] }
          : path.endsWith('/telegram/participants')
            ? { participants: [{ id: 'u1', name: 'Иван', messageCount: 1 }] }
            : {
                hits: [{ kind: 'text', author: 'Иван', message: 'рыбалка у реки', messageId: 1, messageIndex: 0, chatIndex: 0, sources: ['semantic'] }],
                total: 1, returned: 1, mode: 'auto',
              };
      return Promise.resolve(jsonResponse(body));
    });
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    fireEvent.change(container.querySelector('input[accept=".json,application/json"]'), { target: { files: [exportJson()] } });

    const input = await screen.findByRole('textbox', { name: 'Поиск по экспорту' });
    fireEvent.change(input, { target: { value: 'рыбалка' } });
    expect(await screen.findByText('рыбалка у реки')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Открыть в переписке' }));
    expect(await screen.findByRole('button', { name: 'Назад к поиску' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Назад к поиску' }));

    expect(await screen.findByRole('textbox', { name: 'Поиск по экспорту' })).toHaveValue('рыбалка');
    expect(await screen.findByText('рыбалка у реки')).toBeInTheDocument();
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/search'))).toHaveLength(1);
  });

  it('shows the DOCX returned by the analysis job, persists it and reuses it after reload', async () => {
    const document = {
      format: 'docx',
      mimeType: DOCX_TYPE,
      base64: btoa('saved docx'),
    };
    const fetchMock = mockAnalysisFetch(() => docxResponse('unexpected extra request'), { document });
    const { container, unmount } = render(<App />);
    await startParticipantAnalysis(container);

    await waitForCalculatedReport();
    expect(screen.getByTestId('docx-preview')).toHaveAttribute('data-bytes', String('saved docx'.length));
    expect(screen.getByText(/Итоговый DOCX сформирован вместе с анализом/)).toBeInTheDocument();
    expect(URL.createObjectURL).not.toHaveBeenCalled();
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(0);

    const reportId = localStorage.getItem('a-t:active-report');
    const saved = await loadReport(reportId);
    expect(saved.docxBlob).toBeTruthy();
    expect(saved.docxBlob.size).toBe('saved docx'.length);
    expect(saved.docxBlob.type).toBe(DOCX_TYPE);

    unmount();
    window.history.replaceState({}, '', '/report');
    URL.createObjectURL.mockClear();
    render(<App />);
    await waitForCalculatedReport();
    expect(screen.getByTestId('docx-preview')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Скачать' }));
    fireEvent.click(screen.getByRole('menuitem', { name: /Скачать DOCX/ }));

    await waitFor(() => expect(URL.createObjectURL).toHaveBeenCalledTimes(1));
    const downloaded = URL.createObjectURL.mock.calls[0][0];
    expect(downloaded.size).toBe('saved docx'.length);
    expect(downloaded.type).toBe(DOCX_TYPE);
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(0);
  }, 10000);

  it('keeps the report visible after document failure and retries from the saved profile', async () => {
    const fetchMock = mockAnalysisFetch(() => docxResponse('retry docx'), { documentError: 'DOCX временно недоступен' });
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const { container } = render(<App />);
    await startParticipantAnalysis(container);

    await waitForCalculatedReport();
    expect(await screen.findByText(/DOCX временно недоступен.*Нажмите «Скачать» и выберите «Скачать DOCX»/)).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /ПСИХОЛОГИЧЕСКИЙ/ })).toBeInTheDocument();
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(0);

    fireEvent.click(screen.getByRole('button', { name: 'Скачать' }));
    fireEvent.click(screen.getByRole('menuitem', { name: /Скачать DOCX/ }));
    expect(await screen.findByText(/report_Иван\.docx — файл готов/)).toBeInTheDocument();
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(1);
    const body = JSON.parse(fetchMock.mock.calls.find(([url]) => String(url).endsWith('/telegram/report.docx'))[1].body);
    expect(body.profile.username).toBe('Иван');
    expect(body.chat).toBeUndefined();
    await expect(blobText((await loadReport(localStorage.getItem('a-t:active-report'))).docxBlob)).resolves.toBe('retry docx');
  }, 10000);

  it('generates a missing DOCX for an old payload only when requested', async () => {
    await saveReport(historyRecord('old-report', 'Иван'));
    localStorage.setItem('a-t:active-report', 'old-report');
    window.history.replaceState({}, '', '/report');
    const fetchMock = mockAnalysisFetch(() => docxResponse('legacy docx'));
    render(<App />);

    await waitForCalculatedReport();
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(0);
    fireEvent.click(screen.getByRole('button', { name: 'Скачать' }));
    fireEvent.click(screen.getByRole('menuitem', { name: /Скачать DOCX/ }));

    expect(await screen.findByText(/report_Иван\.docx — файл готов/)).toBeInTheDocument();
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(1);
    await expect(blobText((await loadReport('old-report')).docxBlob)).resolves.toBe('legacy docx');
  });

  it('keeps the demo usable after DOCX failure and retries from the download button', async () => {
    let attempts = 0;
    const fetchMock = mockDemoFetch(() => {
      attempts += 1;
      return attempts === 1
        ? Promise.reject(new Error('DOCX временно недоступен'))
        : docxResponse('retry demo docx');
    });
    vi.spyOn(console, 'error').mockImplementation(() => {});
    render(<App />);
    fireEvent.click(screen.getByText(/Открыть синтетический демо-профиль/));

    await waitForCalculatedReport();
    expect(screen.getByRole('heading', { name: /ПСИХОЛОГИЧЕСКИЙ/ })).toBeInTheDocument();
    expect((await screen.findAllByText(/DOCX временно недоступен.*Показана текстовая версия/)).length).toBeGreaterThan(0);
    fireEvent.click(screen.getByRole('button', { name: 'Скачать' }));
    fireEvent.click(await screen.findByRole('menuitem', { name: /Скачать DOCX/ }));
    expect(await screen.findByRole('document', { name: 'Итоговый документ отчёта' })).toBeInTheDocument();
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(2);
    await expect(blobText((await loadReport(localStorage.getItem('a-t:active-report'))).docxBlob)).resolves.toBe('retry demo docx');
  });

  it('prepares the demo DOCX for preview and reuses the same file for download', async () => {
    const fetchMock = mockDemoFetch();
    render(<App />);
    fireEvent.click(screen.getByText(/Открыть синтетический демо-профиль/));

    await waitForCalculatedReport();
    const download = screen.getByRole('button', { name: 'Скачать' });
    expect(download).toBeEnabled();
    expect(screen.getByTestId('docx-preview')).toHaveAttribute('data-bytes', String('demo docx'.length));
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(1);
    URL.createObjectURL.mockClear();
    fireEvent.click(download);
    fireEvent.click(await screen.findByRole('menuitem', { name: /Скачать DOCX/ }));
    // Скрытая поисковая страница демо может параллельно создавать object URL
    // для вложений. Проверяем именно скачанный DOCX, а не общее число URL.
    await waitFor(() => expect(URL.createObjectURL.mock.calls.some(([blob]) => (
      blob?.size === 'demo docx'.length && blob?.type === DOCX_TYPE
    ))).toBe(true));
    const downloaded = URL.createObjectURL.mock.calls.find(([blob]) => (
      blob?.size === 'demo docx'.length && blob?.type === DOCX_TYPE
    ))[0];
    await expect(blobText(downloaded)).resolves.toBe('demo docx');
    expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/telegram/report.docx'))).toHaveLength(1);
    const saved = await loadReport(localStorage.getItem('a-t:active-report'));
    await expect(blobText(saved.docxBlob)).resolves.toBe('demo docx');
  });

  it('imports a group JSON without from_id/username and keeps «Профиль чата» available', async () => {
    const groupJson = JSON.stringify({
      name: 'Рабочая группа',
      type: 'supergroup',
      id: 55,
      messages: [
        { id: 1, type: 'message', from: 'Иван', date: '2026-11-24T10:00:00', text: 'привет группе' },
      ],
    });
    const file = new File([groupJson], 'message1.json', { type: 'application/json' });
    Object.defineProperty(file, 'text', { value: async () => groupJson });
    const fetchMock = vi.fn((url) => {
      const path = String(url);
      if (path.endsWith('/models/status')) return Promise.resolve(jsonResponse({ compute: { mode: 'cpu', device: 'cpu' } }));
      if (path.endsWith('/telegram/chats')) {
        return Promise.resolve(jsonResponse({
          chats: [{ index: 0, name: 'Рабочая группа', type: 'supergroup', textMessageCount: 1 }],
          subscriptions: [{ index: 0, name: 'Рабочая группа', type: 'supergroup', messageCount: 1 }],
        }));
      }
      if (path.endsWith('/telegram/participants')) {
        return Promise.resolve(jsonResponse({ participants: [{ id: 'name:иван', name: 'Иван', messageCount: 1 }] }));
      }
      if (path.endsWith('/telegram/media-capabilities')) return Promise.resolve(jsonResponse({ enabled: false }));
      return Promise.resolve(jsonResponse({}));
    });
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    fireEvent.change(container.querySelector('input[accept=".json,application/json"]'), { target: { files: [file] } });

    expect(await screen.findByRole('textbox', { name: 'Поиск по экспорту' })).toBeInTheDocument();
    expect(await screen.findByText(/нет from_id\/username/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /^Группы/ }));
    const chatCard = container.querySelector('.board-card--chat');
    expect(chatCard).toBeTruthy();
    fireEvent.click(chatCard);
    expect(await screen.findByRole('button', { name: /Профиль чата/ })).toBeInTheDocument();
  });

  it('shows an explicit backend-unavailable error when the API returns 502', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.resolve(new Response('Bad Gateway', { status: 502 }))));
    render(<App />);
    expect(await screen.findByRole('alert')).toHaveTextContent('Бэкенд недоступен (502 Bad Gateway)');
    expect(screen.getByRole('alert')).toHaveTextContent('docker compose up или uvicorn на порту 8000');
  });
});
