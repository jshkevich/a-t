import { Blob as NodeBlob } from 'node:buffer';
import { IDBFactory } from 'fake-indexeddb';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

let store;

async function blobText(blob) {
  return blob.text();
}

async function putLegacyPayload(payload) {
  const db = await new Promise((resolve, reject) => {
    const request = indexedDB.open('a-t-report-history', 2);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  const transaction = db.transaction('payloads', 'readwrite');
  transaction.objectStore('payloads').put(payload);
  await new Promise((resolve, reject) => {
    transaction.oncomplete = resolve;
    transaction.onerror = () => reject(transaction.error);
    transaction.onabort = () => reject(transaction.error);
  });
  db.close();
}

describe('report history metadata and DOCX payload', () => {
  beforeEach(async () => {
    vi.resetModules();
    vi.stubGlobal('indexedDB', new IDBFactory());
    localStorage.clear();
    store = await import('./reportStore.js');
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('creates separate identifiers', () => {
    expect(store.newReportId()).not.toBe(store.newReportId());
  });

  it('keeps payload and DOCX Blob out of sidebar metadata', () => {
    const meta = store.reportMeta({
      id: 'r1',
      title: 'Иван',
      username: 'Иван',
      createdAt: '2026-11-24T10:00:00Z',
      updatedAt: '2026-11-24T10:01:00Z',
      messageCount: 12,
      rawChat: { chats: { list: [] } },
      data: { username: 'Иван' },
      docxBlob: new NodeBlob(['docx']),
      scopeName: 'Рабочая группа',
      analyzedScope: 'chat',
      analyzedUserId: null,
      analyzedChatIndex: 2,
      activeChatIndex: 2,
      chatList: [{ index: 0 }, { index: 2 }],
    });

    expect(meta).toMatchObject({ id: 'r1', title: 'Иван', messageCount: 12, hasRawChat: true, scopeName: 'Рабочая группа', analyzedScope: 'chat', analyzedChatIndex: 2, analyzedUserId: null, chatIndexes: [0, 2] });
    expect(meta).not.toHaveProperty('rawChat');
    expect(meta).not.toHaveProperty('data');
    expect(meta).not.toHaveProperty('docxBlob');
  });

  it('persists a DOCX Blob per report without mixing payloads', async () => {
    const first = new NodeBlob(['first docx'], { type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' });
    const second = new NodeBlob(['second docx'], { type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' });
    await store.saveReport({ id: 'r1', title: 'Иван', data: { username: 'Иван' }, docxBlob: first });
    await store.saveReport({ id: 'r2', title: 'Мария', data: { username: 'Мария' }, docxBlob: second });

    const rows = await store.listReports();
    expect(rows).toHaveLength(2);
    expect(rows.every((row) => !('docxBlob' in row))).toBe(true);

    const loadedFirst = await store.loadReport('r1');
    const loadedSecond = await store.loadReport('r2');
    expect(loadedFirst.docxBlob).toBeInstanceOf(NodeBlob);
    expect(loadedSecond.docxBlob).toBeInstanceOf(NodeBlob);
    await expect(blobText(loadedFirst.docxBlob)).resolves.toBe('first docx');
    await expect(blobText(loadedSecond.docxBlob)).resolves.toBe('second docx');
  });

  it('replaces only the DOCX of the report being updated', async () => {
    await store.saveReport({ id: 'r1', title: 'Иван', data: { username: 'Иван' }, docxBlob: new NodeBlob(['old']) });
    await store.saveReport({ id: 'r2', title: 'Мария', data: { username: 'Мария' }, docxBlob: new NodeBlob(['other']) });
    await store.saveReport({ id: 'r1', title: 'Иван', data: { username: 'Иван' }, docxBlob: new NodeBlob(['new']) });

    await expect(blobText((await store.loadReport('r1')).docxBlob)).resolves.toBe('new');
    await expect(blobText((await store.loadReport('r2')).docxBlob)).resolves.toBe('other');
  });

  it('loads an old payload that has no docxBlob property', async () => {
    await store.saveReport({ id: 'old', title: 'Старый', data: { username: 'Старый' } });
    await putLegacyPayload({ id: 'old', data: { username: 'Старый' }, rawChat: { messages: [] } });

    const loaded = await store.loadReport('old');
    expect(loaded?.data).toEqual({ username: 'Старый' });
    expect(loaded?.rawChat).toEqual({ messages: [] });
    expect(loaded?.docxBlob).toBeUndefined();
  });

  it('removes the DOCX payload with one report and keeps other reports', async () => {
    await store.saveReport({ id: 'r1', title: 'Иван', data: { username: 'Иван' }, docxBlob: new NodeBlob(['first']) });
    await store.saveReport({ id: 'r2', title: 'Мария', data: { username: 'Мария' }, docxBlob: new NodeBlob(['second']) });

    await store.deleteReport('r1');

    await expect(store.loadReport('r1')).resolves.toBeNull();
    await expect(blobText((await store.loadReport('r2')).docxBlob)).resolves.toBe('second');
  });

  it('removes every DOCX payload when history is cleared', async () => {
    await store.saveReport({ id: 'r1', title: 'Иван', data: { username: 'Иван' }, docxBlob: new NodeBlob(['first']) });
    await store.saveReport({ id: 'r2', title: 'Мария', data: { username: 'Мария' }, docxBlob: new NodeBlob(['second']) });

    await store.clearReports();

    await expect(store.loadReport('r1')).resolves.toBeNull();
    await expect(store.loadReport('r2')).resolves.toBeNull();
    await expect(store.listReports()).resolves.toEqual([]);
  });

  it('restores the exact report for a direct content link and never falls back to another export', () => {
    const reports = [
      { id: 'r1', hasRawChat: true, analyzedChatIndex: 0, chatIndexes: [0] },
      { id: 'r2', hasRawChat: true, analyzedChatIndex: 0, chatIndexes: [0] },
    ];
    expect(store.reportForContentTarget(reports, { reportId: 'r2', chatIndex: 0 }, 'r1')).toBe(reports[1]);
    expect(store.reportForContentTarget(reports, { reportId: 'missing', chatIndex: 0 }, 'r1')).toBeNull();
    expect(store.reportForContentTarget(reports, { chatIndex: 0 }, 'r2')).toBe(reports[1]);
    expect(store.reportForContentTarget(reports, { chatIndex: 0 }, null)).toBeNull();
    expect(store.reportForContentTarget([reports[0]], { chatIndex: 0 }, null)).toBe(reports[0]);
  });

  it('removes editable report text when one report is deleted', async () => {
    localStorage.setItem('a-t:report-text:r1:Иван:12', 'секретный текст');
    localStorage.setItem('a-t:report-text:r2:Мария:4', 'чужой текст');
    await store.deleteReport('r1');
    expect(localStorage.getItem('a-t:report-text:r1:Иван:12')).toBeNull();
    expect(localStorage.getItem('a-t:report-text:r2:Мария:4')).toBe('чужой текст');
  });

  it('removes every editable report text when history is cleared', async () => {
    localStorage.setItem('a-t:report-text:r1:Иван:12', 'секретный текст');
    localStorage.setItem('a-t:report-text:r2:Мария:4', 'чужой текст');
    localStorage.setItem('a-t:active-report', 'r1');
    await store.clearReports();
    expect(localStorage.getItem('a-t:report-text:r1:Иван:12')).toBeNull();
    expect(localStorage.getItem('a-t:report-text:r2:Мария:4')).toBeNull();
    expect(localStorage.getItem('a-t:active-report')).toBe('r1');
  });

  it('returns an empty list when browser storage is unavailable', async () => {
    vi.stubGlobal('indexedDB', undefined);
    await expect(store.listReports()).resolves.toEqual([]);
  });
});
