import { Blob as NodeBlob } from 'node:buffer';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { jobDocumentBlob, telegramReportDocx, telegramReportPdf } from './analyzeClient.js';

const DOCX_TYPE = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';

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

describe('profile document exports', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('requests DOCX from the calculated profile without resending Telegram JSON', async () => {
    const docx = new NodeBlob(['docx'], { type: DOCX_TYPE });
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      blob: async () => docx,
    });
    vi.stubGlobal('fetch', fetchMock);
    const profile = { username: 'Иван', meta: { computeRequested: 'cpu', scope: 'chat' } };

    const result = await telegramReportDocx(profile);

    expect(result).toBe(docx);
    await expect(result.text()).resolves.toBe('docx');
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe('/telegram/report.docx');
    expect(JSON.parse(options.body)).toEqual({ profile });
  });

  it('requests PDF from the same profile payload', async () => {
    const pdf = new NodeBlob(['pdf'], { type: 'application/pdf' });
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, blob: async () => pdf });
    vi.stubGlobal('fetch', fetchMock);
    const profile = { username: 'Иван' };

    await expect(telegramReportPdf(profile)).resolves.toBe(pdf);
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe('/telegram/report.pdf');
    expect(JSON.parse(options.body)).toEqual({ profile });
  });

  it('rejects an empty successful response instead of saving a broken file', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      blob: async () => new NodeBlob([]),
    }));
    await expect(telegramReportDocx({ username: 'Иван' }))
      .rejects.toThrow('пустой DOCX');
  });

  it('decodes the document returned by the analysis job into a Blob', async () => {
    const blob = jobDocumentBlob({
      format: 'docx',
      mimeType: DOCX_TYPE,
      base64: btoa('PK\u0003\u0004document'),
    });
    expect(blob).toBeInstanceOf(Blob);
    expect(blob.type).toBe(DOCX_TYPE);
    await expect(blobText(blob)).resolves.toBe('PK\u0003\u0004document');
    expect(jobDocumentBlob(null)).toBeNull();
    expect(jobDocumentBlob({ format: 'pdf', base64: 'eA==' })).toBeNull();
  });
});
