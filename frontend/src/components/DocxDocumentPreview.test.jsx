import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import DocxDocumentPreview from './DocxDocumentPreview.jsx';

vi.mock('docx-preview', () => ({}));

afterEach(() => {
  delete globalThis.docx;
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function rect(top, width = 800, height = 1000) {
  return { top, left: 0, right: width, bottom: top + height, width, height, x: 0, y: top, toJSON: () => ({}) };
}

describe('DocxDocumentPreview', () => {
  it('keeps text sources at the bottom and moves source links into the page margin', async () => {
    let markerTop = 140;
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function mockRect() {
      if (this.classList?.contains('docx-source-anchor')) return rect(markerTop);
      if (this.classList?.contains('a-t-docx')) return rect(20);
      return rect(0);
    });
    const renderAsync = vi.fn(async (_blob, body) => {
      const page = document.createElement('section');
      page.className = 'a-t-docx';
      const fact = document.createElement('p');
      const link = document.createElement('a');
      link.href = '#src_test';
      link.textContent = 'Источник';
      fact.append('Пол: мужской', link);
      const table = document.createElement('table');
      table.innerHTML = '<tr><td>Признак</td><td>Значение</td></tr>';
      const image = document.createElement('img');
      const sourcesHeading = document.createElement('p');
      sourcesHeading.textContent = 'Источники';
      const sourceRow = document.createElement('p');
      sourceRow.textContent = 'summary: Чат №0, сообщений: 3';
      const sourceNote = document.createElement('p');
      sourceNote.textContent = 'Координаты без цитат.';
      page.append(fact, table, image, sourcesHeading, sourceRow, sourceNote);
      body.append(page);
    });
    globalThis.docx = { renderAsync };
    const onSourceLink = vi.fn();
    const blob = new Blob(['docx']);

    render(<DocxDocumentPreview blob={blob} onSourceLink={onSourceLink} />);

    await waitFor(() => expect(renderAsync).toHaveBeenCalledTimes(1));
    expect(renderAsync.mock.calls[0][0]).toBe(blob);
    expect(renderAsync.mock.calls[0][3]).toMatchObject({
      className: 'a-t-docx',
      useBase64URL: true,
      renderAltChunks: false,
    });
    expect(screen.getByRole('columnheader', { name: 'Признак' })).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /сообщения по часам/ })).toBeInTheDocument();
    expect(screen.getByText('summary: Чат №0, сообщений: 3')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Источники', level: 2 })).toBeInTheDocument();
    expect(screen.queryByLabelText('Источники отчёта')).not.toBeInTheDocument();
    const link = screen.getByRole('link', { name: 'Источник' });
    await waitFor(() => expect(link).toHaveClass('docx-margin-source'));
    expect(link.parentElement).toHaveClass('a-t-docx');
    expect(link).toHaveStyle({ top: '120px' });
    expect(link.parentElement.querySelector('.docx-source-anchor')).toBeInTheDocument();
    fireEvent.click(link);
    expect(onSourceLink).toHaveBeenCalledWith('src_test');

    markerTop = 180;
    window.dispatchEvent(new Event('resize'));
    expect(link).toHaveStyle({ top: '160px' });
    expect(renderAsync).toHaveBeenCalledTimes(1);
  });

  it('repositions margin links when a page changes size', async () => {
    let markerTop = 140;
    let resize = null;
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function mockRect() {
      if (this.classList?.contains('docx-source-anchor')) return rect(markerTop);
      if (this.classList?.contains('a-t-docx')) return rect(20);
      return rect(0);
    });
    vi.stubGlobal('ResizeObserver', class {
      constructor(callback) { resize = callback; }
      observe() {}
      disconnect() {}
    });
    globalThis.docx = {
      renderAsync: vi.fn(async (_blob, body) => {
        const page = document.createElement('section');
        page.className = 'a-t-docx';
        const fact = document.createElement('p');
        const link = document.createElement('a');
        link.href = '#src_summary';
        link.textContent = 'Источник';
        fact.append(link);
        page.append(fact);
        body.append(page);
      }),
    };
    render(<DocxDocumentPreview blob={new Blob(['docx'])} />);

    const link = await screen.findByRole('link', { name: 'Источник' });
    expect(link).toHaveStyle({ top: '120px' });
    markerTop = 210;
    act(() => resize?.());
    expect(link).toHaveStyle({ top: '190px' });
  });

  it('removes legacy method notes from an old DOCX and requests a fresh document', async () => {
    globalThis.docx = {
      renderAsync: vi.fn(async (_blob, body) => {
        const page = document.createElement('section');
        page.className = 'a-t-docx';
        const fact = document.createElement('p');
        fact.textContent = 'Возраст: 30–35 лет';
        for (const label of ['Источник возраста:', 'Источник занятости:', 'Метод определения места:']) {
          const note = document.createElement('p');
          note.textContent = `${label} старое значение`;
          const link = document.createElement('a');
          link.href = '#src_legacy';
          link.textContent = 'Источник';
          note.append(link);
          page.append(note);
        }
        page.append(fact);
        body.append(page);
      }),
    };
    const onLegacyDocument = vi.fn();
    render(<DocxDocumentPreview blob={new Blob(['old docx'])} onLegacyDocument={onLegacyDocument} />);

    await waitFor(() => expect(onLegacyDocument).toHaveBeenCalledTimes(1));
    expect(screen.queryByText(/Источник возраста:/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Источник занятости:/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Метод определения места:/)).not.toBeInTheDocument();
    expect(screen.getByText('Возраст: 30–35 лет')).toBeInTheDocument();
    expect(document.querySelector('a[href="#src_legacy"]')).not.toBeInTheDocument();
  });

  it('shows a retryable text fallback when the browser cannot render the DOCX', async () => {
    globalThis.docx = { renderAsync: vi.fn().mockRejectedValue(new Error('broken docx')) };
    const onFallback = vi.fn();
    render(<DocxDocumentPreview blob={new Blob(['docx'])} onFallback={onFallback} />);

    expect(await screen.findByRole('alert')).toHaveTextContent('Не удалось показать документ');
    fireEvent.click(screen.getByRole('button', { name: 'Показать текстовую версию' }));
    expect(onFallback).toHaveBeenCalledTimes(1);
  });
});
