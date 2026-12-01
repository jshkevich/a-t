import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { mockProfileData } from '../../constants/mockProfileData.js';
import ReportPage from './ReportPage.jsx';
import { sourceAnchor } from '../../utils/reportSources.js';

vi.mock('../DocxDocumentPreview.jsx', () => ({
  default: ({ blob, onSourceLink, onLegacyDocument }) => (
    <div data-testid="docx-preview" data-bytes={blob.size}>
      <button type="button" onClick={() => onSourceLink(document.body.dataset.sourceAnchor)}>Источник из DOCX</button>
      <button type="button" onClick={onLegacyDocument}>Устаревший DOCX</button>
    </div>
  ),
}));

describe('report source navigation', () => {
  it('renders a source link for a generated fact and opens its message', () => {
    const onSourceClick = vi.fn();
    const source = { kind: 'message', chatIndex: 0, messageId: 7, messageIndex: 4, label: 'Сообщение №7', author: 'Иван', date: '2026-11-24T10:00:00', quote: 'Пишу код' };
    render(<ReportPage data={{ ...mockProfileData, reportSources: { summary: [source] } }} onSourceClick={onSourceClick} />);
    const link = screen.getAllByRole('link', { name: /Источник: Сообщение №7/ })[0];
    expect(link).toHaveAttribute('href', '/content?kind=conversation&chatIndex=0&messageId=7&messageIndex=4');
    fireEvent.click(link);
    expect(onSourceClick).toHaveBeenCalledWith(source);
  });

  it('includes the local report id in copied source links', () => {
    const source = { kind: 'message', chatIndex: 0, messageId: 7, messageIndex: 4, label: 'Сообщение №7' };
    render(<ReportPage reportId="r2" data={{ ...mockProfileData, reportSources: { summary: [source] } }} />);
    expect(screen.getAllByRole('link', { name: /Источник: Сообщение №7/ })[0])
      .toHaveAttribute('href', '/content?kind=conversation&reportId=r2&chatIndex=0&messageId=7&messageIndex=4');
  });

  it('links discovery categories and the confirmed summary to their exact source sets', () => {
    render(<ReportPage data={mockProfileData} />);
    const fraud = mockProfileData.reportSources['risk.discovery.category.fraud'];
    const confirmed = mockProfileData.reportSources['risk.confirmed'];
    const discovery = mockProfileData.reportSources['risk.discovery'];

    const fraudLink = screen.getByText('— Мошенничество: 3').closest('p').querySelector('a');
    fireEvent.click(fraudLink);
    let dialog = screen.getByRole('dialog', { name: 'Откуда взят вывод' });
    for (const source of fraud) expect(within(dialog).getByText(source.label)).toBeInTheDocument();
    expect(within(dialog).queryByText('Сообщение №1060')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Закрыть источники' }));

    const discoveryLink = screen.getByText(/Найдено сообщений-кандидатов/).closest('p').querySelector('a');
    fireEvent.click(discoveryLink);
    dialog = screen.getByRole('dialog', { name: 'Откуда взят вывод' });
    for (const source of discovery.filter((item) => item.kind === 'message')) {
      expect(within(dialog).getByText(source.label)).toBeInTheDocument();
    }
    fireEvent.click(screen.getByRole('button', { name: 'Закрыть источники' }));

    const confirmedLink = screen.getByText(/Дополнительный каскад подтвердил категорий/).closest('p').querySelector('a');
    fireEvent.click(confirmedLink);
    dialog = screen.getByRole('dialog', { name: 'Откуда взят вывод' });
    for (const source of confirmed.filter((item) => item.kind === 'message')) {
      expect(within(dialog).getByText(source.label)).toBeInTheDocument();
    }
  });

  it('places recalculation in the top toolbar and removes bottom text actions', () => {
    const onReanalyze = vi.fn();
    const { container } = render(<ReportPage data={mockProfileData} onReanalyze={onReanalyze} />);
    const button = screen.getByRole('button', { name: 'Пересчитать профиль' });

    expect(button.closest('.report-toolbar')).not.toBeNull();
    expect(container.querySelector('.report-foot')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Новый анализ' })).toBeNull();
    fireEvent.click(button);
    expect(onReanalyze).toHaveBeenCalledTimes(1);
  });

  it('links profile history and model summary lines to their saved sources', () => {
    const profileSource = { kind: 'profile', field: 'profileHistory', label: 'История профиля из экспорта Telegram' };
    const summarySource = { kind: 'conversation', chatIndex: 0, count: 87, label: 'Вся переписка' };
    render(
      <ReportPage
        data={{
          ...mockProfileData,
          profileHistory: { available: false },
          report: { ...mockProfileData.report, llmUsed: true, llmSummary: 'Краткая версия от модели.' },
          reportSources: { profileHistory: [profileSource], summary: [summarySource] },
        }}
      />,
    );

    const historyLine = screen.getByText(/История профиля: в экспорте нет раздела/);
    expect(historyLine.parentElement).toHaveTextContent('Источник');
    fireEvent.click(historyLine.parentElement.querySelector('a'));
    expect(screen.getByRole('dialog', { name: 'Откуда взят вывод' })).toHaveTextContent('История профиля из экспорта Telegram');
    fireEvent.click(screen.getByRole('button', { name: 'Закрыть источники' }));
    expect(screen.getByText('Краткая версия от модели.').parentElement).toHaveTextContent('Источник');
  });

  it('focuses the source dialog, closes it with Escape and restores the trigger', async () => {
    const sources = [
      { kind: 'message', chatIndex: 0, messageId: 7, messageIndex: 4, label: 'Сообщение №7', quote: 'QUOTE_SENTINEL_7' },
      { kind: 'message', chatIndex: 0, messageId: 8, messageIndex: 5, label: 'Сообщение №8', quote: 'QUOTE_SENTINEL_8' },
    ];
    render(<ReportPage data={{ ...mockProfileData, reportSources: { summary: sources } }} />);
    const trigger = screen.getAllByRole('link', { name: /Источники: 2/ })[0];
    trigger.focus();
    fireEvent.click(trigger);
    const close = screen.getByRole('button', { name: 'Закрыть источники' });
    await waitFor(() => expect(close).toHaveFocus());
    expect(screen.getByRole('dialog', { name: 'Откуда взят вывод' })).toHaveAttribute('aria-modal', 'true');
    expect(screen.queryByText(/QUOTE_SENTINEL/)).not.toBeInTheDocument();
    fireEvent.keyDown(document, { key: 'Escape' });
    await waitFor(() => expect(trigger).toHaveFocus());
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('shows the saved DOCX instead of rebuilding a separate HTML report', () => {
    const blob = new Blob(['docx'], { type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' });
    render(<ReportPage data={mockProfileData} docxBlob={blob} />);
    expect(screen.getByTestId('docx-preview')).toHaveAttribute('data-bytes', '4');
    expect(screen.queryByRole('heading', { name: /ПСИХОЛОГИЧЕСКИЙ/ })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Источники' })).not.toBeInTheDocument();
  });

  it('has no editing controls and ignores legacy saved text', () => {
    const reportId = 'read-only-report';
    const key = `a-t:report-text:${reportId}:${mockProfileData.meta.processedMessages}`;
    localStorage.setItem(key, JSON.stringify({ text: 'СТАРАЯ РЕДАКЦИЯ ОТЧЁТА' }));
    render(<ReportPage reportId={reportId} data={mockProfileData} docxBlob={new Blob(['docx'])} />);

    expect(screen.getByTestId('docx-preview')).toBeInTheDocument();
    expect(screen.queryByText('СТАРАЯ РЕДАКЦИЯ ОТЧЁТА')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Редактировать|Сбросить правки/ })).not.toBeInTheDocument();
    expect(screen.queryByRole('textbox', { name: 'Текст отчёта' })).not.toBeInTheDocument();
    localStorage.removeItem(key);
  });

  it('uses one download button with DOCX and PDF choices', async () => {
    const onExportDocx = vi.fn();
    const onExportPdf = vi.fn();
    render(<ReportPage data={mockProfileData} onExportDocx={onExportDocx} onExportPdf={onExportPdf} />);
    const button = screen.getByRole('button', { name: 'Скачать' });
    expect(screen.queryByRole('menu')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Скачать PDF' })).not.toBeInTheDocument();

    fireEvent.click(button);
    expect(button).toHaveAttribute('aria-expanded', 'true');
    const docx = screen.getByRole('menuitem', { name: /Скачать DOCX/ });
    const pdf = screen.getByRole('menuitem', { name: /Скачать PDF/ });
    await waitFor(() => expect(docx).toHaveFocus());
    fireEvent.click(pdf);
    expect(onExportPdf).toHaveBeenCalledTimes(1);
    expect(onExportDocx).not.toHaveBeenCalled();
    expect(screen.queryByRole('menu')).not.toBeInTheDocument();

    fireEvent.click(button);
    fireEvent.click(screen.getByRole('menuitem', { name: /Скачать DOCX/ }));
    expect(onExportDocx).toHaveBeenCalledTimes(1);
  });

  it('closes the download menu with Escape and returns focus to its button', async () => {
    render(<ReportPage data={mockProfileData} onExportDocx={vi.fn()} onExportPdf={vi.fn()} />);
    const button = screen.getByRole('button', { name: 'Скачать' });
    fireEvent.click(button);
    await waitFor(() => expect(screen.getByRole('menuitem', { name: /Скачать DOCX/ })).toHaveFocus());
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('menu')).not.toBeInTheDocument();
    expect(button).toHaveFocus();
  });

  it('disables unavailable formats and the whole menu when export is unavailable', () => {
    const { rerender } = render(<ReportPage data={mockProfileData} onExportDocx={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: 'Скачать' }));
    expect(screen.getByRole('menuitem', { name: /Скачать DOCX/ })).toBeEnabled();
    expect(screen.getByRole('menuitem', { name: /Скачать PDF/ })).toBeDisabled();

    rerender(<ReportPage data={mockProfileData} />);
    expect(screen.getByRole('button', { name: 'Скачать' })).toBeDisabled();
    expect(screen.queryByRole('menu')).not.toBeInTheDocument();
  });

  it('requests a fresh DOCX when the preview detects legacy method notes', () => {
    const onDocxUpgrade = vi.fn();
    render(<ReportPage data={mockProfileData} docxBlob={new Blob(['old docx'])} onDocxUpgrade={onDocxUpgrade} />);
    fireEvent.click(screen.getByRole('button', { name: 'Устаревший DOCX' }));
    expect(onDocxUpgrade).toHaveBeenCalledTimes(1);
  });

  it('opens the fact source from an internal DOCX bookmark', () => {
    const onSourceClick = vi.fn();
    const source = { kind: 'message', chatIndex: 0, messageId: 7, messageIndex: 4, label: 'Сообщение №7' };
    document.body.dataset.sourceAnchor = sourceAnchor('summary');
    render(
      <ReportPage
        data={{ ...mockProfileData, reportSources: { summary: [source] } }}
        docxBlob={new Blob(['docx'])}
        onSourceClick={onSourceClick}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Источник из DOCX' }));
    expect(onSourceClick).toHaveBeenCalledWith(source);
    delete document.body.dataset.sourceAnchor;
  });
});
