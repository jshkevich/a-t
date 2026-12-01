import { Fragment, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ChevronDown,
  Download,
  FileDown,
  FileText,
  Link2,
  ListChecks,
  Loader2,
  MessageSquareText,
  RotateCcw,
  ShieldCheck,
  X,
} from 'lucide-react';
import { reportToText } from '../../utils/reportText.js';
import { factForSourceAnchor, isNavigableSource, sourceDetail, sourcesForFact, sourceTitle, sourceUrl } from '../../utils/reportSources.js';
import ActivityCharts from '../ActivityCharts.jsx';
import DocxDocumentPreview from '../DocxDocumentPreview.jsx';
import useDialogFocus from '../../utils/useDialogFocus.js';

function sourceKeyForLine(data, section, line, state) {
  const text = line.trim();
  const chatScope = data?.meta?.scope === 'chat';
  if (!section) {
    if (text.startsWith('Сообщений с датами:')) return 'activity';
    return 'meta';
  }
  if (section === 'КРАТКИЙ ВЫВОД') return 'summary';
  if (section === 'ВЕРСИЯ ЯЗЫКОВОЙ МОДЕЛИ') return 'report.llm';

  if (section.startsWith('1.')) {
    if (chatScope) return text.startsWith('Участников') ? 'meta' : 'demographics.context';
    if (text.startsWith('Пол:')) return (state.factKey = 'demographics.gender');
    if (text.startsWith('Возраст:')) return (state.factKey = 'demographics.age');
    if (text.startsWith('Занятость:')) return (state.factKey = 'demographics.occupation');
    if (text.startsWith('Места:')) return (state.factKey = 'demographics.locations');
    if (/пояс|UTC/i.test(text)) return 'location.timezone';
    if (text.startsWith('Согласованность рода:')) return 'demographics.genderConsistency';
    if (text.startsWith('История профиля:')) return 'profileHistory';
    return state.factKey || 'demographics.context';
  }

  if (section.startsWith('2.')) {
    return /пояс|UTC/i.test(text) ? 'activity.timezone' : 'activity';
  }

  if (section.startsWith('3.')) {
    if (text.startsWith('Стиль общения:')) return 'communication.style';
    if (text.startsWith('Персональный стиль')) return 'demographics.context';
    if (text.startsWith('Тональность') || text.startsWith('Уверенность тональности:')) return 'communication.sentiment';
    if (text.startsWith('Мат:')) return 'communication.profanity';
    if (text.startsWith('Угрозы')) return 'communication.aggression';
    if (text.startsWith('Речевые паттерны:')) return 'communication.patterns';
    if (text.startsWith('Ключевые слова:')) return 'communication.keywords';
    const pattern = (data?.nlpAnalysis?.speechPatterns || []).find((item) => text.includes(item.pattern));
    if (pattern) return `communication.pattern.${(data.nlpAnalysis.speechPatterns || []).indexOf(pattern)}`;
    return state.factKey || 'communication.style';
  }

  if (section.startsWith('4.')) {
    const interests = data?.topicsAndInterests || [];
    const interest = interests.find((item) => text.includes(item.name));
    if (interest) return `interests.${interests.indexOf(interest)}`;
    return 'interests';
  }

  if (section.startsWith('5.')) {
    if (text.includes('не оценивались')) return 'demographics.context';
    if (data?.meta?.riskMode === 'high-recall') {
      if (/^Найдено сообщений-кандидатов|^High-recall поиск|^Категории кандидатов|^Поиск сообщений-кандидатов/.test(text)) {
        return 'risk.discovery';
      }
      const discoveryHit = (data?.riskDiscovery?.hits || []).find((hit) => (
        text.startsWith(`— ${hit.name}:`) || text.startsWith(`— ${hit.category}:`)
      ));
      if (discoveryHit) return `risk.discovery.category.${discoveryHit.category}`;
    }
    if (data?.meta?.riskStatus && data.meta.riskStatus !== 'completed'
      && /не выполнялась|не завершилась|отключена/i.test(text)) return 'risk.status';
    if (text.includes('не выявлено')) return 'risk.empty';
    if (text.startsWith('Дополнительный каскад')) return 'risk.confirmed';
    const risks = data?.meta?.riskStatus === 'completed' ? (data?.riskCategories || []) : [];
    const risk = risks.find((item) => text.includes(item.name || item.category));
    if (risk) return (state.factKey = `risk.${risk.category}`);
    return state.factKey || 'risk';
  }

  if (section.startsWith('6.')) {
    if (text.startsWith('Сверка со списком') || text.startsWith('Совпадения со списком')) return 'links.restricted';
    if (text.startsWith('Контактных данных не найдено')) return 'identifiers.empty';
    if (text !== 'Ссылки:' && (text.startsWith('Ссылки:') || text.startsWith('Типы ссылок:') || text.startsWith('Темы ссылок:') || text.startsWith('Ресурсы ссылок:'))) return 'links';
    const resources = data?.links?.resources || [];
    const resource = text.startsWith('— ') && text.includes(' — ')
      ? resources.find((item) => {
        const name = [item.name || item.host, item.path].filter(Boolean).join(' / ');
        return name && text.includes(name);
      })
      : null;
    if (resource) return `links.resource.${resources.indexOf(resource)}`;
    const groups = { Телефоны: 'phones', Email: 'emails', Адреса: 'addresses', Соцсети: 'socials', Мессенджеры: 'messengers', Ссылки: 'links' };
    const label = Object.keys(groups).find((key) => text === `${key}:`);
    if (label) {
      state.contactGroup = groups[label];
      return `identifiers.${state.contactGroup}`;
    }
    const items = data?.identifiers?.[state.contactGroup] || [];
    const item = items.find((entry) => entry.value && text.includes(entry.value));
    if (item) return `identifiers.${state.contactGroup}.${items.indexOf(item)}`;
    return state.contactGroup ? `identifiers.${state.contactGroup}` : 'identifiers';
  }

  return 'summary';
}

function SourceLink({ data, sourceKey, reportId = '', onSourceClick, onSources }) {
  const sources = sourceKey === 'report.llm'
    ? sourcesForFact(data, 'summary')
    : sourcesForFact(data, sourceKey);
  if (!sources.length) {
    return data?.reportSources ? (
      <span className="report-source report-source--missing" title="Для этого вывода источник не сохранён">Источник не сохранён</span>
    ) : null;
  }
  const first = sources[0];
  const direct = sources.length === 1 && isNavigableSource(first);
  const href = direct ? sourceUrl(first, reportId) : '#sources';
  const label = sources.length > 1 ? `Источники: ${sources.length}` : 'Источник';
  return (
    <a
      className="report-source"
      href={href}
      aria-label={`${label}: ${sourceTitle(first)}`}
      title={sources.map(sourceTitle).join(' · ')}
      onClick={(event) => {
        event.preventDefault();
        if (direct) onSourceClick?.(first);
        else onSources?.(sources);
      }}
    >
      <Link2 size={12} /> {label}
    </a>
  );
}

function TextBlocks({ text, activity, data, reportId = '', onSourceClick, onSources }) {
  const blocks = String(text || '').split(/\n{2,}/).filter((block) => block.trim());
  let section = '';
  let afterActivity = false;
  const state = { factKey: 'meta', contactGroup: '' };
  return blocks.map((block, index) => {
    const heading = index === 0 || /^\d+\./.test(block) || (block.length < 90 && block === block.toUpperCase());
    let content;
    if (index === 0) content = <h1>{block}</h1>;
    else if (heading) {
      content = <h2>{block}</h2>;
      section = block;
      state.factKey = 'meta';
      state.contactGroup = '';
      afterActivity = /^2\. АКТИВНОСТЬ/.test(block);
    } else {
      content = (
        <div className="report-block-lines">
          {block.split('\n').filter((line) => line.trim()).map((line, lineIndex) => (
            <p key={lineIndex}>
              <span>{line}</span>
              {data ? <SourceLink data={data} sourceKey={sourceKeyForLine(data, section, line, state)} reportId={reportId} onSourceClick={onSourceClick} onSources={onSources} /> : null}
            </p>
          ))}
        </div>
      );
    }
    const showCharts = !heading && afterActivity;
    if (showCharts) afterActivity = false;
    return (
      <Fragment key={index}>
        {content}
        {showCharts ? <ActivityCharts activity={activity} /> : null}
      </Fragment>
    );
  });
}

function DownloadMenu({ onDocx, onPdf, busy, format }) {
  const [open, setOpen] = useState(false);
  const menuId = useId();
  const rootRef = useRef(null);
  const buttonRef = useRef(null);
  const menuRef = useRef(null);
  const disabled = busy || (!onDocx && !onPdf);
  const expanded = open && !disabled;
  const label = busy
    ? `Готовим ${format === 'docx' ? 'DOCX' : format === 'pdf' ? 'PDF' : 'файл'}…`
    : 'Скачать';

  useEffect(() => {
    if (!expanded) return undefined;
    const frame = window.requestAnimationFrame(() => {
      menuRef.current?.querySelector('[role="menuitem"]:not([disabled])')?.focus();
    });
    const onPointerDown = (event) => {
      if (!rootRef.current?.contains(event.target)) setOpen(false);
    };
    const onKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setOpen(false);
        buttonRef.current?.focus();
      } else if (event.key === 'Tab') {
        setOpen(false);
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [expanded]);

  const choose = (handler) => {
    setOpen(false);
    buttonRef.current?.focus();
    handler?.();
  };

  const onMenuKeyDown = (event) => {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    const items = Array.from(menuRef.current?.querySelectorAll('[role="menuitem"]:not([disabled])') || []);
    if (!items.length) return;
    event.preventDefault();
    const current = items.indexOf(document.activeElement);
    const next = event.key === 'Home' ? 0
      : event.key === 'End' ? items.length - 1
        : event.key === 'ArrowDown' ? (current + 1) % items.length
          : (current - 1 + items.length) % items.length;
    items[next].focus();
  };

  return (
    <div className="download-menu" ref={rootRef}>
      <button
        ref={buttonRef}
        id={`${menuId}-button`}
        className="a-btn a-btn--dark"
        type="button"
        aria-haspopup="menu"
        aria-expanded={expanded}
        aria-controls={`${menuId}-menu`}
        disabled={disabled}
        onClick={() => setOpen((value) => !value)}
      >
        {busy ? <Loader2 size={16} className="spin" /> : <Download size={16} />}
        {label}
        <ChevronDown size={14} className={expanded ? 'rotated' : ''} aria-hidden="true" />
      </button>
      {expanded ? (
        <div
          ref={menuRef}
          id={`${menuId}-menu`}
          className="download-menu__popover"
          role="menu"
          aria-labelledby={`${menuId}-button`}
          onKeyDown={onMenuKeyDown}
        >
          <button role="menuitem" type="button" disabled={!onDocx} onClick={() => choose(onDocx)}>
            <FileText size={17} />
            <span><b>Скачать DOCX</b><small>Документ Word</small></span>
          </button>
          <button role="menuitem" type="button" disabled={!onPdf} onClick={() => choose(onPdf)}>
            <FileDown size={17} />
            <span><b>Скачать PDF</b><small>Версия для печати</small></span>
          </button>
        </div>
      ) : null}
    </div>
  );
}

function SourceDialog({ sources, reportId = '', onClose, onSourceClick }) {
  const dialogRef = useRef(null);
  useDialogFocus(true, dialogRef, onClose);
  return (
    <div className="source-modal" role="presentation" onClick={onClose}>
      <section ref={dialogRef} className="source-modal__card" role="dialog" aria-modal="true" aria-labelledby="source-dialog-title" aria-describedby="source-dialog-note" tabIndex={-1} onClick={(event) => event.stopPropagation()}>
        <header>
          <div><span className="a-eyebrow">Проверяемый источник</span><h2 id="source-dialog-title">Откуда взят вывод</h2></div>
          <button data-modal-close className="a-icon-btn" type="button" onClick={onClose} aria-label="Закрыть источники"><X size={18} /></button>
        </header>
        <div className="source-modal__list">
          {sources.map((source, index) => {
            const navigable = isNavigableSource(source);
            return (
              <article key={`${source.kind}-${source.chatIndex}-${source.messageId}-${index}`}>
                <span className="source-modal__icon">{source.kind === 'message' ? <MessageSquareText size={18} /> : <ListChecks size={18} />}</span>
                <div><b>{sourceTitle(source)}</b><p>{sourceDetail(source) || 'Источник сохранён вместе с профилем.'}</p></div>
                {navigable ? (
                  <a className="a-btn a-btn--ghost" href={sourceUrl(source, reportId)} onClick={(event) => { event.preventDefault(); onSourceClick?.(source); }}>Открыть</a>
                ) : null}
              </article>
            );
          })}
        </div>
        <p id="source-dialog-note" className="source-modal__note">Сообщение открывается в локальной переписке. Агрегатный источник показывает область расчёта, а не одну случайную реплику.</p>
      </section>
    </div>
  );
}

export default function ReportPage({
  data,
  reportId = null,
  docxBlob = null,
  onBack,
  onDocxUpgrade,
  onExportDocx,
  onExportPdf,
  onSourceClick,
  exportState = { status: 'idle', format: null, message: '' },
  error = '',
  onReanalyze,
  createdAt = '',
}) {
  const [sourceDialog, setSourceDialog] = useState(null);
  const [docxFallbackFor, setDocxFallbackFor] = useState(null);
  const text = useMemo(() => reportToText(data, { createdAt }), [data, createdAt]);
  const showDocx = Boolean(docxBlob) && docxFallbackFor !== docxBlob;
  const exportBusy = exportState.status === 'working';
  const allSources = useMemo(() => Object.entries(data?.reportSources || {})
    .filter(([fact]) => fact !== 'links.restricted' || Number(data?.links?.restrictedCount) > 0)
    .flatMap(([fact, sources]) => sources.map((source) => ({ ...source, fact }))), [data]);

  const openDocxSource = (anchor) => {
    const fact = factForSourceAnchor(anchor, data?.reportSources || {});
    const sources = fact ? data?.reportSources?.[fact] || [] : allSources;
    if (sources.length === 1 && isNavigableSource(sources[0])) onSourceClick?.(sources[0]);
    else setSourceDialog(sources);
  };

  return (
    <section className="a-page report-page">
      <div className="report-toolbar">
        <div className="report-toolbar__left">
          <button className="a-icon-btn" type="button" onClick={onBack} aria-label="Назад к выбору"><ArrowLeft size={18} /></button>
          <div><b>{data?.username || 'Профиль'}</b><small>{data?.meta?.scope === 'chat' ? 'Весь чат · ' : ''}{data?.meta?.processedMessages || 0} сообщений</small></div>
        </div>
        <div className="report-toolbar__actions">
          {onReanalyze ? (
            <button className="a-btn a-btn--ghost" type="button" onClick={onReanalyze}>
              <RotateCcw size={16} /> Пересчитать профиль
            </button>
          ) : null}
          <DownloadMenu onDocx={onExportDocx} onPdf={onExportPdf} busy={exportBusy} format={exportState.format} />
        </div>
      </div>

      {error ? <div className="a-alert">{error}</div> : null}
      {data?.meta?.synthetic ? (
        <div className="report-edit-notice" role="status">
          Синтетический демонстрационный профиль: все люди, сообщения, контакты и ссылки вымышлены.
        </div>
      ) : null}
      {data && !data.reportSources ? (
        <div className="report-edit-notice" role="status">Источники этого отчёта не сохранены. Точные ссылки на сообщения доступны только для профилей, рассчитанных с новой схемой происхождения фактов.</div>
      ) : null}
      {exportState.message ? <div className={`a-alert ${exportState.status === 'error' ? 'is-error' : ''}`}>{exportState.message}</div> : null}

      <div className="document-stage">
        <article className={`document ${showDocx ? 'document--docx' : 'document--plain'}`}>
          {showDocx ? (
            <DocxDocumentPreview blob={docxBlob} onSourceLink={openDocxSource} onFallback={() => setDocxFallbackFor(docxBlob)} onLegacyDocument={onDocxUpgrade} />
          ) : (
            <div className="plain-report"><TextBlocks text={text} activity={data?.activity} data={data} reportId={reportId} onSourceClick={onSourceClick} onSources={setSourceDialog} /></div>
          )}
          <footer className="document__footer">
            <ShieldCheck size={18} />
            <p>{showDocx
              ? 'Документ сформирован backend вместе с анализом и показан из сохранённого DOCX. Ссылки «Источник» ведут к сообщению или области расчёта. PDF экспортирует ту же модель документа без повторного анализа.'
              : 'Резервная текстовая версия отчёта: старый отчёт или невозможность показать DOCX в браузере. PDF и DOCX экспортируют рассчитанный профиль.'}</p>
          </footer>
        </article>
      </div>
      {sourceDialog ? <SourceDialog sources={sourceDialog} reportId={reportId} onClose={() => setSourceDialog(null)} onSourceClick={(source) => { setSourceDialog(null); onSourceClick?.(source); }} /> : null}
    </section>
  );
}
