import { useEffect, useRef, useState } from 'react';

/**
 * Показываем именно тот DOCX, который вернула задача анализа.
 * docx-preview сохраняет заголовки, таблицы, изображения и внутренние
 * bookmark-ссылки «Источник». Текстовый раздел источников остаётся снизу,
 * а отдельные метки «Источник» выравниваются по правому белому полю страницы.
 */
export default function DocxDocumentPreview({ blob, onSourceLink, onFallback, onLegacyDocument }) {
  const bodyRef = useRef(null);
  const styleRef = useRef(null);
  const legacyCallbackRef = useRef(onLegacyDocument);
  const [status, setStatus] = useState('loading');
  const [error, setError] = useState('');

  useEffect(() => {
    legacyCallbackRef.current = onLegacyDocument;
  }, [onLegacyDocument]);

  useEffect(() => {
    let cancelled = false;
    let resizeObserver = null;
    let onResize = null;
    const body = bodyRef.current;
    const styles = styleRef.current;
    if (!body || !styles || !blob) return undefined;
    body.replaceChildren();
    styles.replaceChildren();
    setStatus('loading');
    setError('');

    import('docx-preview')
      .then((module) => {
        // У docx-preview есть UMD- и ESM-сборки; поддерживаем оба варианта.
        const renderAsync = globalThis.docx?.renderAsync || module.default?.renderAsync || module.renderAsync;
        if (typeof renderAsync !== 'function') throw new Error('DOCX-рендерер не загрузился');
        return renderAsync(blob, body, styles, {
          className: 'a-t-docx',
          inWrapper: true,
          breakPages: true,
          ignoreLastRenderedPageBreak: true,
          useBase64URL: true,
          renderAltChunks: false,
          renderHeaders: true,
          renderFooters: true,
        });
      })
      .then(() => {
        if (cancelled) return;
        // docx-preview сохраняет разметку Word как <td>. Первая строка наших
        // таблиц — заголовки; помечаем её для скринридера, не меняя DOCX.
        body.querySelectorAll('table').forEach((table) => {
          const firstRow = table.rows?.[0];
          if (!firstRow) return;
          Array.from(firstRow.cells).forEach((cell) => {
            const header = document.createElement('th');
            header.scope = 'col';
            for (const attribute of cell.attributes) header.setAttribute(attribute.name, attribute.value);
            while (cell.firstChild) header.append(cell.firstChild);
            cell.replaceWith(header);
          });
        });
        // Старые сохранённые DOCX могли не содержать alt. Для двух графиков
        // активности подпись известна по порядку изображений в документе.
        body.querySelectorAll('img').forEach((image, index) => {
          if (!image.hasAttribute('alt')) {
            image.alt = index === 0
              ? 'График активности: сообщения по часам'
              : index === 1
                ? 'График активности: сообщения по дням недели'
                : 'График из отчёта';
          }
        });

        // Старые сохранённые DOCX содержали технические подписи методов.
        // Убираем их из preview и просим App пересобрать файл из профиля.
        const legacyLabels = ['Источник возраста:', 'Источник занятости:', 'Метод определения места:'];
        const legacyNotes = Array.from(body.querySelectorAll('p'))
          .filter((paragraph) => legacyLabels.some((label) => paragraph.textContent.trim().startsWith(label)));
        legacyNotes.forEach((paragraph) => paragraph.remove());
        if (legacyNotes.length) legacyCallbackRef.current?.();

        // Текстовый раздел остаётся в конце документа. Выносим в правое поле
        // только отдельные ссылки «Источник», оставляя на их месте нулевой
        // маркер: по нему позиция пересчитывается после загрузки картинок и
        // изменения ширины страницы.
        const sourcesHeading = Array.from(body.querySelectorAll('p'))
          .find((paragraph) => paragraph.textContent.trim() === 'Источники');
        if (sourcesHeading) {
          sourcesHeading.setAttribute('role', 'heading');
          sourcesHeading.setAttribute('aria-level', '2');
        }
        const placements = Array.from(body.querySelectorAll('a[href^="#src_"]')).flatMap((link) => {
          const page = link.closest('section.a-t-docx');
          if (!page) return [];
          const marker = document.createElement('span');
          marker.className = 'docx-source-anchor';
          marker.setAttribute('aria-hidden', 'true');
          link.replaceWith(marker);
          link.classList.add('docx-margin-source');
          page.append(link);
          return [{ link, page, marker }];
        });
        const placeSources = () => {
          placements.forEach(({ link, page, marker }) => {
            if (!marker.isConnected) return;
            const markerRect = marker.getBoundingClientRect();
            const pageRect = page.getBoundingClientRect();
            link.style.top = `${Math.max(0, markerRect.top - pageRect.top)}px`;
          });
        };
        placeSources();
        if (placements.length && typeof ResizeObserver !== 'undefined') {
          resizeObserver = new ResizeObserver(placeSources);
          new Set(placements.map(({ page }) => page)).forEach((page) => resizeObserver.observe(page));
        } else if (placements.length) {
          onResize = placeSources;
          window.addEventListener('resize', onResize);
        }
        setStatus('ready');
      })
      .catch((renderError) => {
        if (cancelled) return;
        setError(renderError?.message || 'Браузер не смог открыть DOCX');
        setStatus('error');
      });

    return () => {
      cancelled = true;
      resizeObserver?.disconnect();
      if (onResize) window.removeEventListener('resize', onResize);
      body.replaceChildren();
      styles.replaceChildren();
    };
  }, [blob]);

  const handleClick = (event) => {
    if (!(event.target instanceof Element)) return;
    const link = event.target.closest('a[href^="#src_"]');
    if (!link || !bodyRef.current?.contains(link)) return;
    event.preventDefault();
    onSourceLink?.(link.getAttribute('href').slice(1));
  };

  return (
    <div
      className="docx-preview-frame"
      role="document"
      aria-label="Итоговый документ отчёта"
      aria-busy={status === 'loading'}
      onClick={handleClick}
    >
      <div ref={styleRef} className="docx-preview-styles" aria-hidden="true" />
      <div ref={bodyRef} className="docx-preview-body" />
      {status === 'loading' ? <div className="docx-preview-status" role="status">Открываем итоговый DOCX…</div> : null}
      {status === 'error' ? (
        <div className="docx-preview-status is-error" role="alert">
          <b>Не удалось показать документ в браузере.</b>
          <span>{error}</span>
          <span>Скачанный DOCX остаётся доступен кнопкой выше.</span>
          {onFallback ? <button type="button" className="a-btn a-btn--ghost" onClick={onFallback}>Показать текстовую версию</button> : null}
        </div>
      ) : null}
    </div>
  );
}
