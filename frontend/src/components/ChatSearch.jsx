import { useCallback, useEffect, useRef, useState } from 'react';
import { FileText, Image as ImageIcon, Mic, Search, Video } from 'lucide-react';
import { telegramSearch } from '../api/analyzeClient.js';
import { SEARCH_MODES } from '../utils/searchModes.js';
import MediaDocumentPreview from './MediaDocumentPreview.jsx';

/**
 * Единый поиск по сообщениям выбранного чата.
 *
 * Ключевые слова, смысл, вложения и цвет объединяются в один список через RRF.
 * В основном интерфейсе компонент embedded: поле и режимы находятся в
 * SearchPage, поэтому на странице не бывает двух поисковых строк.
 */

const KIND_LABELS = {
  text: 'текст',
  photo: 'фото',
  video: 'видео',
  voice: 'голосовое',
  audio: 'аудио',
  sticker: 'стикер',
  file: 'файл',
};

const SOURCE_LABELS = {
  keywords: 'слова',
  semantic: 'смысл',
  semantic_text: 'смысл (text-only)',
  media: 'по содержимому',
  color: 'по цвету',
};

function shortDate(value) {
  const text = String(value || '');
  return text ? text.slice(0, 16).replace('T', ' ') : '';
}

function MediaHit({ hit, onOpen, urlFor, fileFor }) {
  const url = urlFor?.(hit.mediaPath, hit.chatIndex) || '';
  const file = fileFor?.(hit.mediaPath, hit.chatIndex) || null;
  const name = hit.mediaPath || hit.message || KIND_LABELS[hit.kind] || 'Медиа';
  const caption = hit.message && hit.message !== hit.mediaPath ? hit.message : '';
  const preview = hit.kind === 'video' && url
    ? <video src={url} muted playsInline preload="metadata" />
    : hit.kind === 'photo' && url
      ? <img src={url} alt="" loading="lazy" />
      : hit.kind === 'file' && url
        ? <MediaDocumentPreview url={url} file={file} name={name} />
        : hit.kind === 'voice' || hit.kind === 'audio'
          ? <Mic size={28} />
          : hit.kind === 'video'
            ? <Video size={28} />
            : hit.kind === 'photo'
              ? <ImageIcon size={28} />
              : <FileText size={28} />;
  return (
    <article className="chat-search__media-hit">
      <button
        className="chat-search__media-open"
        type="button"
        aria-label={`Открыть ${KIND_LABELS[hit.kind] || 'медиа'} ${name}`}
        onClick={() => onOpen?.(hit)}
      />
      <div className="chat-search__media-preview">{preview}</div>
      <div className="chat-search__media-copy">
        <span className="chat-search__author">{hit.author || 'без автора'}</span>
        {hit.date ? <span className="chat-search__date">{shortDate(hit.date)}</span> : null}
        {caption ? <b>{caption}</b> : null}
        <small>{name}</small>
        <span className="chat-search__kind">{KIND_LABELS[hit.kind] || hit.kind}</span>
        {(hit.sources || []).length ? (
          <div className="chat-search__sources">
            {hit.sources.map((source) => <span key={source} className="chat-search__source">{SOURCE_LABELS[source] || source}</span>)}
          </div>
        ) : null}
      </div>
    </article>
  );
}

function Hit({ hit, onOpen }) {
  return (
    <article className="chat-search__hit">
      <header className="chat-search__hit-head">
        <span className="chat-search__author">{hit.author || 'без автора'}</span>
        {hit.date ? <span className="chat-search__date">{shortDate(hit.date)}</span> : null}
        <span className="chat-search__kind">{KIND_LABELS[hit.kind] || hit.kind || 'текст'}</span>
      </header>
      <p className="chat-search__text">{hit.message || '—'}</p>
      {hit.mediaPath ? <div className="chat-search__path">{hit.mediaPath}</div> : null}
      {(hit.sources || []).length ? (
        <div className="chat-search__sources">
          {hit.sources.map((source) => (
            <span key={source} className="chat-search__source">
              {SOURCE_LABELS[source] || source}
            </span>
          ))}
        </div>
      ) : null}
      {onOpen ? <button className="chat-search__open" type="button" onClick={() => onOpen(hit)}>Открыть в переписке</button> : null}
    </article>
  );
}

function SearchProgress({ view, elapsedSeconds }) {
  const long = elapsedSeconds >= 12;
  return (
    <div className="chat-search__loading" role="status" aria-live="polite">
      <div className="chat-search__loading-head">
        <span className="a-spinner" aria-hidden="true" />
        <div className="chat-search__loading-copy">
          <b>{long ? 'Поиск всё ещё выполняется…' : 'Ищу по выбранному чату…'}</b>
          <span>{long ? 'Первый запрос может занимать больше времени: обрабатываются файлы и модели.' : 'Слова, смысл, вложения и цвет — в одной выдаче.'}</span>
        </div>
        <time dateTime={`PT${elapsedSeconds}S`}>{elapsedSeconds} с</time>
      </div>
      <div className="chat-search__progress" aria-hidden="true"><span /></div>
      {view === 'media' ? (
        <div className="chat-search__skeleton-grid" aria-hidden="true">
          {[0, 1, 2].map((item) => (
            <div className="chat-search__skeleton-card" key={item}>
              <div className="chat-search__skeleton-preview" />
              <div className="chat-search__skeleton-line chat-search__skeleton-line--short" />
              <div className="chat-search__skeleton-line" />
            </div>
          ))}
        </div>
      ) : (
        <div className="chat-search__skeleton-list" aria-hidden="true">
          {[0, 1, 2].map((item) => (
            <div className="chat-search__skeleton-row" key={item}>
              <div className="chat-search__skeleton-line chat-search__skeleton-line--short" />
              <div className="chat-search__skeleton-line" />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function ChatSearch({
  chat,
  chatIndex = null,
  computeMode = 'auto',
  embedded = false,
  query: controlledQuery,
  mode: controlledMode,
  onQueryChange,
  onModeChange,
  onOpenHit,
  mediaSessionId = null,
  mediaUrlFor = null,
  mediaFileFor = null,
  view = null,
  onMediaExpired = null,
}) {
  const [internalQuery, setInternalQuery] = useState('');
  const [internalMode, setInternalMode] = useState('auto');
  const [loading, setLoading] = useState(false);
  const [loadingStartedAt, setLoadingStartedAt] = useState(null);
  const [loadingNow, setLoadingNow] = useState(0);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const requestRef = useRef(null);
  const mediaRetryRef = useRef(false);
  const query = controlledQuery ?? internalQuery;
  const mode = controlledMode ?? internalMode;

  const search = useCallback(
    (text, options = {}) => telegramSearch(chat, text, { mode, chatIndex, computeMode, topK: 30, mediaSessionId, signal: options.signal }),
    [chat, chatIndex, computeMode, mode, mediaSessionId],
  );

  const handleSearchError = useCallback(async (err) => {
    if (!err || err?.name === 'AbortError') return;
    if (err?.status === 410 && mediaSessionId && onMediaExpired && !mediaRetryRef.current) {
      mediaRetryRef.current = true;
      setError('');
      try {
        await onMediaExpired();
      } catch (reconnectError) {
        setError(reconnectError?.message || 'Не удалось переподключить медиа. Повторите подключение.');
      }
      return;
    }
    setError(err?.message || 'Не удалось выполнить поиск');
  }, [mediaSessionId, onMediaExpired]);

  useEffect(() => {
    mediaRetryRef.current = false;
  }, [mediaSessionId]);

  useEffect(() => {
    if (!loading || loadingStartedAt === null) return undefined;
    const tick = () => setLoadingNow(Date.now());
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, [loading, loadingStartedAt]);

  useEffect(() => {
    if (!embedded) return undefined;
    const text = query.trim();
    requestRef.current?.abort();
    setResult(null);
    setError('');
    if (!text) {
      setLoading(false);
      setLoadingStartedAt(null);
      requestRef.current = null;
      return undefined;
    }
    let cancelled = false;
    const controller = new AbortController();
    requestRef.current = controller;
    setLoading(true);
    setLoadingStartedAt(null);
    const timer = window.setTimeout(async () => {
      const startedAt = Date.now();
      setLoadingStartedAt(startedAt);
      setLoadingNow(startedAt);
      try {
        const response = await search(text, { signal: controller.signal });
        if (!cancelled) setResult(response);
      } catch (err) {
        if (!cancelled) await handleSearchError(err);
      } finally {
        if (!cancelled) {
          setLoading(false);
          setLoadingStartedAt(null);
          if (requestRef.current === controller) requestRef.current = null;
        }
      }
    }, 350);
    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(timer);
      if (requestRef.current === controller) requestRef.current = null;
    };
  }, [embedded, query, search, handleSearchError]);

  const run = async (event) => {
    event?.preventDefault?.();
    const text = query.trim();
    if (!text || loading) return;
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    const startedAt = Date.now();
    setLoading(true);
    setLoadingStartedAt(startedAt);
    setLoadingNow(startedAt);
    setError('');
    try {
      setResult(await search(text, { signal: controller.signal }));
    } catch (err) {
      await handleSearchError(err);
    } finally {
      setLoading(false);
      setLoadingStartedAt(null);
      if (requestRef.current === controller) requestRef.current = null;
    }
  };

  const activeMode = SEARCH_MODES.find((item) => item.id === mode);
  const loadingSeconds = loadingStartedAt ? Math.max(0, Math.floor((loadingNow - loadingStartedAt) / 1000)) : 0;
  const visibleHits = (result?.hits || []).filter((hit) => {
    if (!view) return true;
    return view === 'media' ? hit.kind !== 'text' : hit.kind === 'text';
  });
  const mediaHits = visibleHits.filter((hit) => hit.kind !== 'text');
  const textHits = visibleHits.filter((hit) => hit.kind === 'text');
  const results = result ? (
    visibleHits.length ? (
      <div className="chat-search__results">
        <div className="chat-search__summary">
          Найдено: {visibleHits.length} · {activeMode?.label}
          {result.elapsedMs ? ` · ${result.elapsedMs} мс` : ''}
          {view === 'media' && result.media?.indexed ? ` · по содержимому: ${result.media.indexed}` : ''}
          {view === 'media' && result.media?.colors ? ` · по цвету: ${mediaHits.filter((hit) => hit.sources?.includes('color')).length}` : ''}
          {view === 'media' && result.media?.status === 'partial' ? ` · ошибок: ${result.media.failed || 0}` : ''}
        </div>
        {mediaHits.length ? (
          <div className="chat-search__media-grid">
            {mediaHits.map((hit, index) => (
              <MediaHit
                key={`${hit.chatIndex ?? chatIndex}-${hit.messageIndex}-media-${index}`}
                hit={hit}
                onOpen={onOpenHit}
                urlFor={mediaUrlFor}
                fileFor={mediaFileFor}
              />
            ))}
          </div>
        ) : null}
        {textHits.map((hit, index) => (
          <Hit key={`${hit.chatIndex ?? chatIndex}-${hit.messageIndex}-text-${index}`} hit={hit} onOpen={onOpenHit} />
        ))}
      </div>
    ) : (
      <div className="chat-search__empty">
        {view === 'media' ? 'Медиа не найдено. Попробуйте другие слова или фильтр type:фото.' : 'Переписки не найдены. Попробуйте другие слова или режим «Всё».'}
      </div>
    )
  ) : null;

  if (embedded) {
    return (
      <div className="chat-search-wrap chat-search-wrap--embedded" aria-live="polite">
        <div className="card chat-search-card chat-search-card--embedded">
          {loading ? <SearchProgress view={view} elapsedSeconds={loadingSeconds} /> : null}
          {error ? <div className="chat-search__error" role="alert">{error}</div> : null}
          {result?.error ? <div className="chat-search__error" role="alert">{result.error}</div> : null}
          {results}
        </div>
      </div>
    );
  }

  return (
    <div className="chat-search-wrap">
      <div className="card chat-search-card">
        <div className="chat-search__head">
          <h2 className="section-title">Поиск по чату</h2>
          <p className="picker-sub">
            Одна строка и один список: ключевые слова, смысл и вложения.
            Фильтры прямо в запросе: <code>/from:Иван</code>,{' '}
            <code>type:фото</code>, <code>after:2026-01-01</code>,{' '}
            <code>&quot;точная фраза&quot;</code>.
          </p>
        </div>

        <div className="chat-search__modes" role="tablist" aria-label="Режим поиска">
          {SEARCH_MODES.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={mode === item.id}
              className={`chat-search__mode ${mode === item.id ? 'active' : ''}`}
              title={item.title}
              onClick={() => {
                setInternalMode(item.id);
                onModeChange?.(item.id);
              }}
            >
              {item.label}
            </button>
          ))}
        </div>

        <form className="chat-search__bar" onSubmit={run}>
          <input
            value={query}
            onChange={(event) => {
              setInternalQuery(event.target.value);
              onQueryChange?.(event.target.value);
            }}
            placeholder="Например: рыбалка, /from:Иван, type:видео"
            className="chat-search__input"
            aria-label="Поисковый запрос"
          />
          <button className="secondary-btn chat-search__btn" type="submit" disabled={loading}>
            {loading ? 'Ищу...' : 'Найти'}
          </button>
        </form>

        {loading ? <SearchProgress view={view} elapsedSeconds={loadingSeconds} /> : null}
        {error ? <div className="chat-search__error" role="alert">{error}</div> : null}
        {result?.error ? <div className="chat-search__error" role="alert">{result.error}</div> : null}
        {results}
      </div>
    </div>
  );
}
