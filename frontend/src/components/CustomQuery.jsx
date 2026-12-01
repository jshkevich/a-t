import { useEffect, useState } from 'react';

const POPULAR_TAGS = ['Авто', 'Питомцы', 'Игры', 'Девайсы', 'Кофе', 'Спорт', 'Путешествия', 'Кулинария'];

// Режимы единого поиска: один и тот же список результатов, разный набор
// источников. «Всё» — слияние слов и смысла; «Медиа» — только вложения.
// На вопрос эти режимы не влияют: вопрос решает профайлер.
const SEARCH_MODES = [
  { id: 'auto', label: 'Всё', title: 'Ключевые слова и смысл вместе (RRF)' },
  { id: 'keywords', label: 'Ключевые слова', title: 'Только лексическое совпадение (BM25)' },
  { id: 'semantic', label: 'По смыслу', title: 'Только эмбеддинги EmbeddingGemma' },
  { id: 'media', label: 'Медиа', title: 'Только вложения: фото, видео, голос, файлы' },
];

const KIND_LABELS = {
  text: 'текст',
  photo: 'фото',
  video: 'видео',
  voice: 'голос',
  audio: 'аудио',
  file: 'файл',
  sticker: 'стикер',
};


function formatConfidence(value) {
  const v = Math.min(1, Math.max(0, Number(value) || 0));
  return `${Math.round(v * 100)}%`;
}

function VerdictLine({ result }) {
  if (!result) return null;
  const { kind, verdict, probability, probabilities, distribution, levels, confidence, note } = result;
  if (verdict === null || verdict === undefined || note === 'unsure-or-unavailable' || note === 'no-data') {
    return (
      <div className="custom-query__verdict custom-query__verdict--unsure">
        Не уверен — честный ответ модели, а не ошибка. Попробуйте переформулировать вопрос.
      </div>
    );
  }
  if (kind === 'noul') {
    return (
      <div className="custom-query__verdict">
        <b>{verdict ? 'Да' : 'Нет'}</b>
        <span className="chip-conf">{formatConfidence(probability ?? confidence)}</span>
      </div>
    );
  }
  if (kind === 'choice') {
    const entries = Object.entries(probabilities || {}).sort((a, b) => b[1] - a[1]);
    return (
      <div className="custom-query__verdict">
        <b>{String(verdict)}</b>
        <span className="chip-conf">{formatConfidence(confidence)}</span>
        {entries.length > 1 ? (
          <div className="custom-query__probs">
            {entries.map(([k, p]) => (
              <span key={k} className="kw-chip">
                {k} <span className="chip-conf">{formatConfidence(p)}</span>
              </span>
            ))}
          </div>
        ) : null}
      </div>
    );
  }
  if (kind === 'score') {
    const distMap = distribution || {};
    return (
      <div className="custom-query__verdict">
        <b>{Number(verdict).toFixed(2)}</b>
        <span className="chip-conf">{formatConfidence(confidence)}</span>
        {levels && levels.length ? (
          <div className="custom-query__levels">
            {levels.map((lv, i) => (
              <span key={i} className="kw-chip">
                {i}: {lv}
                {distMap[String(i)] !== undefined ? <span className="chip-conf"> {formatConfidence(distMap[String(i)])}</span> : null}
              </span>
            ))}
          </div>
        ) : null}
      </div>
    );
  }
  return <div className="custom-query__verdict"><b>{String(verdict)}</b></div>;
}

function SearchHits({ entry }) {
  const meta = entry.search;
  const hits = meta?.hits ?? [];
  return (
    <>
      <div className="unified-search__meta">
        Найдено {meta?.returned ?? 0} из {meta?.total ?? 0}
        {meta?.used?.keywords ? ' · слова' : ''}
        {meta?.used?.semantic ? ' · смысл' : ''}
        {meta?.media?.total ? ` · медиа: ${meta.media.total}` : ''}
        {meta?.elapsedMs != null ? ` · ${meta.elapsedMs} мс` : ''}
      </div>
      {meta?.error ? <div className="semantic-search__error">{meta.error}</div> : null}
      {hits.length > 0 ? (
        <div className="query-entry__hits">
          {hits.map((item, idx) => (
            <div key={`${item.messageIndex ?? 'i'}-${idx}`} className="semantic-search__item">
              <div
                className="semantic-search__score"
                title="Относительная сила совпадения, не вероятность"
              >
                {Math.round((item.score || 0) * 100)}%
              </div>
              <div className="search-hit">
                <div className="search-hit__meta">
                  <span className={`search-kind search-kind--${item.kind || 'text'}`}>
                    {KIND_LABELS[item.kind] || item.kind || 'текст'}
                  </span>
                  {item.author ? <span className="search-hit__author">{item.author}</span> : null}
                  {item.date ? <span>{String(item.date).slice(0, 10)}</span> : null}
                  {(item.sources || []).length > 0 ? (
                    <span className="search-hit__sources">
                      {(item.sources || [])
                        .map((source) => (source === 'keywords' ? 'слова' : 'смысл'))
                        .join(' + ')}
                    </span>
                  ) : null}
                </div>
                <div className="semantic-search__msg">
                  {item.message || item.mediaPath || '—'}
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : null}
      {meta && !meta.error && hits.length === 0 ? (
        <div className="semantic-search__empty">
          Ничего не найдено. Попробуйте режим «Ключевые слова», другие формулировки
          или уберите фильтры.
        </div>
      ) : null}
    </>
  );
}

function QueryEntry({ entry, loading, onSwitch }) {
  const isQuestion = entry.intent === 'question';
  return (
    <div className="query-entry">
      <div className="query-entry__head">
        <span className="query-entry__q">«{entry.query}»</span>
        <span>{isQuestion ? 'вопрос профайлу' : 'поиск по переписке'}</span>
        {entry.reason ? <span>· {entry.reason}</span> : null}
      </div>

      {isQuestion ? (
        <div className="custom-query__item">
          <VerdictLine result={entry.answer} />
          {entry.answer?.evidence && entry.answer.evidence.length > 0 ? (
            <div className="custom-query__evidence">
              {entry.answer.evidence.map((ev, i) => (
                <div key={i} className="custom-query__quote">«{ev}»</div>
              ))}
            </div>
          ) : null}
        </div>
      ) : (
        <SearchHits entry={entry} />
      )}

      {onSwitch ? (
        <button
          type="button"
          className="query-intent__switch"
          disabled={loading}
          onClick={() => onSwitch(entry)}
        >
          {isQuestion ? 'Искать по словам' : 'Спросить у профайла'}
        </button>
      ) : null}
    </div>
  );
}

/**
 * Единый поиск: одна строка, один список результатов.
 * Сервер сам решает, вопрос это или поиск; интерфейс показывает, как
 * запрос понят, и позволяет переключить режим.
 */
export default function CustomQuery({ onQuery, onSuggestTags }) {
  const [input, setInput] = useState('');
  const [mode, setMode] = useState('auto');
  const [entries, setEntries] = useState([]);
  const [suggested, setSuggested] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    if (!onSuggestTags) return undefined;
    onSuggestTags()
      .then((tags) => {
        if (!cancelled) setSuggested(Array.isArray(tags) ? tags.slice(0, 8) : []);
      })
      .catch(() => {
        if (!cancelled) setSuggested([]);
      });
    return () => {
      cancelled = true;
    };
  }, [onSuggestTags]);

  const run = async (rawQuery, force = 'auto') => {
    if (!onQuery || loading) return;
    const q = String(rawQuery ?? input).trim();
    if (!q && mode !== 'media') return;
    setLoading(true);
    setError('');
    try {
      const response = await onQuery({ query: q, mode, force });
      const entry = {
        id: `${Date.now()}-${entries.length}`,
        query: q,
        intent: response?.intent === 'question' ? 'question' : 'search',
        reason: response?.reason || '',
        answer: response?.answer?.result ?? null,
        search: response?.search ?? null,
      };
      setEntries((prev) => [entry, ...prev].slice(0, 20));
      setInput('');
    } catch (err) {
      setError(err.message || 'Не удалось выполнить запрос');
    } finally {
      setLoading(false);
    }
  };

  const switchMode = (entry) => run(entry.query, entry.intent === 'question' ? 'search' : 'question');
  const askTag = (tag) => {
    setInput(tag);
    run(tag, 'question');
  };

  return (
    <div className="semantic-search">
      <div className="semantic-search__head">
        <div className="semantic-search__title">Поиск по переписке и вопросы</div>
        <div className="semantic-search__hint">
          Одна строка: ключевые слова, смысл и вложения — или вопрос профайлу.
          Сервер сам понимает, что вы ввели, и показывает это под строкой.
          Фильтры прямо в запросе: {' '}<code>/from:Иван</code>, <code>type:фото</code>,
          {' '}<code>after:2026-01-01</code>, <code>&quot;точная фраза&quot;</code>.
        </div>
      </div>

      <div className="unified-search__modes" role="tablist" aria-label="Режим поиска">
        {SEARCH_MODES.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={mode === item.id}
            className={`unified-search__mode ${mode === item.id ? 'active' : ''}`}
            onClick={() => setMode(item.id)}
            title={item.title}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div className="semantic-search__bar">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') run();
          }}
          placeholder="Например: конфликт на работе, type:видео — или вопрос: Есть ли у автора машина?"
          className="semantic-search__input"
        />
        <button className="secondary-btn semantic-search__btn" disabled={loading} onClick={() => run()}>
          {loading ? 'Ищу...' : 'Найти'}
        </button>
      </div>

      {error ? <div className="semantic-search__error">{error}</div> : null}

      {entries.length > 0 ? (
        <div className="semantic-search__results">
          {entries.map((entry) => (
            <QueryEntry key={entry.id} entry={entry} loading={loading} onSwitch={switchMode} />
          ))}
        </div>
      ) : null}

      <div className="custom-query__tags">
        {POPULAR_TAGS.map((t) => (
          <button key={t} className="kw-chip custom-query__tag" disabled={loading} onClick={() => askTag(t)} title={`Спросить про: ${t}`}>
            #{t}
          </button>
        ))}
      </div>

      {suggested.length > 0 ? (
        <div className="custom-query__suggest">
          <div className="custom-query__suggest-title">Похоже, в чате есть эти темы — спросить?</div>
          <div className="custom-query__tags">
            {suggested.map((s) => (
              <button key={s.tag} className="int-chip custom-query__tag" disabled={loading} onClick={() => askTag(s.tag)} title={`Упоминаний: ${s.mentions}`}>
                {s.tag} <span className="chip-conf">×{s.mentions}</span>
              </button>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}
