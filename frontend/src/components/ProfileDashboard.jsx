import { useState } from 'react';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  BarChart2,
  CheckCircle2,
  Contact,
  FileDown,
  FileText,
  HelpCircle,
  Loader2,
  ShieldAlert,
  Upload,
  UserCheck,
} from 'lucide-react';
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import CustomQuery from './CustomQuery.jsx';
import RiskCategoriesRow from './RiskCategoriesRow.jsx';
import SentimentBlock from './dashboard/SentimentBlock.jsx';
import IdentifiersBlock from './dashboard/IdentifiersBlock.jsx';
import LinkProfileBlock from './dashboard/LinkProfileBlock.jsx';
import ProfileHistoryBlock from './dashboard/ProfileHistoryBlock.jsx';
import FeatureRow, { ExplainQuote, ExplainStat } from './dashboard/FeatureRow.jsx';
import { NOTES } from '../constants/modelNotes.js';

const WEEKDAYS = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'];

function pct(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  return `${Math.round(n * 100)}%`;
}

/** Один и тот же вид меню у всех признаков: текст метода + цифры разбора. */
function Note({ text, children }) {
  return (
    <>
      <p className="explain-text">{text}</p>
      {children}
    </>
  );
}

/* ------------------------------------------------------------------ */
/* Разборы (внутри меню объяснения)                                    */
/* ------------------------------------------------------------------ */

function GenderDetail({ debug }) {
  if (!debug || !(debug.forms || []).length) return null;
  const total = debug.totalScore || 0;
  const mascPct = total > 0 ? Math.round((debug.mascScore / total) * 100) : 0;
  const femPct = total > 0 ? 100 - mascPct : 0;

  return (
    <div className="explain-detail">
      <ExplainStat name="мужские формы" value={`${debug.mascScore} (${mascPct}%)`} />
      <ExplainStat name="женские формы" value={`${debug.femaleScore} (${femPct}%)`} />
      <ExplainStat
        name="форм от автора / третьих лиц"
        value={`${debug.authorForms} / ${debug.thirdPartyForms}`}
      />
      <ExplainStat name="источник" value={debug.source} />
      <div className="explain-bar" title={`мужской ${mascPct}% / женский ${femPct}%`}>
        <div className="explain-bar__masc" style={{ width: `${mascPct}%` }} />
        <div className="explain-bar__femn" style={{ width: `${femPct}%` }} />
      </div>
      {(debug.explicitMatches || []).length > 0 ? (
        <div className="explain-line">
          <span className="explain-tag explain-tag--author">самоопределение</span>
          {debug.explicitMatches.map((m) => `«${m.phrase}» → ${m.gender}`).join('; ')}
        </div>
      ) : null}
      <div className="explain-list">
        {(debug.forms || []).map((form, index) => (
          <div key={`${form.word}-${index}`} className="explain-line">
            <span className={`explain-tag ${form.author ? 'explain-tag--author' : 'explain-tag--third'}`}>
              {form.author ? 'автор' : '3-е лицо'}
            </span>
            <b>{form.word}</b>
            <span className="explain-muted">×{form.weight}</span>
            <span className="explain-clause">{form.clause}</span>
          </div>
        ))}
      </div>
      {(debug.skipped || []).length > 0 ? (
        <div className="explain-line">
          <span className="explain-tag">пропущено</span>
          {[...new Set(debug.skipped.map((s) => s.word))].join(', ')}
        </div>
      ) : null}
    </div>
  );
}

function AgeDetail({ debug }) {
  if (!debug) return null;
  const fromBirthday = debug.source === 'birthday';
  const fromLlm = debug.source === 'llm';
  const fromEvents = debug.source === 'events';
  const hasScores = debug.scores && Object.keys(debug.scores).length > 0;
  const hasLlm = Boolean(debug.llmYears || debug.llmQuote);
  const hasEvents = Boolean(debug.eventsMedian || debug.eventsLow);
  if (!fromBirthday && !fromLlm && !hasScores && !hasLlm && !hasEvents) return null;
  const bands = hasScores ? Object.entries(debug.scores).sort((a, b) => b[1] - a[1]) : [];
  return (
    <div className="explain-detail">
      {fromBirthday ? (
        <>
          <ExplainStat name="источник" value="дата рождения в профиле" />
          {debug.ageYears ? <ExplainStat name="лет на дату переписки" value={debug.ageYears} /> : null}
          {debug.note ? <p className="explain-muted">{debug.note}</p> : null}
        </>
      ) : null}
      {fromLlm ? (
        <>
          <ExplainStat name="источник" value="ответ LLM по цитате" />
          {debug.ageYears ? <ExplainStat name="лет" value={debug.ageYears} /> : null}
          {debug.note ? <p className="explain-muted">{debug.note}</p> : null}
        </>
      ) : null}
      {hasLlm && !fromLlm ? (
        <>
          <ExplainStat name="LLM-проверка возраста" value={`${debug.llmYears} лет · ${Math.round((debug.llmConfidence || 0) * 100)}%`} />
          {debug.llmQuote ? <ExplainQuote text={debug.llmQuote} /> : null}
          {debug.llmNote ? <p className="explain-muted">{debug.llmNote}</p> : null}
        </>
      ) : null}
      {hasEvents ? (
        <>
          <ExplainStat
            name={fromEvents ? 'источник' : 'оценка по событиям (не решающая)'}
            value={
              debug.eventsMedian
                ? `${debug.eventsMedian} лет · диапазон ${debug.eventsLow ?? '—'}–${debug.eventsHigh ?? '—'}`
                : 'противоречивые события'
            }
          />
          {debug.eventsNote ? <p className="explain-muted">{debug.eventsNote}</p> : null}
          {(debug.eventsSignals || []).length > 0 ? (
            <div className="explain-list">
              {debug.eventsSignals.map((signal, index) => (
                <div key={`${signal.name}-${index}`} className="explain-line">
                  <span className="explain-tag">{signal.name}</span>
                  <span className="explain-muted">
                    {signal.low}–{signal.high} лет · вес {signal.weight}
                  </span>
                  {signal.quote ? <span className="explain-clause">«{signal.quote}»</span> : null}
                </div>
              ))}
            </div>
          ) : null}
        </>
      ) : null}
      {bands.map(([band, score]) => (
        <ExplainStat key={band} name={band} value={score} />
      ))}
      {hasScores ? (
        <ExplainStat name="доля лучшей категории" value={pct(debug.share)} />
      ) : null}
      {(debug.hits || []).length > 0 ? (
        <div className="explain-list">
          {debug.hits.map((hit, index) => (
            <div key={`${hit.band}-${index}`} className="explain-line">
              <span className="explain-tag">{hit.count}×</span>
              <span className="explain-muted">вес {hit.weight}</span>
              <span className="explain-clause">{hit.band}</span>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Строки признаков                                                    */
/* ------------------------------------------------------------------ */

function GenderRow({ demographics }) {
  return (
    <FeatureRow
      label="Пол"
      value={demographics?.gender || 'Не определено'}
      confidence={demographics?.genderConfidence}
      note="морфология pymorphy3"
      explanation={
        <Note text={NOTES.gender}>
          <Note text={NOTES.genderConfidence} />
          <GenderDetail debug={demographics?.genderDebug} />
        </Note>
      }
    />
  );
}

function AgeRow({ demographics }) {
  const source = demographics?.ageDebug?.source;
  const note =
    source === 'birthday'
      ? 'дата рождения в профиле'
      : source === 'llm'
        ? 'ответ LLM по цитате'
        : source === 'events'
          ? 'оценка по событиям'
          : 'веса маркеров этапа';
  return (
    <FeatureRow
      label="Возраст"
      value={demographics?.age || 'Не определено'}
      confidence={demographics?.ageConfidence}
      note={note}
      explanation={
        <Note text={NOTES.age}>
          <Note text={NOTES.ageConfidence} />
          <AgeDetail debug={demographics?.ageDebug} />
        </Note>
      }
    />
  );
}

function OccupationRow({ demographics }) {
  const source = demographics?.occupationSource;
  const note =
    source === 'llm' ? 'ответ LLM по цитате' : source === 'both' ? 'текст + LLM' : 'извлечение из текста';
  const quotes = demographics?.occupationEvidence || [];
  return (
    <FeatureRow
      label="Занятость"
      value={demographics?.occupation || 'Не определена'}
      confidence={demographics?.occupationConfidence}
      note={note}
      explanation={
        <Note text={NOTES.occupation}>
          <Note text={NOTES.occupationConfidence} />
          {quotes.map((quote, index) => (
            <ExplainQuote key={index} text={quote} />
          ))}
          {quotes.length === 0 ? <p className="explain-muted">Цитат нет — вывод не подтверждён.</p> : null}
        </Note>
      }
    />
  );
}

function LocationRow({ location }) {
  const places = Array.isArray(location?.locations) ? location.locations.slice(0, 5) : [];
  const hasGuess = (location?.confidence ?? 0) > 0 || places.length > 0;
  const quotes = location?.evidence || [];
  const multi = places.length > 1;
  return (
    <FeatureRow
      label="Местоположение"
      value={
        multi ? (
          <div className="location-chips">
            {places.map((place, index) => (
              <span
                key={`${place.name}-${index}`}
                className="location-chip"
                title={place.evidence?.[0] || ''}
              >
                {place.name}
                {typeof place.confidence === 'number' ? (
                  <span className="location-chip__conf">{Math.round(place.confidence * 100)}%</span>
                ) : null}
              </span>
            ))}
          </div>
        ) : (
          <>
            {location?.value || 'Не определён'}
            {!hasGuess ? <span className="feature-hint"> (гео-упоминаний в текстах нет)</span> : null}
          </>
        )
      }
      confidence={location?.confidence}
      note={hasGuess ? (multi ? `найдено мест: ${places.length}` : location?.method || null) : null}
      explanation={
        <Note text={NOTES.location}>
          <Note text={NOTES.locationConfidence} />
          {multi ? <Note text={NOTES.locationList} /> : null}
          {places.length > 0 ? (
            <div className="explain-list">
              {places.map((place, index) => (
                <div key={`${place.name}-${index}`} className="explain-line">
                  <b>{place.name}</b>
                  <span className="explain-muted">{Math.round((place.confidence || 0) * 100)}%</span>
                  <span className="explain-tag">{place.method || 'text'}</span>
                  {place.evidence?.[0] ? <span className="explain-clause">«{place.evidence[0]}»</span> : null}
                </div>
              ))}
            </div>
          ) : null}
          {places.length === 0
            ? quotes.map((quote, index) => <ExplainQuote key={index} text={quote} />)
            : null}
          {places.length === 0 && quotes.length === 0 ? (
            <p className="explain-muted">Цитат нет — вывод не подтверждён.</p>
          ) : null}
          {location?.timezoneNote ? (
            <p className="explain-muted">{location.timezoneNote}</p>
          ) : null}
          <Note text={NOTES.timezone} />
        </Note>
      }
    />
  );
}

function GenderConsistencyRow({ demographics }) {
  const consistency = demographics?.genderConsistency;
  if (!consistency) return null;
  const mismatch = Boolean(consistency.mismatch);
  return (
    <FeatureRow
      label="Согласованность рода"
      value={
        mismatch
          ? consistency.direction === 'female_verdict_male_forms'
            ? 'женский вердикт, мужские формы'
            : 'мужской вердикт, женские формы'
          : 'расхождений не найдено'
      }
      confidence={mismatch ? consistency.confidence : 0}
      note={
        consistency.source === 'llm'
          ? 'проверка LLM'
          : consistency.source === 'morphology'
            ? 'формы автора'
            : null
      }
      explanation={
        <Note text={NOTES.genderConsistency}>
          {consistency.note ? <p className="explain-muted">{consistency.note}</p> : null}
          {mismatch && consistency.quote ? <ExplainQuote text={consistency.quote} /> : null}
          {mismatch ? <Note text={NOTES.genderConfidence} /> : null}
        </Note>
      }
    />
  );
}

function SubscriptionsRow({ subscriptions }) {
  const list = Array.isArray(subscriptions) ? subscriptions.filter(Boolean) : [];
  if (!list.length) return null;
  return (
    <FeatureRow
      label="Подписки"
      value={
        <div className="interest-chips">
          {list.slice(0, 12).map((s, i) => (
            <span
              key={`${s.index ?? i}-${s.id ?? i}`}
              className="int-chip"
              title={`${s.type || ''} · сообщений: ${s.messageCount ?? 0}`}
            >
              {s.name || 'Без названия'}
            </span>
          ))}
        </div>
      }
      note={`${list.length} шт.`}
      explanation={<Note text={NOTES.subscriptions} />}
    />
  );
}

function InterestsRow({ topics }) {
  const list = (Array.isArray(topics) ? topics : []).filter(
    (topic) =>
      topic &&
      Number(topic.confidence) > 0 &&
      !String(topic.name || '').toLowerCase().startsWith('интересы не выражены') &&
      !String(topic.name || '').toLowerCase().startsWith('мало данных'),
  );
  const best = list.reduce((max, topic) => Math.max(max, Number(topic.confidence) || 0), 0);
  const sourceLabel = (source) =>
    source === 'subscriptions' ? 'из подписок' : source === 'both' ? 'переписка + подписки' : 'из переписки';
  return (
    <FeatureRow
      label="Интересы"
      value={
        list.length ? (
          <div className="interest-chips">
            {list.slice(0, 8).map((topic, index) => (
              <span
                key={`${topic.name}-${index}`}
                className="int-chip"
                title={(topic.evidence || [])[0] || ''}
              >
                {topic.name}
                <span className="chip-conf">{pct(topic.confidence)}</span>
              </span>
            ))}
          </div>
        ) : (
          'Не выражены'
        )
      }
      confidence={list.length ? best : undefined}
      note={list.length ? `тем: ${list.length}` : null}
      explanation={
        <Note text={NOTES.interests}>
          {list.length ? (
            <div className="explain-list">
              {list.map((topic, index) => (
                <div key={`${topic.name}-${index}`} className="explain-line">
                  <b>{topic.name}</b>
                  <span className="explain-muted">{pct(topic.confidence)}</span>
                  <span className="explain-tag">{sourceLabel(topic.source)}</span>
                  {topic.evidence?.[0] ? (
                    <span className="explain-clause">«{topic.evidence[0]}»</span>
                  ) : null}
                </div>
              ))}
            </div>
          ) : (
            <p className="explain-muted">
              Кластеризация не нашла устойчивых тем: слишком мало сообщений или
              темы не повторяются.
            </p>
          )}
          <Note text={NOTES.interestsLimits} />
        </Note>
      }
    />
  );
}

function TonalityRow({ tonality }) {
  if (!tonality) return null;
  return (
    <FeatureRow
      label="Тональность"
      value={
        <span className="tonality-nums">
          <span className="t-pos">+{tonality.positive}%</span>
          <span className="t-neu">~{tonality.neutral}%</span>
          <span className="t-neg">−{tonality.negative}%</span>
        </span>
      }
      confidence={tonality?.confidence}
      note="модель эмоций → 3 класса"
      explanation={<Note text={NOTES.tonality} />}
    >
      <div className="tonality-track">
        <div className="bar-pos" style={{ width: `${tonality.positive}%` }} />
        <div className="bar-neu" style={{ width: `${tonality.neutral}%` }} />
        <div className="bar-neg" style={{ width: `${tonality.negative}%` }} />
      </div>
    </FeatureRow>
  );
}

function KeywordsRow({ keywords }) {
  if (!keywords || !keywords.length) return null;
  return (
    <FeatureRow
      label="Ключевые слова"
      value={
        <div className="kw-chips">
          {keywords.slice(0, 10).map((w, i) => (
            <span key={i} className="kw-chip">
              {w.keyword}
              <span className="chip-conf">{pct(w.confidence)}</span>
            </span>
          ))}
        </div>
      }
      explanation={<Note text={NOTES.keywords} />}
    />
  );
}

function PatternsRow({ patterns }) {
  if (!patterns || !patterns.length) return null;
  return (
    <FeatureRow
      label="Паттерны речи"
      value={
        <div className="patterns-mini">
          {patterns.slice(0, 5).map((p, i) => (
            <span key={i} className="pat-item">
              {p.pattern}
              <span className="pat-conf">{pct(p.confidence)}</span>
            </span>
          ))}
        </div>
      }
      note={`${patterns.length} шт.`}
      explanation={<Note text={NOTES.patterns} />}
    />
  );
}

function ActivityRows({ activity }) {
  if (!activity) return null;
  const hourly = Array.isArray(activity.hourlyCounts) ? activity.hourlyCounts : [];
  const weekday = Array.isArray(activity.weekdayCounts) ? activity.weekdayCounts : [];
  const hasDates = (activity.totalWithDates ?? 0) > 0;

  const hourlyData = hourly.map((count, h) => ({ hour: `${String(h).padStart(2, '0')}:00`, count }));
  const weekdayData = weekday.map((count, i) => ({ day: WEEKDAYS[i], count }));
  const peakHours = (activity.peakHours || []).map((h) => `${String(h).padStart(2, '0')}:00`).join(', ');

  return (
    <>
      <FeatureRow
        label="Хронотип"
        value={activity.chronotype || '—'}
        confidence={activity.chronotypeConfidence}
        note="по пиковым часам"
        explanation={<Note text={NOTES.activity} />}
      />
      <FeatureRow
        label="Окно активности"
        value={activity.activeWindow || '—'}
        note="80% сообщений"
        explanation={<Note text={NOTES.activity} />}
      />
      <FeatureRow
        label="Пик-часы"
        value={peakHours || '—'}
        explanation={<Note text={NOTES.activity} />}
      />
      <FeatureRow
        label="Пик-дни"
        value={(activity.peakWeekdays || []).join(', ') || '—'}
        explanation={<Note text={NOTES.activity} />}
      />
      <FeatureRow
        label="Сообщений с датами"
        value={`${activity.totalWithDates ?? 0}`}
        note={hasDates ? null : 'дат в экспорте нет'}
        explanation={<Note text={NOTES.activity} />}
      />
      {hasDates ? (
        <>
          <FeatureRow
            label="Суточный профиль"
            value="сообщений по часам"
            explanation={<Note text={NOTES.activity} />}
            wide
          >
            <ResponsiveContainer width="100%" height={160}>
              <BarChart data={hourlyData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <XAxis dataKey="hour" stroke="#64748b" fontSize={11} interval={2} tickLine={false} />
                <YAxis stroke="#64748b" fontSize={11} tickLine={false} allowDecimals={false} />
                <Tooltip
                  formatter={(val) => [`${val} сообщ.`, 'Сообщений']}
                  labelFormatter={(label) => `Время: ${label}`}
                  contentStyle={{ background: '#0b1220', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }}
                />
                <Bar dataKey="count" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </FeatureRow>
          <FeatureRow
            label="Недельный профиль"
            value="сообщений по дням"
            explanation={<Note text={NOTES.activity} />}
            wide
          >
            <ResponsiveContainer width="100%" height={130}>
              <BarChart data={weekdayData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <XAxis dataKey="day" stroke="#64748b" fontSize={12} tickLine={false} />
                <YAxis stroke="#64748b" fontSize={11} tickLine={false} allowDecimals={false} />
                <Tooltip
                  formatter={(val) => [`${val} сообщ.`, 'Сообщений']}
                  labelFormatter={(label) => `День: ${label}`}
                  contentStyle={{ background: '#0b1220', border: '1px solid #334155', borderRadius: 8, color: '#f8fafc' }}
                />
                <Bar dataKey="count" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
            <div className="feature-hint">{activity.timezoneNote}</div>
          </FeatureRow>
        </>
      ) : (
        <div className="feature-note-block">
          Нет дат в экспорте — временные паттерны недоступны. Загрузите оригинальный JSON из Telegram Desktop.
        </div>
      )}
    </>
  );
}

function StyleRow({ nlpAnalysis }) {
  return (
    <FeatureRow
      label="Стиль общения"
      value={nlpAnalysis?.communicationStyle || '—'}
      confidence={nlpAnalysis?.communicationStyleConfidence}
      note="zero-shot, Laya"
      explanation={<Note text={NOTES.style} />}
    />
  );
}

function ReportBlock({ report }) {
  if (!report || (!report.summary && !(report.details || []).length)) {
    return <div className="feature-note-block">Отчёт пуст: не хватает данных для сводки.</div>;
  }
  return (
    <FeatureRow
      label="Сводный отчёт"
      value={<p className="report-summary">{report.summary}</p>}
      explanation={<Note text={NOTES.report} />}
      wide
    >
      {report.llmUsed && report.llmSummary ? (
        <div className="llm-summary">
          <div className="llm-summary-title">Версия от языковой модели (Qwen3-0.6B)</div>
          <p className="llm-summary-text">{report.llmSummary}</p>
        </div>
      ) : null}
      {(report.details || []).length > 0 ? (
        <ul className="report-list">
          {(report.details || []).map((d, i) => (
            <li key={i}>{d}</li>
          ))}
        </ul>
      ) : null}
    </FeatureRow>
  );
}

/* ------------------------------------------------------------------ */
/* Дашборд                                                             */
/* ------------------------------------------------------------------ */

export default function ProfileDashboard({
  data,
  subscriptions = [],
  onBack,
  onQuery,
  onSuggestTags,
  onExportDocx,
  onExportPdf,
  onReset,
  onReanalyze = null,
  exportState = { status: 'idle' },
  error = '',
}) {
  const [activeTab, setActiveTab] = useState('overview');
  const exporting = exportState?.status === 'working';

  const { demographics, nlpAnalysis } = data;
  const activity = data.activity || null;
  const location = data.location || null;
  const report = data.report || null;
  const riskCategories = data.riskCategories || [];
  const subs = (subscriptions && subscriptions.length ? subscriptions : data.subscriptions) || [];
  const processedMessages = data.meta?.processedMessages ?? 0;
  const isLowData = processedMessages < 30 || report?.lowDataWarning;

  // Порядок в DOM — логический. CSS (column-reverse) выкладывает пункты снизу
  // вверх: «Отчёт» оказывается внизу, «Спросить» — сверху.
  const tabs = [
    { id: 'report', label: 'Отчёт', icon: FileText },
    { id: 'overview', label: 'Обзор и демография', icon: UserCheck },
    { id: 'activity', label: 'Активность и поведение', icon: BarChart2 },
    { id: 'semantics', label: 'Тональность', icon: Activity },
    { id: 'risk', label: 'Категории риска', icon: ShieldAlert },
    { id: 'contacts', label: 'Контакты и ссылки', icon: Contact },
  ];
  if (onQuery) {
    tabs.push({ id: 'questions', label: 'Поиск и вопросы', icon: HelpCircle });
  }

  return (
    <div className="app-theme app-shell">
      {/* Боковая панель как в чат-интерфейсах: разделы слева, во всю высоту.
          Пункты выкладываются снизу вверх (column-reverse), «Отчёт» — внизу. */}
      <aside className="app-sidebar">
        <div className="sidebar-brand">
          <button className="icon-button" onClick={onBack} title="Назад к выбору пользователя/чата">
            <ArrowLeft size={20} color="#fff" />
          </button>
          <div className="sidebar-brand__text">
            <span className="sidebar-brand__label">Профиль</span>
            <span className="sidebar-brand__name" title={data.username}>
              {data.username}
            </span>
          </div>
        </div>

        <nav className="side-tabs" aria-label="Разделы профиля">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                className={`tab-btn ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
                aria-current={activeTab === tab.id ? 'page' : undefined}
                title={tab.label}
              >
                <Icon size={17} /> <span className="tab-btn__label">{tab.label}</span>
                {tab.id === 'risk' && riskCategories.length ? (
                  <span className="tab-badge">{riskCategories.length}</span>
                ) : null}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-foot">
          {data.meta?.computeMode ? (
            <div className="sidebar-mode">
              Вычисления: {data.meta.computeMode === 'cuda' ? 'GPU' : 'CPU'}
            </div>
          ) : null}
          {onReset ? (
            <button className="sidebar-reset" onClick={onReset} title="Загрузить другой файл JSON">
              <Upload size={16} /> Загрузить другой файл
            </button>
          ) : null}
          <div className="sidebar-note">
            ⚠️ Учебно-исследовательский прототип. Оценки вероятностны, а не
            утверждения о личности.
          </div>
        </div>
      </aside>

      <div className="app-main">
        <main className="compact-main">
        <div className="content-toolbar">
          {onExportDocx ? (
            <button
              className="toolbar-btn"
              onClick={onExportDocx}
              disabled={exporting}
              title="Скачать отчёт в DOCX"
            >
              {exporting && exportState?.format === 'docx' ? (
                <Loader2 size={15} className="spin-icon" />
              ) : (
                <FileText size={15} />
              )}
              {exporting && exportState?.format === 'docx' ? 'Готовим DOCX…' : 'Скачать DOCX'}
            </button>
          ) : null}
          {onExportPdf ? (
            <button
              className="toolbar-btn"
              onClick={onExportPdf}
              disabled={exporting}
              title="Скачать отчёт в PDF"
            >
              {exporting && exportState?.format === 'pdf' ? (
                <Loader2 size={15} className="spin-icon" />
              ) : (
                <FileDown size={15} />
              )}
              {exporting && exportState?.format === 'pdf' ? 'Готовим PDF…' : 'Скачать PDF'}
            </button>
          ) : null}
        </div>

        {exportState && exportState.status !== 'idle' ? (
          <div
            className={`export-banner export-banner--${exportState.status}`}
            role={exportState.status === 'error' ? 'alert' : 'status'}
            aria-live="polite"
          >
            {exportState.status === 'working' ? (
              <Loader2 size={16} className="spin-icon" />
            ) : exportState.status === 'done' ? (
              <CheckCircle2 size={16} />
            ) : (
              <AlertCircle size={16} />
            )}
            <div className="export-banner__text">
              <b>
                {exportState.status === 'working'
                  ? `Готовим ${String(exportState.format || '').toUpperCase()}`
                  : exportState.status === 'done'
                    ? 'Файл сформирован'
                    : 'Экспорт не удался'}
              </b>
              <span>
                {exportState.status === 'working'
                  ? ' Файл собирается на сервере из уже посчитанного профиля. Обычно 1–3 секунды; если профиль ещё не в кэше — до нескольких минут, экран при этом не зависает.'
                  : ` ${exportState.message || ''}`}
              </span>
            </div>
          </div>
        ) : null}

        {error && (!exportState || exportState.status !== 'error') ? (
          <div className="export-banner export-banner--error" role="alert">
            <AlertCircle size={16} />
            <div className="export-banner__text">{error}</div>
          </div>
        ) : null}

        {data.meta?.usedCache ? (
          <div className="cache-banner">
            <div className="cache-banner__text">
              <b>Показан сохранённый результат.</b> Профиль взят из кэша сервера
              без повторного расчёта.
            </div>
            {onReanalyze ? (
              <button className="secondary-btn cache-banner__btn" onClick={onReanalyze}>
                Пересчитать заново
              </button>
            ) : null}
          </div>
        ) : null}

        {isLowData ? (
          <div className="low-data-banner">
            <AlertTriangle size={20} className="low-data-icon" />
            <div>
              <b>Мало данных для устойчивого профиля ({processedMessages} сообщений).</b>
              <span> Результаты являются предварительной гипотезой. Для точности рекомендуется от 50+ сообщений.</span>
            </div>
          </div>
        ) : null}

        <div className="profile-content">
            {activeTab === 'report' && (
              <section className="card tab-content">
                <ReportBlock report={report} />
              </section>
            )}

            {activeTab === 'overview' && (
              <section className="card tab-content">
                <GenderRow demographics={demographics} />
                <GenderConsistencyRow demographics={demographics} />
                <AgeRow demographics={demographics} />
                <OccupationRow demographics={demographics} />
                <LocationRow location={location} />
                <InterestsRow topics={data.topicsAndInterests} />
                <SubscriptionsRow subscriptions={subs} />
              </section>
            )}

            {activeTab === 'activity' && (
              <section className="card tab-content">
                <ActivityRows activity={activity} />
                <StyleRow nlpAnalysis={nlpAnalysis} />
                <PatternsRow patterns={nlpAnalysis?.speechPatterns} />
              </section>
            )}

            {activeTab === 'semantics' && (
              <section className="card tab-content">
                <TonalityRow tonality={nlpAnalysis?.tonality} />
                <SentimentBlock sentiment={nlpAnalysis?.sentiment} />
                <KeywordsRow keywords={nlpAnalysis?.keywords} />
              </section>
            )}

            {activeTab === 'risk' && (
              <section className="card tab-content">
                <RiskCategoriesRow categories={riskCategories} />
              </section>
            )}

            {activeTab === 'contacts' && (
              <section className="card tab-content">
                <ProfileHistoryBlock history={data.profileHistory} />
                <IdentifiersBlock identifiers={data.identifiers} />
                <LinkProfileBlock links={data.links} />
              </section>
            )}

            {activeTab === 'questions' && onQuery && (
              <section className="card tab-content">
                <CustomQuery
                  onQuery={onQuery}
                  onSuggestTags={onSuggestTags}
                />
              </section>
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
