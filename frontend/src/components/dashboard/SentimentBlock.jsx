import FeatureRow from './FeatureRow.jsx';
import { NOTES } from '../../constants/modelNotes.js';

function pct(part, total) {
  if (!total) return 0;
  return Math.round((part / total) * 100);
}

function ScoreBadge({ score }) {
  const value = Number(score) || 0;
  const color = value > 0.15 ? '#10b981' : value < -0.15 ? '#f43f5e' : '#94a3b8';
  const sign = value > 0 ? '+' : '';
  return (
    <span style={{ color, fontWeight: 600 }}>
      {sign}
      {value.toFixed(2)}
    </span>
  );
}

/**
 * Тональность и грубость — каждый показатель отдельной строкой.
 *
 * Эмоции (радость/гнев/…) больше не выводятся: профиль отвечает на вопрос
 * «какая тональность и есть ли грубость», а не «что человек чувствует».
 * Источник классов — модель эмоций, сведённая к pos/neu/neg.
 */
export default function SentimentBlock({ sentiment }) {
  if (!sentiment) return null;

  const total =
    (sentiment.positive || 0) + (sentiment.neutral || 0) + (sentiment.negative || 0);
  const timeline = sentiment.timeline || [];
  const profanity = sentiment.profanity || { messages: 0, share: 0, examples: [] };
  const aggression = sentiment.aggression || { messages: 0, share: 0, examples: [] };
  const negatives = sentiment.negativeExamples || [];

  return (
    <>
      <FeatureRow
        label="Индекс тональности"
        value={
          <>
            <ScoreBadge score={sentiment.score} />
            <span className="feature-hint"> · {sentiment.label || 'не определена'}</span>
          </>
        }
        note={`сообщений в выборке: ${total}`}
        explanation={
          <>
            <p className="explain-text">{NOTES.sentiment}</p>
            <p className="explain-text">{NOTES.tonality}</p>
          </>
        }
      />

      <FeatureRow
        label="Динамика по дням"
        value={`${timeline.length} дн.`}
        explanation={<p className="explain-text">{NOTES.timeline}</p>}
        wide
      >
        {timeline.slice(-14).map((day) => {
          const dayTotal = (day.positive || 0) + (day.neutral || 0) + (day.negative || 0);
          return (
            <div key={day.date} className="sentiment-day">
              <span className="sentiment-day__date">{day.date}</span>
              <div className="tonality-track sentiment-day__track">
                <div style={{ width: `${pct(day.positive, dayTotal)}%`, background: '#10b981' }} />
                <div style={{ width: `${pct(day.neutral, dayTotal)}%`, background: '#64748b' }} />
                <div style={{ width: `${pct(day.negative, dayTotal)}%`, background: '#f43f5e' }} />
              </div>
              <span className="sentiment-day__score">
                <ScoreBadge score={day.score} />
              </span>
            </div>
          );
        })}
      </FeatureRow>

      <FeatureRow
        label="Мат"
        value={`${profanity.messages || 0} сообщ. (${Math.round((profanity.share || 0) * 100)}%)`}
        explanation={<p className="explain-text">{NOTES.profanity}</p>}
      >
        <ExampleChips examples={profanity.examples} />
      </FeatureRow>

      <FeatureRow
        label="Угрозы и оскорбления"
        value={`${aggression.messages || 0} сообщ. (${Math.round((aggression.share || 0) * 100)}%)`}
        explanation={<p className="explain-text">{NOTES.aggression}</p>}
      >
        <ExampleChips examples={aggression.examples} />
      </FeatureRow>

      <FeatureRow
        label="Самые негативные"
        value={`${negatives.length} сообщ.`}
        explanation={<p className="explain-text">{NOTES.sentiment}</p>}
      >
        {negatives.map((item, index) => (
          <div key={index} className="sentiment-quote">
            «{item.text}»
            {item.date ? <span className="sentiment-quote__date">{item.date}</span> : null}
          </div>
        ))}
      </FeatureRow>
    </>
  );
}

function ExampleChips({ examples }) {
  if (!examples || !examples.length) return null;
  return (
    <div className="explain-chips">
      {examples.slice(0, 3).map((example, index) => (
        <span key={index} className="explain-chip">
          «{example}»
        </span>
      ))}
    </div>
  );
}
