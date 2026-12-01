import { ShieldCheck, Gavel } from 'lucide-react';
import FeatureRow, { ExplainQuote, ExplainStat } from './dashboard/FeatureRow.jsx';
import { NOTES } from '../constants/modelNotes.js';

/**
 * Категории риска (services/risk.py) — по категории на строку.
 *
 * Вердикт = confidence + цитаты. Ставят его только эмбеддинги и zero-shot
 * модель; словарь лишь отбирает сообщения, которые стоит проверить. Кнопка
 * «?» раскрывает разбор: вклад каждого слоя, цитаты, правовая база и
 * ограничение метода. Чужая речь (форварды, новости, цитаты) отсекается
 * до всех слоёв и вердикта не даёт.
 */

function clamp01(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 0;
  return Math.max(0, Math.min(1, num));
}

function RiskExplanation({ item }) {
  const signals = item.signals || {};
  const evidence = item.evidence || [];
  return (
    <>
      <p className="explain-text">{NOTES.risk}</p>
      <div className="explain-detail">
        <ExplainStat name="словарь (только отбор)" value={`${Math.round(clamp01(signals.rules) * 100)}%`} />
        <ExplainStat name="эмбеддинги EmbeddingGemma" value={`${Math.round(clamp01(signals.embed) * 100)}%`} />
        <ExplainStat name="модель GLiNER2.5" value={`${Math.round(clamp01(signals.gliner) * 100)}%`} />
        {typeof signals.llm === 'number' ? (
          <ExplainStat name="LLM-проверка участия" value={`${Math.round(clamp01(signals.llm) * 100)}%`} />
        ) : null}
        {typeof signals.guard === 'number' ? (
          <ExplainStat name="проверка политики" value={`${Math.round(clamp01(signals.guard) * 100)}%`} />
        ) : null}
        <ExplainStat name="упоминаний в речи автора" value={item.mentions ?? 0} />
      </div>
      {evidence.length > 0 ? (
        <div className="explain-detail">
          {evidence.map((quote, index) => (
            <ExplainQuote key={index} text={quote} />
          ))}
        </div>
      ) : (
        <p className="explain-muted">Цитат нет — уверенность снижена, вердикт держится без доказательств.</p>
      )}
      {item.legalBasis ? (
        <div className="explain-line explain-legal">
          <Gavel size={13} /> {item.legalBasis}
        </div>
      ) : null}
    </>
  );
}

export default function RiskCategoriesRow({ categories = [] }) {
  const items = Array.isArray(categories) ? categories : [];

  if (!items.length) {
    return (
      <div className="risk-empty">
        <ShieldCheck size={18} className="risk-empty-icon" />
        <div>
          <b>Категории риска не выявлены.</b>
          <div className="risk-empty-note">
            Детектор проверяет переписку по семи категориям (наркотики, оружие,
            порнография, экстремизм, азартные игры, финансовые схемы, мошенничество).
            Учитывается только речь автора: пересланные сообщения, новости и цитаты
            не приписываются человеку.
          </div>
        </div>
      </div>
    );
  }

  return (
    <>
      {items.map((item) => {
        return (
          <FeatureRow
            key={item.category}
            label={item.name || item.category}
            value={
              item.mentions ? (
                <span className="risk-value">
                  <span className="risk-mentions">упоминаний: {item.mentions}</span>
                </span>
              ) : null
            }
            confidence={item.confidence}
            note={(item.evidence || []).length ? 'есть цитаты' : 'цитат нет'}
            explanation={<RiskExplanation item={item} />}
          >
            {(item.evidence || []).length > 0 ? (
              <ul className="risk-evidence">
                {(item.evidence || []).map((quote, index) => (
                  <li key={`${item.category}-${index}`}>«{quote}»</li>
                ))}
              </ul>
            ) : null}
          </FeatureRow>
        );
      })}
      <div className="risk-note">
        Оценка вероятностная, опирается на приведённые цитаты и не является
        основанием для каких-либо выводов о человеке. Решение всегда за человеком.
      </div>
    </>
  );
}
