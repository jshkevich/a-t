import { Contact } from 'lucide-react';
import FeatureRow, { ExplainQuote, ExplainStat } from './FeatureRow.jsx';
import { NOTES } from '../../constants/modelNotes.js';

/**
 * Контакты и ссылки автора (services/identifiers.py).
 *
 * Это извлечение, а не вердикт: показываем, что человек сам написал о себе —
 * телефон, email, адрес, профили соцсетей, мессенджеры и ссылки. Считается
 * только речь автора: пересланные сообщения пропускаются, поэтому номер из
 * форварда или новости контактом человека не становится.
 */

const GROUPS = [
  { key: 'phones', label: 'Телефоны', note: 'любой формат' },
  { key: 'emails', label: 'Email', note: 'адрес почты' },
  { key: 'addresses', label: 'Адреса', note: 'улица, район, дом' },
  { key: 'socials', label: 'Соцсети', note: 'профили и ссылки' },
  { key: 'messengers', label: 'Мессенджеры', note: 'Telegram, WhatsApp, Discord' },
  { key: 'links', label: 'Прочие ссылки', note: 'сайты, каналы, файлы' },
];

function shortDate(value) {
  const text = String(value || '');
  return text ? text.slice(0, 10) : '';
}

function GroupExplanation({ items }) {
  const shown = items.slice(0, 5);
  return (
    <>
      <p className="explain-text">{NOTES.identifiers}</p>
      <div className="explain-detail">
        {shown.map((item) => (
          <div key={`${item.value}-${item.kind}`} className="explain-id">
            <ExplainStat
              name={item.value}
              value={`${item.count} сообщ.${item.lastSeen ? ` · ${shortDate(item.lastSeen)}` : ''}`}
            />
            {(item.examples || []).slice(0, 1).map((quote, index) => (
              <ExplainQuote key={index} text={quote} />
            ))}
          </div>
        ))}
        {items.length > shown.length ? (
          <p className="explain-muted">и ещё {items.length - shown.length}</p>
        ) : null}
      </div>
    </>
  );
}

function IdentifierChips({ items }) {
  return (
    <div className="id-chips">
      {items.map((item) => (
        <span
          key={`${item.kind}-${item.value}`}
          className="id-chip"
          title={item.examples?.[0] || item.value}
        >
          {item.value}
          {item.count > 1 ? <span className="id-chip__count">×{item.count}</span> : null}
        </span>
      ))}
    </div>
  );
}

export default function IdentifiersBlock({ identifiers }) {
  const data = identifiers || {};
  const total =
    Number(data.total) ||
    GROUPS.reduce((sum, group) => sum + (data[group.key] || []).length, 0);
  if (!total) {
    return (
      <div className="risk-empty identifiers-empty">
        <Contact size={18} className="risk-empty-icon" />
        <div>
          <b>Контакты и ссылки не найдены.</b>
          <div className="risk-empty-note">{NOTES.identifiersEmpty}</div>
        </div>
      </div>
    );
  }

  return (
    <>
      {GROUPS.map((group) => {
        const items = data[group.key] || [];
        if (!items.length) return null;
        return (
          <FeatureRow
            key={group.key}
            label={group.label}
            value={<IdentifierChips items={items} />}
            note={`${items.length} шт. · ${group.note}`}
            explanation={<GroupExplanation items={items} />}
          />
        );
      })}
      <div className="risk-note">
        Найдено в сообщениях автора: {data.scannedMessages ?? 0} просканировано
        {data.skippedForwarded
          ? `, ${data.skippedForwarded} пересланных пропущено`
          : ''}
        . Контакты — это то, что человек написал о себе сам; наличие телефона или
        ссылки не означает, что они его.
      </div>
    </>
  );
}
