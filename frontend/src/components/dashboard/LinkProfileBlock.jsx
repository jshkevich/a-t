import FeatureRow, { ExplainQuote, ExplainStat } from './FeatureRow.jsx';
import { NOTES } from '../../constants/modelNotes.js';

/**
 * Ссылки как признак профиля (services/link_profile.py).
 *
 * Показываем не список URL, а ресурсы: куда ведут ссылки автора, что это за
 * площадка и о чём они. Совпадение с локальной копией Республиканского
 * списка экстремистских материалов — отдельная строка: это факт о ссылке,
 * а не обвинение автора, поэтому категорией риска не становится.
 */

function shortDate(value) {
  return String(value || '').slice(0, 10);
}

function resourceLabel(item) {
  return [item.name, item.path].filter(Boolean).join(' ');
}

function plural(count, forms) {
  const value = Math.abs(Number(count) || 0) % 100;
  const last = value % 10;
  if (value > 10 && value < 20) return forms[2];
  if (last === 1) return forms[0];
  if (last >= 2 && last <= 4) return forms[1];
  return forms[2];
}

function ResourceChips({ items, warn = false }) {
  return (
    <div className="id-chips">
      {items.map((item) => (
        <span
          key={`${item.host}-${item.path}-${item.name}`}
          className={`id-chip${warn ? ' id-chip--warn' : ''}`}
          title={item.examples?.[0] || item.host}
        >
          {resourceLabel(item)}
          {item.count > 1 ? <span className="id-chip__count">×{item.count}</span> : null}
        </span>
      ))}
    </div>
  );
}

function ResourceList({ items, links }) {
  const kinds = (links.kinds || [])
    .slice(0, 6)
    .map((kind) => `${kind.label} — ${kind.count}`)
    .join(', ');
  return (
    <>
      <p className="explain-text">{NOTES.linkProfile}</p>
      {kinds ? <p className="explain-muted">Типы: {kinds}.</p> : null}
      <div className="explain-detail">
        {items.map((item) => (
          <div key={`${item.host}-${item.path}`} className="explain-id">
            <ExplainStat
              name={resourceLabel(item)}
              value={`${item.kindLabel} · ${item.count} ${plural(item.count, ['ссылка', 'ссылки', 'ссылок'])} · ${Math.round((item.confidence || 0) * 100)}%`}
            />
            <p className="explain-muted">
              {item.topic ? `тема: ${item.topic}` : 'тема не определена'}
              {item.lastSeen ? ` · последняя ${shortDate(item.lastSeen)}` : ''}
            </p>
            {(item.examples || []).slice(0, 2).map((url, index) => (
              <div key={index} className="explain-clause">
                {url}
              </div>
            ))}
            {(item.quotes || []).slice(0, 1).map((quote, index) => (
              <ExplainQuote key={index} text={quote} />
            ))}
          </div>
        ))}
      </div>
    </>
  );
}

function TopicList({ links }) {
  const kinds = (links.kinds || [])
    .slice(0, 6)
    .map((kind) => `${kind.label} — ${kind.count}`)
    .join(', ');
  return (
    <>
      <p className="explain-text">{NOTES.linkTopics}</p>
      {kinds ? <p className="explain-muted">Типы ресурсов: {kinds}.</p> : null}
      <div className="explain-detail">
        {(links.topics || []).map((topic) => (
          <ExplainStat
            key={topic.name}
            name={topic.name}
            value={`${topic.count} ${plural(topic.count, ['ссылка', 'ссылки', 'ссылок'])}`}
          />
        ))}
      </div>
    </>
  );
}

function RestrictedList({ items, links }) {
  return (
    <>
      <p className="explain-text">{NOTES.restrictedSources}</p>
      <div className="explain-detail">
        {items.map((item) => (
          <div key={`${item.host}-${item.path}`} className="explain-id">
            <ExplainStat
              name={resourceLabel(item)}
              value={item.restrictedListedAt || 'в списке'}
            />
            {item.restrictedLabel ? (
              <p className="explain-muted">{item.restrictedLabel}</p>
            ) : null}
            {item.restrictedRecord ? (
              <p className="explain-clause">{item.restrictedRecord}</p>
            ) : null}
            {(item.examples || []).slice(0, 1).map((url, index) => (
              <div key={index} className="explain-clause">
                {url}
              </div>
            ))}
          </div>
        ))}
      </div>
      {links.listRetrievedAt ? (
        <p className="explain-muted">Локальная копия списка от {links.listRetrievedAt}.</p>
      ) : null}
    </>
  );
}

export default function LinkProfileBlock({ links }) {
  const data = links || {};
  const resources = data.resources || [];
  if (!Number(data.total) || !resources.length) return null;

  const restricted = resources.filter((item) => item.restricted);
  const topics = data.topics || [];

  return (
    <>
      <FeatureRow
        label="Ресурсы ссылок"
        value={<ResourceChips items={resources} />}
        note={`${data.total} ${plural(data.total, ['ссылка', 'ссылки', 'ссылок'])} · ${data.resourcesTotal} ${plural(data.resourcesTotal, ['ресурс', 'ресурса', 'ресурсов'])}`}
        explanation={<ResourceList items={resources} links={data} />}
      />
      {topics.length ? (
        <FeatureRow
          label="Темы ссылок"
          value={
            <span className="id-topics">
              {topics.map((topic) => `${topic.name} (${topic.count})`).join(', ')}
            </span>
          }
          note="из адресов и сообщений"
          explanation={<TopicList links={data} />}
        />
      ) : null}
      {restricted.length ? (
        <FeatureRow
          label="Источники из списка РБ"
          value={<ResourceChips items={restricted} warn />}
          note={`${data.restrictedCount} ${plural(data.restrictedCount, ['ссылка', 'ссылки', 'ссылок'])} · найдены совпадения`}
          explanation={<RestrictedList items={restricted} links={data} />}
        />
      ) : null}
      {restricted.length && data.note ? <div className="risk-note">{data.note}</div> : null}
    </>
  );
}
