import { contentUrl } from './contentTarget.js';

/** Тот же bookmark-якорь, что backend пишет в DOCX (FNV-1a 32 bit). */
export function sourceAnchor(fact) {
  let value = 2166136261;
  const bytes = new TextEncoder().encode(String(fact || ''));
  for (const byte of bytes) {
    value ^= byte;
    value = Math.imul(value, 16777619) >>> 0;
  }
  return `src_${value.toString(16).padStart(8, '0')}`;
}

export function factForSourceAnchor(anchor, sources = {}) {
  const target = String(anchor || '').replace(/^#/, '');
  return Object.keys(sources).find((fact) => sourceAnchor(fact) === target) || '';
}

export function isNavigableSource(source) {
  return Boolean(source && (source.kind === 'message' || source.kind === 'conversation') && Number.isInteger(source.chatIndex));
}

export function sourceUrl(source, reportId = '') {
  if (!isNavigableSource(source)) return '';
  return contentUrl({
    kind: 'conversation',
    reportId: reportId || undefined,
    chatIndex: source.chatIndex,
    messageId: source.kind === 'message' ? source.messageId : undefined,
    messageIndex: source.kind === 'message' ? source.messageIndex : undefined,
  });
}

export function sourceTitle(source) {
  if (!source) return 'Источник';
  if (source.kind === 'message') {
    const id = source.messageId ?? source.messageIndex;
    const label = source.label || 'Сообщение';
    return id !== null && id !== undefined && !label.includes('№') ? `${label} №${id}` : label;
  }
  if (source.kind === 'conversation') return source.label || 'Переписка';
  return source.label || source.kind || 'Источник';
}

export function sourceDetail(source) {
  if (!source) return '';
  if (source.kind === 'message') {
    return [source.author, source.date ? String(source.date).replace('T', ' ').slice(0, 19) : ''].filter(Boolean).join(' · ');
  }
  if (source.kind === 'conversation') {
    const parts = [`${source.count || 0} сообщений`];
    if (source.dateFrom || source.dateTo) parts.push(`${String(source.dateFrom || '—').slice(0, 10)} — ${String(source.dateTo || '—').slice(0, 10)}`);
    return parts.join(' · ');
  }
  return source.field || '';
}

function sourceIdentity(source) {
  return [source?.kind, source?.chatIndex, source?.messageId, source?.messageIndex, source?.field, source?.label, source?.quote].join('|');
}

/** Собирает групповой источник риска, включая старые сохранённые профили v6. */
export function sourcesForFact(data, fact) {
  const key = String(fact || '');
  const direct = Array.isArray(data?.reportSources?.[key]) ? data.reportSources[key] : [];
  let derived = [];
  if (key === 'risk.discovery') {
    derived = (data?.riskDiscovery?.hits || []).flatMap((hit) => (
      data?.reportSources?.[`risk.discovery.${hit.id}`] || []
    ));
  } else if (key.startsWith('risk.discovery.category.')) {
    const category = key.slice('risk.discovery.category.'.length);
    derived = (data?.riskDiscovery?.hits || [])
      .filter((hit) => hit.category === category)
      .flatMap((hit) => data?.reportSources?.[`risk.discovery.${hit.id}`] || []);
  } else if (key === 'risk.confirmed') {
    derived = (data?.riskCategories || []).flatMap((item) => (
      data?.reportSources?.[`risk.${item.category}`] || []
    ));
  }
  if (!derived.length) return direct;
  const seen = new Set(direct.map(sourceIdentity));
  const combined = [...direct];
  for (const source of derived) {
    const key = sourceIdentity(source);
    if (seen.has(key)) continue;
    seen.add(key);
    combined.push(source);
  }
  return combined;
}
