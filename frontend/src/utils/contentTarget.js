const CONTENT_KINDS = new Set(['conversation', 'participant', 'day', 'media', 'resource']);

export function contentUrl(target = {}) {
  const kind = CONTENT_KINDS.has(target.kind) ? target.kind : 'conversation';
  const params = new URLSearchParams({ kind });
  if (target.reportId) params.set('reportId', String(target.reportId));
  if (Number.isInteger(target.chatIndex)) params.set('chatIndex', String(target.chatIndex));
  if (target.messageId !== null && target.messageId !== undefined && target.messageId !== '') params.set('messageId', String(target.messageId));
  if (Number.isInteger(target.messageIndex)) params.set('messageIndex', String(target.messageIndex));
  if (target.personId !== null && target.personId !== undefined && target.personId !== '') params.set('personId', String(target.personId));
  if (target.date) params.set('date', String(target.date));
  if (Number.isInteger(target.resourceIndex)) params.set('resourceIndex', String(target.resourceIndex));
  return `/content?${params.toString()}`;
}

export function contentWithoutSource(target = {}) {
  const next = { ...target, messageId: undefined, messageIndex: undefined };
  // Медиа-страница идентифицируется сообщением-источником. Закрывая баннер,
  // возвращаемся к переписке, а не открываем пустую медиа-страницу.
  if (next.kind === 'media') next.kind = 'conversation';
  return next;
}

export function parseContentTarget(search = '') {
  const params = new URLSearchParams(String(search || ''));
  const integer = (key) => {
    const raw = params.get(key);
    if (raw === null || raw === '') return null;
    const value = Number(raw);
    return Number.isInteger(value) ? value : null;
  };
  const kind = params.get('kind');
  return {
    kind: CONTENT_KINDS.has(kind) ? kind : 'conversation',
    reportId: params.get('reportId') || '',
    chatIndex: integer('chatIndex'),
    messageId: params.get('messageId'),
    messageIndex: integer('messageIndex'),
    personId: params.get('personId'),
    date: params.get('date') || '',
    resourceIndex: integer('resourceIndex'),
  };
}
