// Локальный fallback-парсинг (P1): единый источник истины — бэкенд
// (/telegram/chats, /telegram/participants). Эти функции используются,
// только если сервер недоступен. Форматы: single-chat {messages} и
// full result.json {chats: {list: [...]}}.

export function extractText(textData) {
  if (typeof textData === 'string') return textData;
  if (Array.isArray(textData)) {
    return textData.map((part) => (typeof part === 'string' ? part : part.text || '')).join('');
  }
  return '';
}

/** Имя автора из любого варианта Telegram-экспорта (from/from_name/author/sender). */
export function messageAuthorName(message) {
  for (const key of ['from', 'from_name', 'author', 'sender', 'actor']) {
    const value = message?.[key];
    if (value === undefined || value === null || value === '') continue;
    if (typeof value === 'object') {
      const nested = value.name || value.title || value.username;
      if (nested) return String(nested).trim().replace(/\s+/g, ' ');
      continue;
    }
    return String(value).trim().replace(/\s+/g, ' ');
  }
  return '';
}

/**
 * Стабильный id автора: from_id, иначе синтетический ключ по имени.
 * Совпадает с backend `_author_id` для групповых JSON без from_id/username.
 */
export function authorIdOf(message) {
  const raw = message?.from_id;
  if (raw !== undefined && raw !== null && String(raw).trim() !== '') return String(raw);
  const name = messageAuthorName(message);
  return name ? `name:${name.toLowerCase()}` : '';
}

export function hasNameOnlyAuthors(chatJson, chatIndex = null) {
  const active = chatJson?.messages ? chatJson : resolveChatLocal(chatJson, chatIndex);
  return (active.messages || []).some((message) => (
    message?.type === 'message'
    && messageAuthorName(message)
    && (message.from_id === undefined || message.from_id === null || String(message.from_id).trim() === '')
  ));
}

// Нормализация входа как на бэкенде (iter_chats): всегда список чатов.
export function iterChatsLocal(raw) {
  if (!raw || typeof raw !== 'object') return [];
  if (Array.isArray(raw.messages) && raw.chats === undefined) {
    return [{ name: raw.name || 'Чат', type: raw.type || 'personal_chat', id: String(raw.id ?? '0'), messages: raw.messages, sourcePath: raw.sourcePath || '' }];
  }
  const node = raw.chats;
  const list = Array.isArray(node) ? node : node?.list;
  if (!Array.isArray(list)) return [];
  return list
    .filter((c) => c && typeof c === 'object')
    .map((c, idx) => ({
      name: c.name || `Чат ${idx + 1}`,
      type: c.type || 'unknown',
      id: String(c.id ?? `chat:${idx}`),
      messages: Array.isArray(c.messages) ? c.messages : [],
      sourcePath: String(c.sourcePath || ''),
      index: idx,
    }));
}

export function resolveChatLocal(raw, chatIndex = null) {
  const chats = iterChatsLocal(raw);
  if (!chats.length) return { name: 'Чат', type: 'unknown', id: '0', messages: [] };
  if (chatIndex !== null && chatIndex !== undefined && chats[chatIndex]) return chats[chatIndex];
  return chats.reduce((a, b) => ((b.messages?.length ?? 0) > (a.messages?.length ?? 0) ? b : a));
}

export function getChatListLocal(raw) {
  return iterChatsLocal(raw)
    .map((c) => ({
      index: c.index ?? 0,
      id: c.id,
      name: c.name,
      type: c.type,
      messageCount: c.messages.length,
      textMessageCount: c.messages.filter(
        (m) => m?.type === 'message' && extractText(m.text).trim().length > 0,
      ).length,
    }))
    .sort((a, b) => b.textMessageCount - a.textMessageCount || a.name.localeCompare(b.name, 'ru'));
}

export function getSubscriptionsLocal(raw, limit = 30) {
  return iterChatsLocal(raw)
    .filter((c) => /channel|group|super/i.test(c.type))
    .map((c) => ({ index: c.index ?? 0, id: c.id, name: c.name, type: c.type, messageCount: c.messages.length }))
    .sort((a, b) => b.messageCount - a.messageCount)
    .slice(0, limit);
}

function participantsOf(messages) {
  const usersMap = {};
  const messageCount = {};
  (messages || []).forEach((message) => {
    if (message?.type !== 'message') return;
    const uid = authorIdOf(message);
    if (!uid) return;
    const name = messageAuthorName(message) || uid;
    if (!usersMap[uid]) usersMap[uid] = name;
    const text = extractText(message.text);
    if (text.trim().length > 0) {
      messageCount[uid] = (messageCount[uid] ?? 0) + 1;
    }
  });

  return Object.entries(usersMap)
    .map(([id, name]) => ({ id, name, messageCount: messageCount[id] ?? 0 }))
    .sort((a, b) => b.messageCount - a.messageCount || a.name.localeCompare(b.name, 'ru'));
}

export function getParticipants(chatJson, chatIndex = null) {
  const active = chatJson?.messages ? chatJson : resolveChatLocal(chatJson, chatIndex);
  return participantsOf(active.messages);
}

export function getUserMessages(chatJson, userId, chatIndex = null) {
  const active = chatJson?.messages && chatIndex === null ? chatJson : resolveChatLocal(chatJson, chatIndex);
  const want = String(userId);
  return (active.messages || [])
    .filter((message) => message?.type === 'message' && authorIdOf(message) === want)
    .map((message) => extractText(message.text))
    .filter((text) => text.trim().length > 0);
}

export function getChatTextMessages(chatJson, chatIndex = null) {
  const active = chatJson?.messages && chatIndex === null ? chatJson : resolveChatLocal(chatJson, chatIndex);
  return (active.messages || [])
    .filter((message) => message?.type === 'message' && !message.forwarded_from && !message.forward_from)
    .map((message) => extractText(message.text))
    .filter((text) => text.trim().length > 0);
}
