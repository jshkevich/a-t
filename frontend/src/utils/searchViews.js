import { extractText, iterChatsLocal } from './chat.js';

const URL_RE = /https?:\/\/[^\s<>"']+/gi;

function cleanUrl(value) {
  let text = String(value || '');
  while (/[),.;:!?]$/.test(text)) {
    const last = text.slice(-1);
    if (last === ')') {
      const opens = (text.match(/\(/g) || []).length;
      const closes = (text.match(/\)/g) || []).length;
      if (closes <= opens) break;
    }
    text = text.slice(0, -1);
  }
  return text;
}

export function extractUrls(text, limit = 20) {
  const urls = [];
  for (const raw of String(text || '').matchAll(URL_RE)) {
    const url = cleanUrl(raw[0]);
    try {
      const parsed = new URL(url);
      if (!['http:', 'https:'].includes(parsed.protocol)) continue;
    } catch {
      continue;
    }
    if (!urls.includes(url)) urls.push(url);
    if (urls.length >= Math.max(1, Number(limit) || 1)) break;
  }
  return urls;
}

function queryTokens(query) {
  return String(query || '')
    .replace(/(?:^|\s)\/?(?:from|type|after|before|автор|тип|после|до):\S+/gi, ' ')
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
}

function chatsInScope(rawChat, chatIndex) {
  const chats = iterChatsLocal(rawChat);
  if (chatIndex === null || chatIndex === undefined) return chats;
  return chats.filter((chat) => chat.index === chatIndex);
}

/** Ссылки из обычных сообщений экспорта, без сетевых запросов. */
export function collectSearchLinks(rawChat, chatIndex, query, limit = 100) {
  const tokens = queryTokens(query);
  const found = new Map();
  chatsInScope(rawChat, chatIndex).forEach((chat) => {
    (chat.messages || []).forEach((message, messageIndex) => {
      if (message?.type !== 'message') return;
      const text = extractText(message.text);
      for (const url of extractUrls(text, 20)) {
        let parsed;
        try {
          parsed = new URL(url);
        } catch {
          continue;
        }
        const haystack = `${url} ${text}`.toLowerCase();
        if (tokens.length && !tokens.every((token) => haystack.includes(token))) continue;
        const key = `${parsed.protocol}//${parsed.hostname.toLowerCase()}${parsed.pathname.replace(/\/$/, '')}${parsed.search}`;
        const previous = found.get(key);
        if (previous) {
          previous.count += 1;
          return;
        }
        found.set(key, {
          url,
          host: parsed.hostname,
          title: parsed.hostname,
          message,
          messageIndex,
          messageId: message.id ?? null,
          chatIndex: chat.index,
          chatName: chat.name,
          author: String(message.from || ''),
          date: String(message.date || ''),
          context: text.slice(0, 180),
          count: 1,
        });
      }
    });
  });
  return Array.from(found.values())
    .sort((a, b) => String(b.date).localeCompare(String(a.date)))
    .slice(0, Math.max(1, Number(limit) || 100));
}

export function splitSearchChats(chats = []) {
  const groups = [];
  const direct = [];
  for (const chat of chats) {
    const type = String(chat.type || '').toLowerCase();
    if (type.includes('group') || type.includes('super') || type.includes('channel')) groups.push(chat);
    else direct.push(chat);
  }
  return { groups, chats: direct };
}
