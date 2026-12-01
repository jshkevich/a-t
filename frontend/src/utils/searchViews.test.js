import { describe, expect, it } from 'vitest';
import { collectSearchLinks, splitSearchChats } from './searchViews.js';

const rawChat = { chats: { list: [
  { id: 'a', name: 'Чат A', type: 'personal_chat', messages: [
    { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'Смотри https://example.com/page.' },
    { id: 2, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:01:00', text: 'Ещё https://example.com/page' },
    { id: 3, type: 'service', action: 'pin_message', date: '2026-11-24T10:02:00', text: 'https://service.example/' },
  ] },
  { id: 'b', name: 'Группа B', type: 'supergroup', messages: [
    { id: 4, type: 'message', from: 'Пётр', from_id: 'u2', date: '2026-11-23T10:00:00', text: 'Новость https://news.example/' },
  ] },
] } };

describe('collectSearchLinks', () => {
  it('deduplicates resources and keeps the first exact source', () => {
    const links = collectSearchLinks(rawChat, null, '');
    expect(links).toHaveLength(2);
    expect(links[0]).toMatchObject({ url: 'https://example.com/page', chatIndex: 0, messageId: 1, count: 2 });
    expect(links[1]).toMatchObject({ url: 'https://news.example/', chatIndex: 1, messageId: 4, count: 1 });
  });

  it('preserves balanced parentheses in URLs while trimming sentence punctuation', () => {
    const chat = { chats: { list: [{ id: 'wiki', name: 'Wiki', type: 'personal_chat', messages: [
      { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'https://en.wikipedia.org/wiki/Telegram_(software).' },
      { id: 2, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:01:00', text: '(https://example.com/page)' },
    ] }] } };
    const links = collectSearchLinks(chat, null, '');
    expect(links.map((link) => link.url).sort()).toEqual([
      'https://en.wikipedia.org/wiki/Telegram_(software)',
      'https://example.com/page',
    ].sort());
  });

  it('filters by query and chat scope', () => {
    expect(collectSearchLinks(rawChat, 0, 'example.com')).toHaveLength(1);
    expect(collectSearchLinks(rawChat, 1, 'example.com')).toHaveLength(0);
    expect(collectSearchLinks(rawChat, 1, 'news')).toHaveLength(1);
  });
});

describe('splitSearchChats', () => {
  it('puts groups and channels into groups and personal chats into chats', () => {
    const result = splitSearchChats([
      { index: 0, name: 'Личный', type: 'personal_chat' },
      { index: 1, name: 'Группа', type: 'supergroup' },
      { index: 2, name: 'Канал', type: 'channel' },
    ]);
    expect(result.groups.map((chat) => chat.name)).toEqual(['Группа', 'Канал']);
    expect(result.chats.map((chat) => chat.name)).toEqual(['Личный']);
  });
});
