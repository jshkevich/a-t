import { describe, expect, it } from 'vitest';
import { authorIdOf, getParticipants, getUserMessages, hasNameOnlyAuthors, messageAuthorName } from './chat.js';

describe('author fallback for group exports without from_id/username', () => {
  it('derives a stable id from the display name', () => {
    const message = { type: 'message', from: '  Иван   Петров ', text: 'привет' };
    expect(messageAuthorName(message)).toBe('Иван Петров');
    expect(authorIdOf(message)).toBe('name:иван петров');
    expect(authorIdOf({ type: 'message', from_id: 42, from: 'Иван', text: 'привет' })).toBe('42');
  });

  it('builds participants and user messages without from_id', () => {
    const chat = {
      messages: [
        { id: 1, type: 'message', from: 'Иван', text: 'раз' },
        { id: 2, type: 'message', from: 'Иван', text: 'два' },
        { id: 3, type: 'message', from: 'Мария', text: 'ответ' },
        { id: 4, type: 'message', text: 'без автора' },
      ],
    };
    expect(getParticipants(chat)).toEqual([
      { id: 'name:иван', name: 'Иван', messageCount: 2 },
      { id: 'name:мария', name: 'Мария', messageCount: 1 },
    ]);
    expect(getUserMessages(chat, 'name:иван')).toEqual(['раз', 'два']);
    expect(hasNameOnlyAuthors(chat)).toBe(true);
    expect(hasNameOnlyAuthors({ messages: [{ type: 'message', from: 'Иван', from_id: 1, text: 'x' }] })).toBe(false);
  });
});
