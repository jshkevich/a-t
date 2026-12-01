import { describe, expect, it } from 'vitest';
import { collectSearchData } from './searchData.js';

function chatWith(messages, name = 'Чат') {
  return { chats: { list: [{ id: name, name, type: 'personal_chat', messages }] } };
}

describe('collectSearchData', () => {
  it('extracts contact data with exact message coordinates', () => {
    const rawChat = chatWith([
      { id: 10, type: 'message', from: 'Иван', date: '2026-11-24T10:00:00', text: 'звони мне +375 (29) 123-45-67' },
      { id: 11, type: 'message', from: 'Иван', date: '2026-11-24T10:01:00', text: 'пиши на Ivan.Petrov@Example.COM' },
      { id: 12, type: 'message', from: 'Иван', date: '2026-11-24T10:02:00', text: 'живу на ул. Ленина, д. 5, кв. 12' },
      { id: 13, type: 'message', from: 'Иван', date: '2026-11-24T10:03:00', text: 'пишите мне в лс @ivan_petrov' },
    ]);

    const items = collectSearchData(rawChat);
    expect(items.map((item) => item.kind)).toEqual(['phone', 'email', 'address', 'messenger']);
    expect(items[0]).toMatchObject({ value: '+375 (29) 123-45-67', chatIndex: 0, messageId: 10, messageIndex: 0 });
    expect(items[1]).toMatchObject({ value: 'Ivan.Petrov@Example.COM', messageId: 11, messageIndex: 1 });
    expect(items[2].value).toContain('Ленина');
    expect(items[3].value).toBe('@ivan_petrov');
  });

  it('skips forwarded messages, social links and bare domains', () => {
    const rawChat = chatWith([
      { id: 1, type: 'message', from: 'Иван', text: 'переслано: phone +375 29 000 00 00', forwarded_from: 'Канал' },
      { id: 2, type: 'message', from: 'Иван', text: 'мой профиль https://instagram.com/ivan_petrov' },
      { id: 3, type: 'message', from: 'Иван', text: 'заказал на ozon.ru/product/123' },
      { id: 4, type: 'service', action: 'pin_message', text: 'тел. 123 456 78 90' },
    ]);

    expect(collectSearchData(rawChat)).toEqual([]);
  });

  it('does not turn dates, money, orders or card numbers into phones', () => {
    const rawChat = chatWith([
      { id: 1, type: 'message', from: 'Иван', text: 'встретимся 2026-09-05 12:00' },
      { id: 2, type: 'message', from: 'Иван', text: 'потратил 1 500 000 рублей' },
      { id: 3, type: 'message', from: 'Иван', text: 'номер заказа 123 456 78 90' },
      { id: 4, type: 'message', from: 'Иван', text: 'счёт 1234 5678 9012' },
      { id: 5, type: 'message', from: 'Иван', text: 'голый номер 1234567890' },
    ]);

    expect(collectSearchData(rawChat)).toEqual([]);
  });

  it('deduplicates normalized values and keeps the first source', () => {
    const rawChat = chatWith([
      { id: 1, type: 'message', from: 'Иван', date: '2026-11-24T10:00:00', text: 'пиши на Ivan.Petrov@Example.COM' },
      { id: 2, type: 'message', from: 'Пётр', date: '2026-11-25T10:00:00', text: 'снова: ivan.petrov@example.com' },
    ]);

    const items = collectSearchData(rawChat);
    expect(items).toHaveLength(1);
    expect(items[0]).toMatchObject({ messageId: 1, messageIndex: 0, count: 2, firstSeen: '2026-11-24T10:00:00', lastSeen: '2026-11-25T10:00:00' });
    expect(items[0].authors).toEqual(['Иван', 'Пётр']);
  });

  it('filters by the shared query and active chat scope', () => {
    const rawChat = { chats: { list: [
      { id: 'a', name: 'Чат A', type: 'personal_chat', messages: [
        { id: 1, type: 'message', from: 'Иван', text: 'живу на ул. Ленина, д. 5' },
      ] },
      { id: 'b', name: 'Чат B', type: 'personal_chat', messages: [
        { id: 2, type: 'message', from: 'Пётр', text: 'пиши на petr@example.com' },
      ] },
    ] } };

    expect(collectSearchData(rawChat, null, 'Ленина')).toHaveLength(1);
    expect(collectSearchData(rawChat, 1, '')).toHaveLength(1);
    expect(collectSearchData(rawChat, 1, 'example.com')[0]).toMatchObject({ value: 'petr@example.com', chatIndex: 1, messageId: 2 });
    expect(collectSearchData(rawChat, 0, 'petr')).toEqual([]);
  });
});
