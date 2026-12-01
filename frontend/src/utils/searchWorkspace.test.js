import { describe, expect, it } from 'vitest';
import { buildWorkspaceBoard, filterWorkspaceBoard } from './searchWorkspace.js';

const rawChat = {
  chats: {
    list: [
      {
        id: '1', name: 'Рабочая группа', type: 'supergroup',
        messages: [
          { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-23T19:10:00', text: 'обсудили релиз' },
          { id: 2, type: 'message', from: 'Пётр', from_id: 'u2', date: '2026-11-23T19:11:00', text: 'готово', photo: 'photos/release.jpg' },
          { id: 3, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T21:10:00', text: 'рыбалка в выходные' },
        ],
      },
      { id: '2', name: 'Анна', type: 'personal_chat', messages: [
        { id: 1, type: 'message', from: 'Анна', from_id: 'u3', date: '2026-11-24T20:10:00', text: 'привет' },
      ] },
    ],
  },
};

describe('workspace search board', () => {
  it('builds chat, person, day and media cards', () => {
    const board = buildWorkspaceBoard(rawChat, [
      { index: 0, name: 'Рабочая группа', type: 'supergroup', textMessageCount: 3 },
      { index: 1, name: 'Анна', type: 'personal_chat', textMessageCount: 0 },
    ], [{ id: 'u1', name: 'Иван', messageCount: 2 }], 0);

    expect(board.chats).toHaveLength(2);
    expect(board.people).toHaveLength(3);
    expect(board.people.find((person) => person.name === 'Иван')).toMatchObject({ chatIndex: 0, chatName: 'Рабочая группа' });
    expect(board.days.map((day) => day.date)).toEqual(['2026-11-24', '2026-11-24', '2026-11-23']);
    expect(board.media[0]).toMatchObject({ kind: 'photo', path: 'photos/release.jpg', author: 'Пётр' });
  });

  it('searches words, dates and media captions across card types', () => {
    const board = buildWorkspaceBoard(rawChat, [{ index: 0, name: 'Рабочая группа', type: 'supergroup' }], [], 0);
    expect(filterWorkspaceBoard(board, 'рыбалка', 'all').days).toHaveLength(1);
    expect(filterWorkspaceBoard(board, '23.11.2026', 'days').days).toHaveLength(1);
    expect(filterWorkspaceBoard(board, 'release.jpg', 'media').media).toHaveLength(1);
    expect(filterWorkspaceBoard(board, 'Иван', 'people').people).toHaveLength(1);
    expect(filterWorkspaceBoard(board, 'Анна', 'people').people).toHaveLength(1);
  });

  it('keeps raw message ordinals when service messages are skipped', () => {
    const board = buildWorkspaceBoard({ chats: { list: [{
      id: '1', name: 'Группа', type: 'supergroup',
      messages: [
        { id: 10, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'первое' },
        { id: 11, type: 'service', action: 'pin_message', date: '2026-11-24T10:01:00' },
        { id: 12, type: 'message', from: 'Пётр', from_id: 'u2', date: '2026-11-24T10:02:00', text: 'второе' },
      ],
    }] } }, [{ index: 0, name: 'Группа', type: 'supergroup' }], [], 0);
    expect(board.days[0].messages.map((message) => message.messageIndex)).toEqual([0, 2]);
    expect(board.days[0].messages[1]).toMatchObject({ id: 12, messageIndex: 2 });
  });

  it('can limit the board to the active chat', () => {
    const all = buildWorkspaceBoard(rawChat, [{ index: 0, name: 'Рабочая группа', type: 'supergroup' }], [], 0, true);
    const active = buildWorkspaceBoard(rawChat, [{ index: 0, name: 'Рабочая группа', type: 'supergroup' }], [], 0, false);
    expect(all.people).toHaveLength(3);
    expect(active.people).toHaveLength(2);
    expect(active.days.every((day) => day.chatIndex === 0)).toBe(true);
  });
});
