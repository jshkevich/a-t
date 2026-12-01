import { describe, expect, it } from 'vitest';
import { formatBytes, mergeExports } from './importWorkspace.js';

function file(name, data, path = name) {
  return { file: { name, size: 1024, webkitRelativePath: path }, data };
}

describe('mergeExports', () => {
  it('merges several single-chat exports without mixing their messages', () => {
    const first = file('message1.json', {
      name: 'Анна',
      type: 'personal_chat',
      id: '1',
      messages: [{ id: 1, type: 'message', text: 'привет' }],
    }, 'Telegram Export/Chats/message1.json');
    const second = file('message2.json', {
      name: 'Группа',
      type: 'supergroup',
      id: '1',
      messages: [{ id: 1, type: 'message', text: 'всем привет' }],
    }, 'Telegram Export/Chats/message2.json');

    const result = mergeExports([first, second]);

    expect(result.summary).toEqual({ files: 2, chats: 2, messages: 2, textMessages: 2 });
    expect(result.rawChat.chats.list.map((chat) => chat.name)).toEqual(['Анна', 'Группа']);
    expect(result.rawChat.chats.list[0].id).not.toBe(result.rawChat.chats.list[1].id);
    expect(result.rawChat.chats.list[0].messages[0].text).toBe('привет');
    expect(result.rawChat.chats.list[1].messages[0].text).toBe('всем привет');
    expect(result.rawChat.chats.list[0].sourcePath).toBe('Telegram Export/Chats/message1.json');
    expect(result.rawChat.chats.list[1].sourcePath).toBe('Telegram Export/Chats/message2.json');
    expect(result.sources[0].name).toBe('message1.json');
  });

  it('keeps chats from a full result.json export', () => {
    const result = mergeExports([
      file('result.json', {
        chats: {
          list: [
            { id: 'a', name: 'Личный', type: 'personal_chat', messages: [{ type: 'message', text: 'раз' }] },
            { id: 'b', name: 'Канал', type: 'channel', messages: [{ type: 'message', text: 'два' }] },
          ],
        },
      }),
    ]);

    expect(result.summary.chats).toBe(2);
    expect(result.summary.textMessages).toBe(2);
    expect(result.rawChat.chats.list[0].id).toBe('a');
    expect(result.rawChat.chats.list[1].id).toBe('b');
  });

  it('preserves explicit per-chat source paths for attachment lookup', () => {
    const result = mergeExports([
      file('result.json', {
        chats: {
          list: [
            { id: 'a', name: 'Личный', type: 'personal_chat', sourcePath: 'chats/chat_0', messages: [{ type: 'message', text: 'раз' }] },
            { id: 'b', name: 'Группа', type: 'supergroup', sourcePath: 'chats/chat_1', messages: [{ type: 'message', text: 'два' }] },
          ],
        },
      }, 'DemoExport/result.json'),
    ]);

    expect(result.rawChat.chats.list[0].sourcePath).toBe('chats/chat_0');
    expect(result.rawChat.chats.list[1].sourcePath).toBe('chats/chat_1');
  });

  it('keeps account metadata from a full export without mixing sources', () => {
    const result = mergeExports([
      file('message1.json', { messages: [{ type: 'message', text: 'привет' }] }),
      file('result.json', {
        personal_information: { birthday: { day: 5, month: 3, year: 1990 }, phone_number: '+375291112233' },
        chats: { list: [{ id: 'a', name: 'Личный', type: 'personal_chat', messages: [{ type: 'message', text: 'ок' }] }] },
      }),
    ]);

    expect(result.rawChat.personal_information.birthday.year).toBe(1990);
    expect(result.rawChat.personal_information.phone_number).toBe('+375291112233');
    expect(result.summary.chats).toBe(2);
  });

  it('reports invalid JSON payloads but keeps valid sources', () => {
    const result = mergeExports([
      file('good.json', { messages: [{ type: 'message', text: 'ок' }] }),
      file('bad.json', { about: 'nothing useful' }),
    ]);

    expect(result.summary.files).toBe(1);
    expect(result.summary.textMessages).toBe(1);
    expect(result.warnings).toHaveLength(1);
    expect(result.warnings[0]).toContain('bad.json');
  });

  it('formats source sizes', () => {
    expect(formatBytes(0)).toBe('');
    expect(formatBytes(512)).toBe('512 Б');
    expect(formatBytes(2048)).toBe('2 КБ');
    expect(formatBytes(1024 * 1024)).toBe('1.0 МБ');
  });
});
