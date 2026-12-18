import { authorIdOf, extractText, iterChatsLocal, messageAuthorName } from './chat.js';

const MEDIA_KIND = {
  photo: 'photo',
  video_file: 'video',
  video_message: 'video',
  animation: 'video',
  gif: 'video',
  voice_message: 'voice',
  audio_file: 'audio',
  sticker: 'sticker',
  document: 'file',
};

function messageText(message) {
  return extractText(message?.text).trim();
}

export function mediaOf(message) {
  if (typeof message?.photo === 'string' && message.photo) return { kind: 'photo', path: message.photo };
  const type = String(message?.media_type || '').toLowerCase();
  const path = String(message?.file || message?.path || message?.photo_path || message?.file_path || '');
  if (MEDIA_KIND[type]) return { kind: MEDIA_KIND[type], path };
  return path ? { kind: 'file', path } : null;
}

export function dateParts(value) {
  const raw = String(value || '');
  const key = raw.slice(0, 10);
  const date = new Date(`${key}T12:00:00`);
  if (!key || Number.isNaN(date.getTime())) return { key: '', title: 'Без даты', weekday: '', searchDate: '' };
  return {
    key,
    title: date.toLocaleDateString('ru-RU', { day: 'numeric', month: 'long' }),
    weekday: date.toLocaleDateString('ru-RU', { weekday: 'long' }),
    searchDate: `${key} ${key.replaceAll('-', '.')} ${date.toLocaleDateString('ru-RU')}`,
  };
}

function peopleOf(messages, chatIndex, chatName) {
  const people = new Map();
  messages.forEach((message) => {
    if (message?.type !== 'message') return;
    const id = authorIdOf(message);
    if (!id) return;
    const name = messageAuthorName(message) || id;
    const current = people.get(id) || { id, name, messageCount: 0, chatIndex, chatName };
    if (messageText(message)) current.messageCount += 1;
    current.name = name;
    people.set(id, current);
  });
  return Array.from(people.values()).sort((a, b) => b.messageCount - a.messageCount || a.name.localeCompare(b.name, 'ru'));
}

export function buildWorkspaceBoard(rawChat, chats, participants, activeChatIndex, includeAll = true) {
  const rawChats = iterChatsLocal(rawChat);
  const chatCards = (chats || []).map((chat, index) => {
    const chatIndex = chat.index ?? index;
    const source = rawChats.find((item) => item.index === chatIndex) || rawChats[chatIndex] || {};
    const messages = (source.messages || []).filter((message) => message?.type === 'message');
    const texts = messages.filter((message) => messageText(message));
    return {
      ...chat,
      index: chatIndex,
      latest: texts.slice(-2).map((message) => ({ author: messageAuthorName(message), text: messageText(message) })),
      mediaCount: messages.filter((message) => mediaOf(message)).length,
      searchText: `${chat.name || ''} ${chat.type || ''} ${texts.slice(-5).map((message) => messageText(message)).join(' ')}`,
    };
  });

  const sourceChats = includeAll
    ? rawChats
    : rawChats.filter((chat) => chat.index === activeChatIndex);
  const byDay = new Map();
  const media = [];
  const people = [];

  sourceChats.forEach((chat) => {
    const messages = (chat.messages || []).filter((message) => message?.type === 'message');
    if (includeAll) {
      people.push(...peopleOf(messages, chat.index, chat.name).map((person) => ({ ...person, searchText: `${person.name} ${person.id} ${person.chatName}` })));
    }
    (chat.messages || []).forEach((message, messageIndex) => {
      if (message?.type !== 'message') return;
      const date = dateParts(message.date);
      const id = `${chat.index}:${date.key || 'undated'}`;
      if (!byDay.has(id)) {
        byDay.set(id, {
          id,
          chatIndex: chat.index,
          chatName: chat.name,
          date: date.key,
          title: date.title,
          weekday: date.weekday,
          messages: [],
          previews: [],
          media: [],
          authors: [],
          searchText: `${chat.name} ${date.searchDate}`,
        });
      }
      const day = byDay.get(id);
      day.messages.push({ ...message, messageIndex });
      const text = messageText(message);
      if (text && day.previews.length < 3) day.previews.push({ author: messageAuthorName(message), text });
      const author = messageAuthorName(message);
      if (author && !day.authors.includes(author)) day.authors.push(author);
      if (text) day.searchText += ` ${author} ${text}`;

      const attachment = mediaOf(message);
      if (attachment) {
        const item = {
          ...attachment,
          chatIndex: chat.index,
          chatName: chat.name,
          sourcePath: chat.sourcePath || '',
          messageIndex,
          messageId: message.id ?? null,
          caption: text,
          author: messageAuthorName(message),
          date: String(message.date || ''),
          fileName: attachment.path.split('/').pop(),
          searchText: `${chat.name} ${attachment.path} ${text} ${messageAuthorName(message)} ${date.searchDate}`,
        };
        day.media.push(item);
        media.push(item);
      }
    });
  });

  if (!includeAll) {
    const activeChat = rawChats.find((chat) => chat.index === activeChatIndex);
    const activeMessages = (activeChat?.messages || []).filter((message) => message?.type === 'message');
    const participantMap = new Map((participants || []).map((person) => [String(person.id), person]));
    people.push(...peopleOf(activeMessages, activeChatIndex, activeChat?.name || '').map((person) => {
      const serverPerson = participantMap.get(person.id);
      return {
        ...person,
        name: serverPerson?.name || person.name,
        messageCount: serverPerson?.messageCount ?? person.messageCount,
        searchText: `${person.name} ${person.id} ${person.chatName}`,
      };
    }));
  }

  const days = Array.from(byDay.values()).sort((a, b) => String(b.date).localeCompare(String(a.date)) || a.chatName.localeCompare(b.chatName, 'ru'));
  media.sort((a, b) => String(b.date).localeCompare(String(a.date)) || a.chatName.localeCompare(b.chatName, 'ru'));

  return { chats: chatCards, people, days, media };
}

export function filterWorkspaceBoard(board, query, filter = 'all') {
  const tokens = String(query || '').trim().toLowerCase().split(/\s+/).filter(Boolean);
  const matches = (item) => !tokens.length || tokens.every((token) => String(item.searchText || '').toLowerCase().includes(token));
  return {
    chats: filter === 'all' || filter === 'chats' ? board.chats.filter(matches) : [],
    people: filter === 'all' || filter === 'people' ? board.people.filter(matches) : [],
    days: filter === 'all' || filter === 'days' ? board.days.filter(matches) : [],
    media: filter === 'all' || filter === 'media' ? board.media.filter(matches) : [],
  };
}
