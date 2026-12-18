/** Импорт одного или нескольких экспортов Telegram в единый workspace. */

function textOf(value) {
  if (typeof value === 'string') return value;
  if (!Array.isArray(value)) return '';
  return value
    .map((part) => {
      if (typeof part === 'string') return part;
      if (part && typeof part.text === 'string') return part.text;
      return '';
    })
    .join('');
}

function hasText(message) {
  return (
    message &&
    message.type === 'message' &&
    textOf(message.text).trim().length > 0
  );
}

function sourceLabel(file) {
  const path = String(file?.webkitRelativePath || file?.name || 'Экспорт');
  return path.split('/').filter(Boolean).pop() || path;
}

const PROFILE_KEYS = [
  'personal_information',
  'profile_pictures',
  'profile_pictures_history',
  'avatars',
  'former_usernames',
  'username_history',
  'usernames',
  'first_name',
  'last_name',
  'phone_number',
  'birthday',
  'bio',
  'about',
  'location',
  'website',
];

function chatsFrom(data) {
  if (!data || typeof data !== 'object') return [];
  if (Array.isArray(data.messages) && data.chats === undefined) {
    return [
      {
        name: data.name || 'Чат',
        type: data.type || 'personal_chat',
        id: data.id || 'chat:0',
        messages: data.messages,
      },
    ];
  }
  if (Array.isArray(data.chats)) return data.chats;
  if (data.chats && Array.isArray(data.chats.list)) return data.chats.list;
  return [];
}

function invalidExportReason(data) {
  if (Array.isArray(data)) return 'корневой элемент должен быть объектом, а не массивом';
  if (!data || typeof data !== 'object') return 'корневое значение должно быть JSON-объектом';
  if (data.messages !== undefined && !Array.isArray(data.messages)) {
    return 'поле messages должно быть массивом сообщений';
  }
  if (data.messages !== undefined && data.chats !== undefined) {
    return 'одновременно указаны messages и chats — выберите один формат экспорта';
  }
  if (data.chats !== undefined) {
    if (Array.isArray(data.chats)) {
      return data.chats.length
        ? 'в массиве chats нет объектов чатов'
        : 'массив chats пуст';
    }
    if (data.chats && typeof data.chats === 'object') {
      if (!Array.isArray(data.chats.list)) return 'поле chats.list должно быть массивом чатов';
      return data.chats.list.length
        ? 'в chats.list нет объектов чатов'
        : 'массив chats.list пуст';
    }
    return 'поле chats должно быть объектом с list или массивом чатов';
  }
  return 'не найдены поля messages или chats.list';
}

/**
 * Собрать несколько JSON в формат, который уже понимает бэкенд:
 * { chats: { list: [{name, type, id, messages}, ...] } }.
 *
 * Папка экспорта Telegram Desktop содержит много message*.json. Каждый
 * такой файл — отдельный чат; склеиваем их в список, а не пытаемся
 * смешивать сообщения разных чатов в одну переписку.
 */
export function mergeExports(items) {
  const chats = [];
  const sources = [];
  const warnings = [];
  const profileFields = {};

  items.forEach((item, sourceIndex) => {
    const data = item.data;
    const label = sourceLabel(item.file);
    if (data && typeof data === 'object') {
      PROFILE_KEYS.forEach((key) => {
        if (profileFields[key] === undefined && data[key] !== undefined) profileFields[key] = data[key];
      });
    }
    const found = chatsFrom(data).filter((chat) => chat && typeof chat === 'object');
    if (!found.length) {
      warnings.push(`Ошибка структуры экспорта Telegram (${label}): ${invalidExportReason(data)}`);
      return;
    }

    let sourceMessages = 0;
    let sourceTextMessages = 0;
    found.forEach((chat, chatIndex) => {
      const messages = Array.isArray(chat.messages) ? chat.messages : [];
      if (!Array.isArray(chat.messages)) {
        warnings.push(`Ошибка структуры чата (${label}): у чата «${chat.name || `Чат ${chatIndex + 1}`}» поле messages отсутствует или не массив`);
      }
      sourceMessages += messages.length;
      sourceTextMessages += messages.filter(hasText).length;
      const baseId = String(chat.id || `chat:${chatIndex}`);
      chats.push({
        ...chat,
        name: String(chat.name || label.replace(/\.json$/i, '') || `Чат ${chatIndex + 1}`),
        type: String(chat.type || 'unknown'),
        id: items.length > 1 ? `source:${sourceIndex}:${baseId}` : baseId,
        messages,
        sourceFile: label,
        sourcePath: String(chat.sourcePath || item.file?.webkitRelativePath || item.file?.name || label),
      });
    });

    sources.push({
      name: label,
      path: String(item.file?.webkitRelativePath || item.file?.name || label),
      chats: found.length,
      messages: sourceMessages,
      textMessages: sourceTextMessages,
      size: Number(item.file?.size || 0),
    });
  });

  const textMessages = chats.reduce(
    (total, chat) => total + chat.messages.filter(hasText).length,
    0,
  );

  return {
    rawChat: { chats: { list: chats }, ...profileFields },
    sources,
    warnings,
    summary: {
      files: sources.length,
      chats: chats.length,
      messages: chats.reduce((total, chat) => total + chat.messages.length, 0),
      textMessages,
    },
  };
}

export function formatBytes(bytes) {
  const value = Number(bytes || 0);
  if (!Number.isFinite(value) || value <= 0) return '';
  if (value < 1024) return `${value} Б`;
  if (value < 1024 * 1024) return `${Math.round(value / 1024)} КБ`;
  return `${(value / (1024 * 1024)).toFixed(1)} МБ`;
}
