import { extractText, iterChatsLocal } from './chat.js';

const DATA_LABELS = {
  phone: 'Телефон',
  email: 'Email',
  address: 'Адрес',
  messenger: 'Мессенджер',
};

const EMAIL_RE = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;
const URL_RE = /(?:https?:\/\/|www\.)[^\s<>"'«»]+/gi;
const BARE_DOMAIN_RE = /(?<![\p{L}\p{N}_.@/-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+(?:by|ru|com|org|net|io|me|tv|info|pro|site|online|store|shop|club|xyz|app|dev|edu|gov|ua|kz|pl|lt|lv|de|uk|eu|co|ai)(?:\/[^\s<>"'«»]*)?/giu;
const PHONE_RE = /(?<![\p{L}\p{N}_+])\+?\d[\d\s().-]{7,18}\d(?![\p{L}\p{N}_])/gu;
const PHONE_CUE_RE = /(?:тел(?:ефон)?|моб(?:ильн[а-яё]*)?|звон|позвон|phone|tel\b|call|whatsapp|viber|telegram|тг|контакт|пиши|связ|(?:мой|мобильн[а-яё]*|контактн[а-яё]*)\s+номер)/iu;
const PHONE_DATE_RE = /(?<!\d)(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}:\d{2})(?!\d)/iu;
const MENTION_RE = /(?<![\p{L}\p{N}_/])@([A-Za-z][A-Za-z0-9_]{4,31})\b/gu;
const STREET_RE = /(?<![\p{L}\p{N}])(?:ул\.|улиц[а-яё]+|проспект[а-яё]*|пр-т|пр\.|переул[а-яё]+|пер\.|бульвар[а-яё]*|б-р|шоссе|ш\.|набережн[а-яё]+|наб\.|площад[а-яё]+|пл\.|микрорайон[а-яё]*|мкр\.?|район[а-яё]*|р-н)\s+(?:им\.\s*)?[А-ЯЁA-Z][\p{L}\p{N}_-]*(?:\s+[А-ЯЁA-Z][\p{L}\p{N}_-]*){0,3}(?:[,\s]+(?:д\.?|дом)\s*\d+[а-яА-Я]?)?(?:[,\s]+(?:кв\.?|квартира)\s*\d+)?/gu;
const SOCIAL_CUE_RE = /(?:instagram|инстаграм|facebook|фейсбук|tiktok|тикток|twitter|твиттер|x\.com|youtube|ютуб|vk\.com|вконтакте|\bvk\b)/iu;
const MENTION_CUES = [
  'пиши', 'пишите', 'напиши', 'напишите', 'телега', 'телеграм', 'telegram',
  'тг', 'связь', 'связи', 'контакт', 'лс', 'личк', 'dm', 'в личку',
];
const BY_MOBILE_PREFIXES = new Set(['25', '29', '33', '44']);
const TRAILING = /[.,;:!?)\]}>»"']+$/;

function maskRange(text, start, end) {
  return `${text.slice(0, start)}${' '.repeat(end - start)}${text.slice(end)}`;
}

function validPhone(raw, context) {
  if (!raw || raw.includes('/') || raw.includes(':') || PHONE_DATE_RE.test(raw)) return false;
  const digits = raw.replace(/\D/g, '');
  if (digits.length < 9 || digits.length > 15 || !digits.replace(/0/g, '')) return false;

  const hasPlus = raw.startsWith('+');
  const groups = raw.replace(/^\+/, '').split(/[\s().-]+/).filter(Boolean);
  if (groups.length > 1 && Math.max(...groups.map((part) => part.length)) > 6) return false;
  if (!hasPlus && groups.length === 3 && groups.every((part) => part.length === 4)) return false;

  const cue = PHONE_CUE_RE.test(context);
  if (digits.length === 9) return cue && BY_MOBILE_PREFIXES.has(digits.slice(0, 2));
  if (digits.length === 10) return cue;
  if (digits.length === 11) return digits.startsWith('7') || digits.startsWith('8') || hasPlus;
  if (digits.length >= 12) return hasPlus || (cue && digits.startsWith('375'));
  return false;
}

function scanMessageData(text) {
  const found = [];
  let masked = text;

  for (const match of text.matchAll(EMAIL_RE)) {
    const value = match[0];
    found.push({ kind: 'email', value, key: value.toLowerCase() });
    masked = maskRange(masked, match.index, match.index + match[0].length);
  }

  // Ссылки и соцсети остаются в разделе «Ссылки». Здесь они только маскируются,
  // чтобы телефон, email или @nick внутри URL не попали в контактные данные.
  for (const match of text.matchAll(URL_RE)) {
    masked = maskRange(masked, match.index, match.index + match[0].length);
  }
  for (const match of masked.matchAll(BARE_DOMAIN_RE)) {
    masked = maskRange(masked, match.index, match.index + match[0].length);
  }

  const lowered = text.toLowerCase();
  if (!SOCIAL_CUE_RE.test(text) && MENTION_CUES.some((cue) => lowered.includes(cue))) {
    for (const match of masked.matchAll(MENTION_RE)) {
      const value = `@${match[1]}`;
      found.push({ kind: 'messenger', value, key: `tg:${match[1].toLowerCase()}` });
      masked = maskRange(masked, match.index, match.index + match[0].length);
    }
  }

  for (const match of masked.matchAll(PHONE_RE)) {
    const raw = match[0].trim();
    if (!validPhone(raw, text)) continue;
    found.push({ kind: 'phone', value: raw.replace(/\s+/g, ' '), key: raw.replace(/\D/g, '') });
    masked = maskRange(masked, match.index, match.index + match[0].length);
  }

  for (const match of masked.matchAll(STREET_RE)) {
    const value = match[0].replace(/\s+/g, ' ').trim().replace(TRAILING, '');
    if (value.length >= 6) found.push({ kind: 'address', value, key: value.toLowerCase() });
  }

  const seen = new Set();
  return found.filter((item) => {
    const key = `${item.kind}:${item.key}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function queryTokens(query) {
  return String(query || '')
    .replace(/(?:^|\s)\/?(?:from|type|after|before|автор|тип|после|до):\S+/gi, ' ')
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
}

export function collectSearchData(rawChat, chatIndex = null, query = '') {
  const tokens = queryTokens(query);
  const items = new Map();

  iterChatsLocal(rawChat).forEach((chat, index) => {
    const sourceChatIndex = Number.isInteger(chat.index) ? chat.index : index;
    if (chatIndex !== null && chatIndex !== undefined && sourceChatIndex !== chatIndex) return;

    (chat.messages || []).forEach((message, messageIndex) => {
      if (message?.type !== 'message' || message.forwarded_from || message.forward_from) return;
      const text = extractText(message.text).trim();
      if (!text) return;

      for (const item of scanMessageData(text)) {
        const key = `${item.kind}:${item.key}`;
        const existing = items.get(key);
        if (existing) {
          existing.count += 1;
          existing.lastSeen = message.date || existing.lastSeen;
          if (!existing.authors.includes(message.from || 'Без автора')) existing.authors.push(message.from || 'Без автора');
          continue;
        }
        items.set(key, {
          ...item,
          label: DATA_LABELS[item.kind],
          context: text,
          author: message.from || 'Без автора',
          authors: [message.from || 'Без автора'],
          chatIndex: sourceChatIndex,
          chatName: chat.name,
          messageId: message.id ?? messageIndex,
          messageIndex,
          date: message.date || '',
          firstSeen: message.date || '',
          lastSeen: message.date || '',
          count: 1,
        });
      }
    });
  });

  return Array.from(items.values()).filter((item) => {
    if (!tokens.length) return true;
    const haystack = `${item.value} ${item.label} ${item.context} ${item.authors.join(' ')} ${item.chatName}`.toLowerCase();
    return tokens.every((token) => haystack.includes(token));
  });
}
