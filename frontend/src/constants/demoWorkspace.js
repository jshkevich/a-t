import exportJson from './demo/export.json';
import profileJson from './demo/profile.json';
import { DEMO_PHOTOS } from './demo/demoMediaData.js';

export const demoRawChat = exportJson;
export const demoSubscriptions = profileJson.subscriptions || [];
export const demoActiveChatIndex = 0;
export const demoUserId = 'u100';

function textOf(message) {
  if (typeof message?.text === 'string') return message.text;
  if (Array.isArray(message?.text)) {
    return message.text.map((part) => (typeof part === 'string' ? part : part?.text || '')).join('');
  }
  return '';
}

export const demoChatList = demoRawChat.chats.list.map((chat, index) => ({
  index,
  id: String(chat.id),
  name: chat.name,
  type: chat.type,
  messageCount: chat.messages.length,
  textMessageCount: chat.messages.filter((message) => message?.type === 'message' && textOf(message).trim()).length,
}));

function participantsForChat(chatIndex) {
  const chat = demoRawChat.chats.list[chatIndex];
  const people = new Map();
  (chat?.messages || []).forEach((message) => {
    if (message?.type !== 'message' || !message?.from_id || !message?.from) return;
    const id = String(message.from_id);
    const previous = people.get(id) || {
      id,
      name: message.from,
      messageCount: 0,
      mediaCount: 0,
      firstSeen: message.date || '',
      lastSeen: message.date || '',
    };
    if (textOf(message).trim()) previous.messageCount += 1;
    if (message.photo || message.file || message.media_type) previous.mediaCount += 1;
    if (message.date && (!previous.firstSeen || message.date < previous.firstSeen)) previous.firstSeen = message.date;
    if (message.date && (!previous.lastSeen || message.date > previous.lastSeen)) previous.lastSeen = message.date;
    people.set(id, previous);
  });
  return Array.from(people.values()).sort((a, b) => b.messageCount - a.messageCount || a.name.localeCompare(b.name, 'ru'));
}

export const demoParticipants = participantsForChat(demoActiveChatIndex);

const DEMO_DOCX_BASE64 = 'UEsDBBQAAAAIALxcfV15bjPX6AAAAK0BAAATAAAAW0NvbnRlbnRfVHlwZXNdLnhtbH1QyU7DMBD9FWuuKHHggBCK0wPLETiUDxjZk8SqN3nc0v49Tlt6QIXjzFv1+tXeO7GjzDYGBbdtB4KCjsaGScHn+rV5AMEFg0EXAyk4EMNq6NeHRCyqNrCCuZT0KCXrmTxyGxOFiowxeyz1zJNMqDc4kbzrunupYygUSlMWDxj6Zxpx64p42df3qUcmxyCeTsQlSwGm5KzGUnG5C+ZXSnNOaKvyyOHZJr6pBJBXExbk74Cz7r0Ok60h8YG5vKGvLPkVs5Em6q2vyvZ/mys94zhaTRf94pZy1MRcF/euvSAebfjpL49zD99QSwMEFAAAAAgAvFx9XZv9N+qtAAAAKQEAAAsAAABfcmVscy8ucmVsc43POw7CMAwG4KtE3mlaBoRQ0y4IqSsqB7ASN61oHkrCo7cnAwNFDIy2f3+W6/ZpZnanECdnBVRFCYysdGqyWsClP232wGJCq3B2lgQsFKFt6jPNmPJKHCcfWTZsFDCm5A+cRzmSwVg4TzZPBhcMplwGzT3KK2ri27Lc8fBpwNpknRIQOlUB6xdP/9huGCZJRydvhmz6ceIrkWUMmpKAhwuKq3e7yCzwpuarF5sXUEsDBBQAAAAIALxcfV1+mGKU4QAAAHEBAAARAAAAd29yZC9kb2N1bWVudC54bWyFkE1LxDAQhv9KyH2b6kGktLssikf1UMFrTGbbQDMTMqO1/96kHgQRvLzzxTzMvP3pMy7qAzIHwkFfNa1WgI58wGnQL+PD4VYrFoveLoQw6A1Yn4792nly7xFQVAEgd+ugZ5HUGcNuhmi5oQRYZhfK0Uop82RWyj5lcsBc+HEx1217Y6INqCvyjfxWY6qSq8jxfBgVbygzSHDKQ6Te1H7VvGv6vTLOgdX9092rKnEChGwFvCqHqIAC+WId7CRkKaPyePMv85FUBruoVJwiLIm3Yv9eY3DynM3e+P7I/Lh1/AJQSwECFAMUAAAACAC8XH1deW4z1+gAAACtAQAAEwAAAAAAAAAAAAAAgAEAAAAAW0NvbnRlbnRfVHlwZXNdLnhtbFBLAQIUAxQAAAAIALxcfV2b/TfqrQAAACkBAAALAAAAAAAAAAAAAACAARkBAABfcmVscy8ucmVsc1BLAQIUAxQAAAAIALxcfV1+mGKU4QAAAHEBAAARAAAAAAAAAAAAAACAAe8BAAB3b3JkL2RvY3VtZW50LnhtbFBLBQYAAAAAAwADALkAAAD/AgAAAAA=';

function decodeBase64(value) {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

export function createDemoMediaFiles() {
  if (typeof File === 'undefined') return new Map();
  const notes = new File([decodeBase64(DEMO_DOCX_BASE64)], 'demo_notes.docx', {
    type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  });
  const plan = new File([
    'Синтетический план на выходные\n\n1. Рыбалка у реки.\n2. Прогулка по городу.\n3. Музыка и фотография.\n',
  ], 'demo_plan.txt', { type: 'text/plain' });
  const entries = [
    ['chats/chat_0/files/demo_notes.docx', notes],
    ['chats/chat_0/files/demo_plan.txt', plan],
  ];
  for (const name of Object.keys(DEMO_PHOTOS)) {
    const image = new File([decodeBase64(DEMO_PHOTOS[name])], name, { type: 'image/jpeg' });
    entries.push([`chats/chat_0/photos/${name}`, image]);
  }
  return new Map(entries);
}

export function createDemoImportFiles() {
  if (typeof File === 'undefined') return [];
  const result = new File([JSON.stringify(demoRawChat)], 'result.json', {
    type: 'application/json',
    lastModified: Date.parse('2026-11-28T18:20:00+03:00'),
  });
  Object.defineProperty(result, 'webkitRelativePath', {
    value: 'DemoExport/result.json',
    configurable: true,
  });
  Object.defineProperty(result, 'text', {
    value: async () => JSON.stringify(demoRawChat),
    configurable: true,
  });
  const files = [result];
  for (const [path, file] of createDemoMediaFiles()) {
    Object.defineProperty(file, 'webkitRelativePath', {
      value: `DemoExport/${path}`,
      configurable: true,
    });
    files.push(file);
  }
  return files;
}
