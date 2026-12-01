import exportJson from './demo/export.json';
import profileJson from './demo/profile.json';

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

const DEMO_PNG_BASE64 = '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';

const DEMO_DOCX_BASE64 = 'UEsDBBQAAAAIALxcfV15bjPX6AAAAK0BAAATAAAAW0NvbnRlbnRfVHlwZXNdLnhtbH1QyU7DMBD9FWuuKHHggBCK0wPLETiUDxjZk8SqN3nc0v49Tlt6QIXjzFv1+tXeO7GjzDYGBbdtB4KCjsaGScHn+rV5AMEFg0EXAyk4EMNq6NeHRCyqNrCCuZT0KCXrmTxyGxOFiowxeyz1zJNMqDc4kbzrunupYygUSlMWDxj6Zxpx64p42df3qUcmxyCeTsQlSwGm5KzGUnG5C+ZXSnNOaKvyyOHZJr6pBJBXExbk74Cz7r0Ok60h8YG5vKGvLPkVs5Em6q2vyvZ/mys94zhaTRf94pZy1MRcF/euvSAebfjpL49zD99QSwMEFAAAAAgAvFx9XZv9N+qtAAAAKQEAAAsAAABfcmVscy8ucmVsc43POw7CMAwG4KtE3mlaBoRQ0y4IqSsqB7ASN61oHkrCo7cnAwNFDIy2f3+W6/ZpZnanECdnBVRFCYysdGqyWsClP232wGJCq3B2lgQsFKFt6jPNmPJKHCcfWTZsFDCm5A+cRzmSwVg4TzZPBhcMplwGzT3KK2ri27Lc8fBpwNpknRIQOlUB6xdP/9huGCZJRydvhmz6ceIrkWUMmpKAhwuKq3e7yCzwpuarF5sXUEsDBBQAAAAIALxcfV1+mGKU4QAAAHEBAAARAAAAd29yZC9kb2N1bWVudC54bWyFkE1LxDAQhv9KyH2b6kGktLssikf1UMFrTGbbQDMTMqO1/96kHgQRvLzzxTzMvP3pMy7qAzIHwkFfNa1WgI58wGnQL+PD4VYrFoveLoQw6A1Yn4792nly7xFQVAEgd+ugZ5HUGcNuhmi5oQRYZhfK0Uop82RWyj5lcsBc+HEx1217Y6INqCvyjfxWY6qSq8jxfBgVbygzSHDKQ6Te1H7VvGv6vTLOgdX9092rKnEChGwFvCqHqIAC+WId7CRkKaPyePMv85FUBruoVJwiLIm3Yv9eY3DynM3e+P7I/Lh1/AJQSwECFAMUAAAACAC8XH1deW4z1+gAAACtAQAAEwAAAAAAAAAAAAAAgAEAAAAAW0NvbnRlbnRfVHlwZXNdLnhtbFBLAQIUAxQAAAAIALxcfV2b/TfqrQAAACkBAAALAAAAAAAAAAAAAACAARkBAABfcmVscy8ucmVsc1BLAQIUAxQAAAAIALxcfV1+mGKU4QAAAHEBAAARAAAAAAAAAAAAAACAAe8BAAB3b3JkL2RvY3VtZW50LnhtbFBLBQYAAAAAAwADALkAAAD/AgAAAAA=';

function decodeBase64(value) {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

export function createDemoMediaFiles() {
  if (typeof File === 'undefined') return new Map();
  const photo = new File([decodeBase64(DEMO_PNG_BASE64)], 'demo_sunset.png', { type: 'image/png' });
  const notes = new File([decodeBase64(DEMO_DOCX_BASE64)], 'demo_notes.docx', {
    type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  });
  const plan = new File([
    'Синтетический план на выходные\n\n1. Рыбалка у реки.\n2. Прогулка по городу.\n3. Музыка и фотография.\n',
  ], 'demo_plan.txt', { type: 'text/plain' });
  return new Map([
    ['chats/chat_0/photos/demo_sunset.png', photo],
    ['chats/chat_0/files/demo_notes.docx', notes],
    ['chats/chat_0/files/demo_plan.txt', plan],
  ]);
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
