import { iterChatsLocal } from './chat.js';
import { findMediaFile } from './mediaFiles.js';
import { mediaOf } from './searchWorkspace.js';

const CONTENT_KINDS = new Set(['photo', 'video', 'voice', 'audio', 'sticker']);

/**
 * Манифест для автоматической загрузки медиа в поисковую сессию. Документы
 * не индексируются, одинаковые относительные пути разных чатов остаются
 * разными записями.
 */
export function buildMediaUpload(rawChat, chatIndex, mediaFiles, { maxItems = 200, maxFileMb = 100, maxTotalMb = 512 } = {}) {
  const chat = iterChatsLocal(rawChat).find((item) => item.index === chatIndex);
  if (!chat || !(mediaFiles instanceof Map)) return { entries: [], totalBytes: 0, skipped: 0 };
  const seen = new Set();
  const entries = [];
  let totalBytes = 0;
  let skipped = 0;
  const maxBytes = Math.max(1, Number(maxFileMb)) * 1024 * 1024;
  const totalLimit = Math.max(1, Number(maxTotalMb)) * 1024 * 1024;
  (chat.messages || []).forEach((message, messageIndex) => {
    if (message?.type !== 'message') return;
    const attachment = mediaOf(message);
    if (!attachment || !CONTENT_KINDS.has(attachment.kind)) return;
    const file = findMediaFile(mediaFiles, attachment.path, chat.sourcePath || '');
    if (!file) {
      skipped += 1;
      return;
    }
    const key = `${chat.sourcePath || ''}\u0000${attachment.path}`;
    if (seen.has(key)) return;
    seen.add(key);
    const size = Number(file.size || 0);
    if (size <= 0 || size > maxBytes || totalBytes + size > totalLimit) {
      skipped += 1;
      return;
    }
    entries.push({
      sourcePath: chat.sourcePath || '',
      path: attachment.path,
      kind: attachment.kind,
      file,
      messageIndex,
      messageId: message.id ?? null,
    });
    totalBytes += size;
  });
  const limited = entries.slice(-Math.max(1, Number(maxItems)));
  return {
    entries: limited,
    totalBytes: limited.reduce((sum, entry) => sum + Number(entry.file.size || 0), 0),
    skipped: skipped + Math.max(0, entries.length - limited.length),
  };
}
