import { describe, expect, it } from 'vitest';
import { buildMediaUpload } from './mediaManifest.js';

const rawChat = { chats: { list: [
  { id: 'a', name: 'A', type: 'personal_chat', sourcePath: 'Export/A/message1.json', messages: [
    { id: 1, type: 'message', media_type: 'video_file', file: 'video_files/clip.mp4' },
    { id: 2, type: 'message', media_type: 'document', file: 'files/report.pdf' },
    { id: 3, type: 'message', media_type: 'voice_message', file: 'voice_messages/voice.ogg' },
  ] },
  { id: 'b', name: 'B', type: 'personal_chat', sourcePath: 'Export/B/message1.json', messages: [
    { id: 1, type: 'message', media_type: 'video_file', file: 'video_files/clip.mp4' },
  ] },
] } };

function file(name, path, size = 10) {
  return { name, size, webkitRelativePath: path };
}

describe('explicit media upload manifest', () => {
  it('keeps source scope and excludes documents', () => {
    const files = new Map([
      ['Export/A/video_files/clip.mp4', file('clip.mp4', 'Export/A/video_files/clip.mp4')],
      ['Export/B/video_files/clip.mp4', file('clip.mp4', 'Export/B/video_files/clip.mp4')],
      ['Export/A/files/report.pdf', file('report.pdf', 'Export/A/files/report.pdf')],
    ]);
    const first = buildMediaUpload(rawChat, 0, files);
    const second = buildMediaUpload(rawChat, 1, files);
    expect(first.entries.map((entry) => [entry.sourcePath, entry.path])).toEqual([
      ['Export/A/message1.json', 'video_files/clip.mp4'],
    ]);
    expect(second.entries[0].sourcePath).toBe('Export/B/message1.json');
    expect(second.entries[0].file).toBe(files.get('Export/B/video_files/clip.mp4'));
  });

  it('does not guess duplicate files without a source path', () => {
    const files = new Map([
      ['Export/A/video_files/clip.mp4', file('clip.mp4', 'Export/A/video_files/clip.mp4')],
      ['Export/B/video_files/clip.mp4', file('clip.mp4', 'Export/B/video_files/clip.mp4')],
    ]);
    const chat = { chats: { list: [{ id: 'x', name: 'X', messages: [
      { id: 1, type: 'message', media_type: 'video_file', file: 'video_files/clip.mp4' },
    ] }] } };
    expect(buildMediaUpload(chat, 0, files).entries).toEqual([]);
  });

  it('enforces file and total limits', () => {
    const files = new Map([
      ['Export/A/video_files/clip.mp4', file('clip.mp4', 'Export/A/video_files/clip.mp4', 20 * 1024 * 1024)],
      ['Export/A/voice_messages/voice.ogg', file('voice.ogg', 'Export/A/voice_messages/voice.ogg', 10)],
    ]);
    const plan = buildMediaUpload(rawChat, 0, files, { maxFileMb: 10, maxTotalMb: 1 });
    expect(plan.entries.map((entry) => entry.kind)).toEqual(['voice']);
    expect(plan.skipped).toBe(1);
  });
});
