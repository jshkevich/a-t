import { describe, expect, it } from 'vitest';
import { collectMediaFiles, deserializeMediaFiles, findMediaFile, serializeMediaFiles } from './mediaFiles.js';

function file(name, path = name, type = 'image/jpeg') {
  return { name, webkitRelativePath: path, type };
}

describe('export media files', () => {
  it('keeps images, video, audio and documents while excluding export JSON', () => {
    const files = collectMediaFiles([
      file('photo_1.jpg', 'Telegram Export/Chats/photos/photo_1.jpg'),
      file('clip.mp4', 'Telegram Export/Chats/video_files/clip.mp4', 'video/mp4'),
      file('voice.ogg', 'Telegram Export/Chats/voice_messages/voice.ogg', 'audio/ogg'),
      file('report.pdf', 'Telegram Export/Chats/files/report.pdf', 'application/pdf'),
      file('notes.docx', 'Telegram Export/Chats/files/notes.docx', ''),
      file('message1.json', 'Telegram Export/Chats/message1.json', 'application/json'),
    ]);
    expect(files.size).toBe(5);
    expect(findMediaFile(files, 'photos/photo_1.jpg')).toBe(files.get('Telegram Export/Chats/photos/photo_1.jpg'));
    expect(findMediaFile(files, 'video_files/clip.mp4')?.name).toBe('clip.mp4');
    expect(findMediaFile(files, 'files/report.pdf')?.name).toBe('report.pdf');
    expect(findMediaFile(files, 'files/notes.docx')?.name).toBe('notes.docx');
  });

  it('does not guess a file when duplicate relative paths are ambiguous', () => {
    const files = collectMediaFiles([
      file('photo.jpg', 'Chats/A/photos/photo.jpg'),
      file('photo.jpg', 'Chats/B/photos/photo.jpg'),
    ]);
    expect(findMediaFile(files, 'photos/photo.jpg')).toBeNull();
    expect(findMediaFile(files, 'photos/photo.jpg', 'Chats/A/message1.json')).toBe(files.get('Chats/A/photos/photo.jpg'));
    expect(findMediaFile(files, 'photos/photo.jpg', 'Chats/B/message1.json')).toBe(files.get('Chats/B/photos/photo.jpg'));
  });

  it('serializes files for IndexedDB without mixing duplicate basenames', () => {
    const files = collectMediaFiles([
      file('photo.jpg', 'Chats/A/photos/photo.jpg'),
      file('photo.jpg', 'Chats/B/photos/photo.jpg'),
    ]);
    const restored = deserializeMediaFiles(serializeMediaFiles(files));
    expect(restored.size).toBe(2);
    expect(findMediaFile(restored, 'A/photos/photo.jpg')?.webkitRelativePath).toBe('Chats/A/photos/photo.jpg');
    expect(findMediaFile(restored, 'B/photos/photo.jpg')?.webkitRelativePath).toBe('Chats/B/photos/photo.jpg');
  });
});
