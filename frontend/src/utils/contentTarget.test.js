import { describe, expect, it } from 'vitest';
import { contentUrl, contentWithoutSource, parseContentTarget } from './contentTarget.js';

describe('content targets', () => {
  it('round-trips a conversation source without quotes or author names', () => {
    const target = { kind: 'conversation', chatIndex: 2, messageId: 45, messageIndex: 9 };
    const url = contentUrl(target);
    expect(url).toBe('/content?kind=conversation&chatIndex=2&messageId=45&messageIndex=9');
    expect(parseContentTarget(url.split('?')[1])).toMatchObject({ ...target, messageId: '45' });
  });

  it('keeps the local report id when restoring a direct content link', () => {
    const search = contentUrl({ kind: 'conversation', reportId: 'r1', chatIndex: 2, messageId: 7 }).split('?')[1];
    expect(parseContentTarget(search)).toMatchObject({ reportId: 'r1', chatIndex: 2, messageId: '7' });
  });

  it('returns from a media source to the conversation when the banner is closed', () => {
    expect(contentWithoutSource({ kind: 'media', reportId: 'r1', chatIndex: 0, messageId: 7, messageIndex: 6 }))
      .toEqual({ kind: 'conversation', reportId: 'r1', chatIndex: 0, messageId: undefined, messageIndex: undefined });
  });

  it('supports participant, day, media and resource pages', () => {
    expect(parseContentTarget(contentUrl({ kind: 'participant', chatIndex: 0, personId: 'u1' }).split('?')[1])).toMatchObject({ kind: 'participant', personId: 'u1' });
    expect(parseContentTarget(contentUrl({ kind: 'day', chatIndex: 0, date: '2026-11-24' }).split('?')[1])).toMatchObject({ kind: 'day', date: '2026-11-24' });
    expect(parseContentTarget(contentUrl({ kind: 'media', chatIndex: 0, messageIndex: 4 }).split('?')[1])).toMatchObject({ kind: 'media', messageIndex: 4 });
    expect(parseContentTarget(contentUrl({ kind: 'resource', resourceIndex: 3 }).split('?')[1])).toMatchObject({ kind: 'resource', resourceIndex: 3 });
  });
});
