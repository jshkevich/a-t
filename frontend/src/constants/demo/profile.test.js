import { describe, expect, it } from 'vitest';
import exportJson from './export.json';
import profileJson from './profile.json';
import { createDemoImportFiles, createDemoMediaFiles, demoChatList, demoParticipants } from '../demoWorkspace.js';

function textOf(message) {
  if (typeof message?.text === 'string') return message.text;
  if (Array.isArray(message?.text)) {
    return message.text.map((part) => (typeof part === 'string' ? part : part?.text || '')).join('');
  }
  return '';
}

function resolveMessage(source) {
  const chat = exportJson.chats.list[source.chatIndex];
  const message = chat?.messages?.[source.messageIndex];
  if (!message) return null;
  if (String(message.id) !== String(source.messageId)) return null;
  return message;
}

describe('synthetic demo workspace', () => {
  it('covers every major profile block and all seven discovery categories', () => {
    expect(profileJson.meta.synthetic).toBe(true);
    expect(profileJson.meta.processedMessages).toBeGreaterThan(50);
    expect(profileJson.demographics.ageDebug.source).toBe('birthday');
    expect(profileJson.profileHistory.available).toBe(true);
    expect(profileJson.topicsAndInterests.length).toBeGreaterThanOrEqual(5);
    expect(profileJson.nlpAnalysis.sentiment.timeline.length).toBeGreaterThan(10);
    expect(profileJson.activity.hourlyCounts).toHaveLength(24);
    expect(profileJson.activity.weekdayCounts).toHaveLength(7);
    expect(profileJson.location.locations.length).toBeGreaterThanOrEqual(3);
    expect(profileJson.identifiers.phones.length).toBeGreaterThan(0);
    expect(profileJson.identifiers.emails.length).toBeGreaterThan(0);
    expect(profileJson.identifiers.addresses.length).toBeGreaterThan(0);
    expect(profileJson.links.resources.length).toBeGreaterThanOrEqual(4);
    expect(profileJson.riskCategories.length).toBeGreaterThan(0);
    expect(new Set(profileJson.riskDiscovery.hits.map((hit) => hit.category))).toEqual(new Set([
      'drugs', 'weapons', 'pornography', 'extremism', 'gambling', 'financial_scheme', 'fraud',
    ]));
  });

  it('resolves every saved message source to the exact synthetic export message', () => {
    const sources = Object.values(profileJson.reportSources).flat().filter((source) => source.kind === 'message');
    expect(sources.length).toBeGreaterThan(50);
    for (const source of sources) {
      const message = resolveMessage(source);
      expect(message, `missing source ${source.chatIndex}/${source.messageId}`).not.toBeNull();
      expect(textOf(message)).toContain(source.quote);
    }
  });

  it('keeps aggregate source counts aligned with their selected message ranges', () => {
    const aggregates = Object.values(profileJson.reportSources)
      .flat()
      .filter((source) => source.kind === 'conversation');
    expect(aggregates.length).toBeGreaterThan(5);
    for (const source of aggregates) {
      const rangeLength = source.messageIndexFrom == null
        ? exportJson.chats.list[source.chatIndex].messages.length
        : source.messageIndexTo - source.messageIndexFrom + 1;
      expect(source.count).toBeGreaterThan(0);
      expect(source.count).toBeLessThanOrEqual(rangeLength);
    }
    expect(profileJson.reportSources.summary[0].count).toBe(exportJson.chats.list[0].messages.length);
    expect(profileJson.reportSources.activity[0].count).toBe(profileJson.activity.totalWithDates);
    expect(profileJson.reportSources['risk.discovery'][0].count).toBe(profileJson.riskDiscovery.scannedCorpusIndexes.length);
  });

  it('resolves every discovery hit and keeps forwarded/warning/victim candidates', () => {
    for (const hit of profileJson.riskDiscovery.hits) {
      const message = exportJson.chats.list[hit.chatIndex].messages[hit.messageIndex];
      expect(String(message.id)).toBe(String(hit.messageId));
      expect(textOf(message)).toContain(hit.quote);
      expect(profileJson.reportSources[`risk.discovery.${hit.id}`]?.[0]?.messageId).toBe(hit.messageId);
    }
    expect(profileJson.riskDiscovery.hits.some((hit) => hit.forwarded)).toBe(true);
    expect(profileJson.riskDiscovery.hits.some((hit) => hit.participation === 'warning')).toBe(true);
    expect(profileJson.riskDiscovery.hits.some((hit) => hit.participation === 'victim')).toBe(true);
    expect(profileJson.reportSources['risk.discovery.category.fraud']).toHaveLength(3);
    expect(profileJson.reportSources['risk.discovery']).toHaveLength(11);
    expect(profileJson.reportSources['risk.confirmed']).toHaveLength(8);
  });

  it('provides several chats, participants and local attachment previews', () => {
    expect(demoChatList.length).toBeGreaterThanOrEqual(5);
    expect(demoParticipants.length).toBeGreaterThanOrEqual(2);
    const files = createDemoMediaFiles();
    expect(files.get('chats/chat_0/files/backend_notes.docx')?.size).toBeGreaterThan(100);
    expect(files.get('chats/chat_0/files/weekend_plan.txt')?.type).toBe('text/plain');
    for (const name of ['IMG_20261107_0915.jpg', 'IMG_20261107_1910.jpg', 'IMG_20261108_1230.jpg', 'IMG_20261109_1230.jpg', 'IMG_20261110_1240.jpg', 'IMG_20261113_1500.jpg', 'IMG_20261114_1025.jpg', 'IMG_20261116_1710.jpg', 'IMG_20261122_1530.jpg']) {
      expect(files.get(`chats/chat_0/photos/${name}`)?.type).toBe('image/jpeg');
    }
  });

  it('builds a folder-shaped demo import with valid JSON and media paths', async () => {
    const files = createDemoImportFiles();
    expect(files[0].name).toBe('result.json');
    expect(files[0].webkitRelativePath).toBe('TelegramExport/result.json');
    expect(JSON.parse(await files[0].text()).chats.list.length).toBeGreaterThanOrEqual(5);
    expect(files.find((file) => file.name === 'IMG_20261107_1910.jpg')?.webkitRelativePath)
      .toBe('TelegramExport/chats/chat_0/photos/IMG_20261107_1910.jpg');
  });
});
