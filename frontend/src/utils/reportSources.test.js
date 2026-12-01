import { describe, expect, it } from 'vitest';
import { isNavigableSource, sourceDetail, sourcesForFact, sourceUrl } from './reportSources.js';

describe('report source links', () => {
  it('uses only local message identifiers in the URL', () => {
    const url = sourceUrl({ kind: 'message', chatIndex: 2, messageId: 45, messageIndex: 9, quote: 'секрет', author: 'Иван' });
    expect(url).toBe('/content?kind=conversation&chatIndex=2&messageId=45&messageIndex=9');
    expect(url).not.toContain('quote');
    expect(url).not.toContain('Иван');
  });

  it('keeps source coordinates but does not render quote text', () => {
    expect(sourceDetail({ kind: 'message', author: 'Иван', date: '2026-11-24T10:00:00', quote: 'QUOTE_SENTINEL' }))
      .toBe('Иван · 2026-11-24 10:00:00');
    expect(sourceDetail({ kind: 'restricted-list', field: 'restricted_sources', quote: 'QUOTE_SENTINEL' }))
      .toBe('restricted_sources');
  });

  it('links aggregate facts to the conversation and non-message sources stay local', () => {
    expect(sourceUrl({ kind: 'conversation', chatIndex: 0, count: 12 })).toBe('/content?kind=conversation&chatIndex=0');
    expect(isNavigableSource({ kind: 'profile', field: 'birthday' })).toBe(false);
    expect(sourceUrl({ kind: 'profile', field: 'birthday' })).toBe('');
  });

  it('derives grouped risk sources for reports saved before schema v7', () => {
    const fraud = { kind: 'message', chatIndex: 0, messageId: 11, messageIndex: 2, label: 'Сообщение №11' };
    const drugs = { kind: 'message', chatIndex: 0, messageId: 12, messageIndex: 3, label: 'Сообщение №12' };
    const data = {
      riskDiscovery: { hits: [
        { id: 'fraud-11', category: 'fraud' },
        { id: 'drugs-12', category: 'drugs' },
      ] },
      riskCategories: [{ category: 'fraud' }, { category: 'drugs' }],
      reportSources: {
        'risk.discovery': [{ kind: 'conversation', chatIndex: 0, count: 4 }],
        'risk.discovery.fraud-11': [fraud],
        'risk.discovery.drugs-12': [drugs],
        'risk.fraud': [fraud],
        'risk.drugs': [drugs],
      },
    };
    expect(sourcesForFact(data, 'risk.discovery.category.fraud')).toEqual([fraud]);
    expect(sourcesForFact(data, 'risk.discovery').map((item) => item.messageId)).toEqual([undefined, 11, 12]);
    expect(sourcesForFact(data, 'risk.confirmed').map((item) => item.messageId)).toEqual([11, 12]);
  });
});
