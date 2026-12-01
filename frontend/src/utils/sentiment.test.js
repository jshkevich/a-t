import { describe, expect, it } from 'vitest';
import { sentimentPercentages } from './sentiment.js';

describe('sentimentPercentages', () => {
  it('converts message counts to percentages that sum to 100', () => {
    expect(sentimentPercentages({ positive: 21, neutral: 123, negative: 6 })).toEqual({
      positive: 14,
      neutral: 82,
      negative: 4,
    });
  });

  it('returns null when the model produced no classified messages', () => {
    expect(sentimentPercentages({ positive: 0, neutral: 0, negative: 0 })).toBeNull();
    expect(sentimentPercentages(null)).toBeNull();
  });

  it('ignores invalid and negative counters', () => {
    expect(sentimentPercentages({ positive: '2', neutral: -1, negative: Number.NaN })).toEqual({
      positive: 100,
      neutral: 0,
      negative: 0,
    });
  });
});
