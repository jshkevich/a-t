const TONES = ['positive', 'neutral', 'negative'];

export function sentimentPercentages(sentiment) {
  const counts = TONES.map((key) => {
    const value = Number(sentiment?.[key]);
    return Number.isFinite(value) && value > 0 ? value : 0;
  });
  const total = counts.reduce((sum, value) => sum + value, 0);
  if (total <= 0) return null;

  const exact = counts.map((value) => (value / total) * 100);
  const percentages = exact.map(Math.floor);
  const remaining = 100 - percentages.reduce((sum, value) => sum + value, 0);
  const order = exact
    .map((value, index) => ({ index, fraction: value - percentages[index] }))
    .sort((a, b) => b.fraction - a.fraction || a.index - b.index);
  for (let index = 0; index < remaining; index += 1) percentages[order[index].index] += 1;

  return Object.fromEntries(TONES.map((key, index) => [key, percentages[index]]));
}
