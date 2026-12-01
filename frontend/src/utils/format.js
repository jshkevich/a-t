export function pluralRu(count, forms) {
  const number = Math.abs(Number(count) || 0) % 100;
  const last = number % 10;
  if (number > 10 && number < 20) return forms[2];
  if (last === 1) return forms[0];
  if (last >= 2 && last <= 4) return forms[1];
  return forms[2];
}
