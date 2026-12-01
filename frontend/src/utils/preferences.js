/** Локальные настройки интерфейса. Экспорт Telegram здесь не хранится. */
const KEY = 'a-t:preferences';
const DEFAULTS = { theme: 'light', persistReports: true, computeMode: 'auto' };
const COMPUTE_MODES = new Set(['auto', 'cpu', 'cuda']);

export function readPreferences() {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || '{}');
    return {
      theme: saved.theme === 'dark' ? 'dark' : 'light',
      persistReports: saved.persistReports !== false,
      computeMode: COMPUTE_MODES.has(saved.computeMode) ? saved.computeMode : 'auto',
    };
  } catch {
    return { ...DEFAULTS };
  }
}

export function savePreferences(value) {
  const next = {
    theme: value?.theme === 'dark' ? 'dark' : 'light',
    persistReports: value?.persistReports !== false,
    computeMode: COMPUTE_MODES.has(value?.computeMode) ? value.computeMode : 'auto',
  };
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Приватный режим: настройка действует до перезагрузки.
  }
  return next;
}

export function applyTheme(theme) {
  const value = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.dataset.theme = value;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = value === 'dark' ? '#0e1621' : '#f4f6f8';
}
