export const SEARCH_MODES = [
  { id: 'auto', label: 'Всё', title: 'Слова + смысл + вложения в одном списке' },
  { id: 'keywords', label: 'Слова', title: 'BM25 по леммам' },
  { id: 'semantic', label: 'Смысл', title: 'Эмбеддинги EmbeddingGemma' },
  { id: 'media', label: 'Вложения', title: 'Подписи, имена файлов и типы' },
];
