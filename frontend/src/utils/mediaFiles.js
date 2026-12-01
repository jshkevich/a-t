const IMAGE_EXT = /\.(avif|bmp|gif|heic|heif|jpe?g|png|webp)$/i;
const MEDIA_EXT = /\.(mp4|m4v|mov|mkv|avi|webm|ogv|mp3|m4a|aac|ogg|oga|opus|wav|flac|pdf|txt|md|csv|log|xml|ya?ml|ini|toml|js|ts|py|html?|css|docx?|xlsx?|pptx?|odt|ods|odp|rtf|epub|zip|7z|rar)$/i;
const MEDIA_MIME = /^(image|video|audio)\//i;
const DOCUMENT_MIME = /^(text\/|application\/(pdf|msword|vnd\.openxmlformats-officedocument|vnd\.oasis\.opendocument|rtf|epub\+zip|zip|x-7z-compressed|x-rar-compressed))/i;

function normalizePath(value) {
  return String(value || '').replace(/\\/g, '/').replace(/^\.\//, '').replace(/^\/+/, '');
}

function isSupportedMediaFile(file) {
  if (!file) return false;
  const name = String(file.name || '');
  if (/\.json$/i.test(name) || name.startsWith('.')) return false;
  return MEDIA_MIME.test(file.type || '') || DOCUMENT_MIME.test(file.type || '') || IMAGE_EXT.test(name) || MEDIA_EXT.test(name);
}

/** Файлы вложений из выбранной папки экспорта (JSON сюда не попадает). */
export function collectMediaFiles(fileList) {
  const result = new Map();
  Array.from(fileList || []).forEach((file) => {
    if (!isSupportedMediaFile(file)) return;
    const path = normalizePath(file.webkitRelativePath || file.name);
    if (path) result.set(path, file);
  });
  return result;
}

export function serializeMediaFiles(files) {
  return files instanceof Map ? Array.from(files.entries()) : [];
}

export function deserializeMediaFiles(value) {
  return new Map(Array.isArray(value) ? value.filter((item) => Array.isArray(item) && item[1]) : []);
}

/** Путь в JSON относительно папки чата может быть короче webkitRelativePath. */
export function findMediaFile(files, path, sourcePath = '') {
  if (!(files instanceof Map) || !path) return null;
  const wanted = normalizePath(path);
  const sourceDir = normalizePath(sourcePath).split('/').slice(0, -1).join('/');
  if (sourceDir) {
    const scoped = normalizePath(`${sourceDir}/${wanted}`);
    if (files.has(scoped)) return files.get(scoped);
  }
  if (files.has(wanted)) return files.get(wanted);
  const suffixMatches = Array.from(files.entries()).filter(([key]) => key.endsWith(`/${wanted}`) || wanted.endsWith(`/${key}`));
  if (suffixMatches.length === 1) return suffixMatches[0][1];
  const name = wanted.split('/').pop();
  const matches = Array.from(files.entries()).filter(([key]) => key.split('/').pop() === name);
  return matches.length === 1 ? matches[0][1] : null;
}
