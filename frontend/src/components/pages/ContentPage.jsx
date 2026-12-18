import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  BarChart3,
  CalendarDays,
  Download,
  ExternalLink,
  FileText,
  Globe,
  Hash,
  Image as ImageIcon,
  Link2,
  MessageCircle,
  Mic,
  RefreshCw,
  Search,
  ShieldAlert,
  Sparkles,
  Sticker,
  Tag,
  UserRound,
  Users,
  Video,
  X,
} from 'lucide-react';
import { authorIdOf, extractText, iterChatsLocal, messageAuthorName } from '../../utils/chat.js';
import { findMediaFile } from '../../utils/mediaFiles.js';
import { dateParts, mediaOf } from '../../utils/searchWorkspace.js';
import { extractUrls } from '../../utils/searchViews.js';
import { pluralRu } from '../../utils/format.js';
import { sourceDetail, sourceTitle } from '../../utils/reportSources.js';
import { sentimentPercentages } from '../../utils/sentiment.js';
import { telegramLinkPreview } from '../../api/analyzeClient.js';

const KIND_LABELS = { photo: 'Фото', video: 'Видео', voice: 'Голосовое', audio: 'Аудио', sticker: 'Стикер', file: 'Файл' };
const EMPTY_MEDIA = new Map();
const MESSAGE_LINK_PREVIEW_LIMIT = 12;
const SERVICE_LABELS = {
  pin_message: 'Закрепляет сообщение',
  edit_group_photo: 'Меняет фото группы',
  delete_group_photo: 'Удаляет фото группы',
  new_chat_title: 'Меняет название чата',
  new_chat_members: 'Добавляет участников',
  left_chat_members: 'Удаляет участников',
};

function messageDomId(chatIndex, message) {
  return `content-message-${chatIndex}-${message.messageIndex}`;
}

function matchesMessage(message, target) {
  if (!target) return false;
  if (target.messageId !== null && target.messageId !== undefined && target.messageId !== '') {
    return String(message.messageId) === String(target.messageId);
  }
  return Number.isInteger(target.messageIndex) && message.messageIndex === target.messageIndex;
}

function useMediaUrls(mediaFiles, sourcePath) {
  const cache = useRef(new Map());
  const generation = useRef(0);
  useEffect(() => {
    const token = ++generation.current;
    return () => {
      // React StrictMode монтирует эффект дважды: немедленный revoke в первой
      // очистке оставлял уже отрисованный <img> с мёртвым blob URL. Откладываем
      // очистку и проверяем, что эффект действительно не перемонтировался.
      queueMicrotask(() => {
        if (generation.current !== token) return;
        cache.current.forEach((url) => URL.revokeObjectURL(url));
        cache.current.clear();
      });
    };
  }, []);
  return (path) => {
    const file = findMediaFile(mediaFiles, path, sourcePath);
    if (!file) return '';
    if (!cache.current.has(file)) cache.current.set(file, URL.createObjectURL(file));
    return cache.current.get(file);
  };
}

function InsightCard({ icon: Icon, title, children, action = null }) {
  return (
    <section className="content-insight">
      <header><span>{Icon ? <Icon size={16} /> : null}<b>{title}</b></span>{action}</header>
      <div className="content-insight__body">{children}</div>
    </section>
  );
}

function ToneBars({ sentiment }) {
  const percentages = sentimentPercentages(sentiment);
  if (!percentages) return <p className="content-muted">Тональность не определена.</p>;
  const values = [
    ['Позитив', percentages?.positive || 0, 'positive'],
    ['Нейтрально', percentages?.neutral || 0, 'neutral'],
    ['Негатив', percentages?.negative || 0, 'negative'],
  ];
  return (
    <div className="content-tone">
      {values.map(([label, value, tone]) => (
        <div key={label}><span>{label}</span><i><b className={tone} style={{ width: `${Math.max(0, Math.min(100, Number(value) || 0))}%` }} /></i><small>{value}%</small></div>
      ))}
    </div>
  );
}

const TEXT_EXTENSIONS = new Set(['txt', 'md', 'csv', 'log', 'xml', 'yaml', 'yml', 'ini', 'toml', 'js', 'ts', 'py', 'html', 'htm', 'css']);
const IMAGE_EXTENSIONS = /\.(avif|bmp|gif|heic|heif|jpe?g|png|webp)$/i;
const VIDEO_EXTENSIONS = /\.(mp4|m4v|mov|mkv|avi|webm|ogv)$/i;
const AUDIO_EXTENSIONS = /\.(mp3|m4a|aac|ogg|oga|opus|wav|flac)$/i;

function previewKind(name) {
  const extension = String(name || '').split('.').pop()?.toLowerCase();
  if (IMAGE_EXTENSIONS.test(name || '')) return 'image';
  if (VIDEO_EXTENSIONS.test(name || '')) return 'video';
  if (AUDIO_EXTENSIONS.test(name || '')) return 'audio';
  if (extension === 'pdf') return 'pdf';
  if (extension === 'docx') return 'docx';
  if (TEXT_EXTENSIONS.has(extension)) return 'text';
  return 'other';
}

function FileDownload({ url, name }) {
  return <a className="content-file" href={url} download={name}><FileText size={18} /><span>{name}</span><Download size={16} /></a>;
}

function FilePreview({ url, name }) {
  const kind = previewKind(name);
  const [content, setContent] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [truncated, setTruncated] = useState(false);

  useEffect(() => {
    if (!url || !['text', 'docx'].includes(kind)) return undefined;
    const controller = new AbortController();
    let cancelled = false;
    const load = async () => {
      setLoading(true);
      setError('');
      setContent('');
      setTruncated(false);
      try {
        const response = await fetch(url, { signal: controller.signal });
        if (!response.ok) throw new Error('Файл не удалось прочитать');
        if (kind === 'docx') {
          const blob = await response.blob();
          if (blob.size > 20 * 1024 * 1024) throw new Error('DOCX больше 20 МБ — скачайте файл');
          const arrayBuffer = await blob.arrayBuffer();
          const mammoth = await import('mammoth');
          const result = await mammoth.extractRawText({ arrayBuffer });
          if (!cancelled) setContent(String(result.value || '').slice(0, 512 * 1024));
        } else {
          const blob = await response.blob();
          const limit = 512 * 1024;
          const part = blob.size > limit ? blob.slice(0, limit) : blob;
          const text = await part.text();
          if (!cancelled) {
            setContent(text);
            setTruncated(blob.size > limit);
          }
        }
      } catch (loadError) {
        if (!cancelled && loadError?.name !== 'AbortError') setError('Не удалось построить предпросмотр. Скачайте файл, чтобы открыть его полностью.');
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    load();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [url, name, kind]);

  if (kind === 'image') {
    return <div className="content-file-preview content-file-preview--image"><img src={url} alt={name} /></div>;
  }
  if (kind === 'pdf') {
    return (
      <section className="content-file-preview content-file-preview--pdf" aria-label={`Предпросмотр ${name}`}>
        <iframe src={url} title={`Предпросмотр PDF: ${name}`} />
        <FileDownload url={url} name={name} />
      </section>
    );
  }
  if (kind === 'text' || kind === 'docx') {
    return (
      <section className="content-file-preview content-file-preview--text" aria-label={`Предпросмотр ${name}`}>
        <header><b>{name}</b><FileDownload url={url} name={name} /></header>
        {loading ? <p role="status"><span className="a-spinner" /> Готовим текст документа…</p> : null}
        {error ? <p className="content-risk-note" role="status">{error}</p> : null}
        {content ? <pre>{content}</pre> : null}
        {truncated ? <small>Показаны первые 512 КиБ. Скачайте файл для полного текста.</small> : null}
      </section>
    );
  }
  return (
    <section className="content-file-preview content-file-preview--other">
      <FileText size={34} />
      <b>{name}</b>
      <p>Встроенный предпросмотр для этого формата недоступен.</p>
      <FileDownload url={url} name={name} />
    </section>
  );
}

function ResourcePreview({ resource }) {
  const url = resource?.url || '';
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const load = useCallback(async (force = false) => {
    if (!url) return;
    setLoading(true);
    setError('');
    try {
      setPreview(await telegramLinkPreview(url, { force }));
    } catch (loadError) {
      setPreview(null);
      setError(loadError?.message || 'Не удалось загрузить предпросмотр ссылки');
    } finally {
      setLoading(false);
    }
  }, [url]);

  useEffect(() => { load(); }, [load]);

  return (
    <section className="resource-preview" aria-label="Предпросмотр ссылки">
      <header><span><Globe size={17} /> Предпросмотр ресурса</span><button className="a-icon-btn" type="button" onClick={() => load(true)} disabled={loading} aria-label="Обновить предпросмотр"><RefreshCw size={15} /></button></header>
      {loading ? <p role="status"><span className="a-spinner" /> Загружаем метаданные страницы…</p> : null}
      {error ? <p className="content-risk-note" role="status">{error}</p> : null}
      {preview ? (
        <div className="resource-preview__body">
          <small>{preview.siteName || preview.url || url}</small>
          <h3>{preview.title || resource?.name || resource?.host || url}</h3>
          {preview.description ? <p>{preview.description}</p> : null}
          {preview.imageDataUrl ? (
            <img
              className="resource-preview__image"
              src={preview.imageDataUrl}
              alt={preview.title || resource?.name || 'Изображение страницы'}
              loading="lazy"
              referrerPolicy="no-referrer"
            />
          ) : null}
          {preview.status !== 'ok' ? <p className="content-muted">{preview.note || 'Предпросмотр недоступен.'}</p> : null}
        </div>
      ) : null}
      <footer>Загружаются заголовок, описание и изображение Open Graph/Twitter. Скрипты не выполняются; содержимое страницы не используется в профиле и не сохраняется.</footer>
    </section>
  );
}

function Attachment({ message, urlFor, onOpenContent, chatIndex, large = false }) {
  const media = mediaOf(message);
  if (!media) return null;
  const url = urlFor(media.path);
  const name = media.path.split('/').pop() || KIND_LABELS[media.kind] || 'Файл';
  const kind = previewKind(name);
  const image = media.kind === 'photo' || media.kind === 'sticker' || kind === 'image';
  const video = media.kind === 'video' || kind === 'video';
  const audio = media.kind === 'voice' || media.kind === 'audio' || kind === 'audio';
  if (image && url) {
    const content = <img src={url} alt={message.text || name} loading="lazy" />;
    return large ? <div className={`content-attachment content-attachment--image is-large`}>{content}</div> : (
      <button type="button" className="content-attachment content-attachment--image" onClick={() => onOpenContent?.({ kind: 'media', chatIndex, messageId: message.messageId, messageIndex: message.messageIndex })}>{content}</button>
    );
  }
  if (audio && url) {
    return <audio className="content-audio" controls src={url} preload="metadata" aria-label={name} />;
  }
  if (video && url) {
    return <video className="content-video" controls playsInline src={url} preload="metadata" aria-label={name} />;
  }
  if (media.kind === 'file' && url) {
    return large ? <FilePreview url={url} name={name} /> : (
      <button className="content-file" type="button" onClick={() => onOpenContent?.({ kind: 'media', chatIndex, messageId: message.messageId, messageIndex: message.messageIndex })}><FileText size={18} /><span>{name}</span><small>Открыть документ</small></button>
    );
  }
  return url ? <FileDownload url={url} name={name} /> : (
    <div className="content-file content-file--missing">{image ? <ImageIcon size={18} /> : video ? <Video size={18} /> : audio ? <Mic size={18} /> : media.kind === 'sticker' ? <Sticker size={18} /> : <FileText size={18} />}<span>{name}</span><small>Файл не выбран</small></div>
  );
}

function MessageLinkPreviews({ text, previews, enabledUrls }) {
  const urls = extractUrls(text, 3).filter((url) => enabledUrls.has(url));
  if (!urls.length) return null;
  return (
    <div className="message-link-previews">
      {urls.map((url) => {
        const preview = previews[url];
        if (!preview) {
          return <div className="message-link-preview message-link-preview--loading" role="status" aria-label="Загружаем предпросмотр ссылки" key={url}><span /><div><i /><i /></div></div>;
        }
        if (preview.status !== 'ok') return null;
        return (
          <a className="message-link-preview" href={url} target="_blank" rel="noreferrer" key={url}>
            {preview.imageDataUrl ? <img src={preview.imageDataUrl} alt="" loading="lazy" referrerPolicy="no-referrer" /> : <span className="message-link-preview__icon"><Link2 size={20} /></span>}
            <span className="message-link-preview__copy">
              <small>{preview.siteName || new URL(url).hostname}</small>
              <b>{preview.title || url}</b>
              {preview.description ? <span>{preview.description}</span> : null}
            </span>
          </a>
        );
      })}
    </div>
  );
}

function Thread({ chat, messages, urlFor, sourceTarget, onOpenContent, linkPreviews, previewUrls }) {
  const groups = useMemo(() => {
    const byDay = new Map();
    messages.forEach((message) => {
      const date = dateParts(message.date);
      const key = date.key || 'undated';
      if (!byDay.has(key)) byDay.set(key, { key, title: date.title, weekday: date.weekday, messages: [] });
      byDay.get(key).messages.push(message);
    });
    return Array.from(byDay.values()).sort((a, b) => {
      if (a.key === 'undated') return 1;
      if (b.key === 'undated') return -1;
      return a.key.localeCompare(b.key);
    });
  }, [messages]);

  if (!messages.length) return <div className="content-empty"><MessageCircle size={28} /><b>Сообщений нет</b><span>В этой области экспорта не найдено обычных сообщений.</span></div>;

  return (
    <div className="content-thread">
      {groups.map((day) => (
        <section className="content-day" key={day.key} aria-label={day.key === 'undated' ? day.title : `${day.title} ${day.key.slice(0, 4)}`}>
          <div className="content-date"><span>{day.title}{day.weekday ? ` · ${day.weekday}` : ''}</span></div>
          {day.messages.map((message) => {
            const target = matchesMessage(message, sourceTarget);
            if (message.type === 'service') {
              return <div className="content-service" key={message.messageIndex}>{SERVICE_LABELS[message.action] || 'Служебное событие'}</div>;
            }
            return (
              <article
                id={target ? messageDomId(chat.index, message) : undefined}
                className={`content-message${target ? ' is-source' : ''}`}
                key={message.messageIndex}
                tabIndex={target ? -1 : undefined}
                aria-current={target ? 'true' : undefined}
              >
                <span className="content-message__avatar" aria-hidden="true">{String(messageAuthorName(message) || '?').charAt(0).toUpperCase()}</span>
                <div className="content-message__body">
                  <header><b>{messageAuthorName(message) || 'Без автора'}</b><time>{String(message.date || '').slice(11, 16)}</time>{message.forwarded_from || message.forward_from ? <small>переслано</small> : null}</header>
                  {message.text ? <p>{extractText(message.text)}</p> : null}
                  <MessageLinkPreviews text={extractText(message.text)} previews={linkPreviews} enabledUrls={previewUrls} />
                  <Attachment message={message} urlFor={urlFor} onOpenContent={onOpenContent} chatIndex={chat.index} />
                </div>
              </article>
            );
          })}
        </section>
      ))}
    </div>
  );
}

export default function ContentPage({
  rawChat,
  participants = [],
  activeChatIndex = null,
  profileData = null,
  analyzedChatIndex = null,
  analyzedUserId = null,
  mediaFiles = EMPTY_MEDIA,
  target,
  onBack,
  onSearch,
  onAnalyzeChat,
  onAnalyzeParticipant,
  onOpenContent,
  onSourceClear,
  onOpenReport,
  busyChat = null,
}) {
  const kind = target?.kind || 'conversation';
  const chatIndex = Number.isInteger(target?.chatIndex) ? target.chatIndex : activeChatIndex;
  const chat = useMemo(() => iterChatsLocal(rawChat).find((item) => item.index === chatIndex) || null, [rawChat, chatIndex]);
  const urlFor = useMediaUrls(mediaFiles, chat?.sourcePath);
  const contentKey = `${kind}|${chatIndex}|${target?.personId ?? ''}|${target?.date ?? ''}|${target?.messageId ?? ''}|${target?.messageIndex ?? ''}`;
  const [visibleWindow, setVisibleWindow] = useState({ rawChat, key: contentKey, limit: 300 });
  const [discoveryLimit, setDiscoveryLimit] = useState(12);
  const visibleLimit = visibleWindow.rawChat === rawChat && visibleWindow.key === contentKey ? visibleWindow.limit : 300;
  const allMessages = useMemo(() => (chat?.messages || []).map((message, messageIndex) => ({ ...message, messageIndex, messageId: message.id ?? null })), [chat]);
  const ordinary = useMemo(() => allMessages.filter((message) => message.type === 'message'), [allMessages]);
  const people = useMemo(() => {
    const map = new Map();
    ordinary.forEach((message) => {
      const id = authorIdOf(message);
      if (!id) return;
      const current = map.get(id) || { id, name: messageAuthorName(message) || id, count: 0 };
      current.count += 1;
      current.name = messageAuthorName(message) || current.name;
      map.set(id, current);
    });
    const server = new Map((participants || []).map((person) => [String(person.id), person]));
    return Array.from(map.values()).map((person) => ({ ...person, count: server.get(person.id)?.messageCount ?? person.count })).sort((a, b) => b.count - a.count || a.name.localeCompare(b.name, 'ru'));
  }, [ordinary, participants]);

  const person = kind === 'participant' ? people.find((item) => item.id === String(target.personId)) || { id: String(target.personId || ''), name: `Участник ${target.personId || ''}`, count: 0 } : null;
  const messages = useMemo(() => {
    if (kind === 'participant') return ordinary.filter((message) => authorIdOf(message) === String(target.personId));
    if (kind === 'day') return allMessages.filter((message) => String(message.date || '').slice(0, 10) === target.date);
    if (kind === 'media') return allMessages.filter((message) => matchesMessage(message, target));
    return allMessages;
  }, [allMessages, ordinary, kind, target]);

  const sourceIndex = messages.findIndex((message) => matchesMessage(message, target));
  const baseStart = Math.max(0, messages.length - visibleLimit);
  let start = baseStart;
  let end = messages.length;
  if (sourceIndex >= 0) {
    start = Math.max(0, sourceIndex - Math.floor(visibleLimit / 2));
    end = Math.min(messages.length, start + visibleLimit);
    if (end - start < visibleLimit) start = Math.max(0, end - visibleLimit);
  }
  const visibleMessages = useMemo(() => messages.slice(start, end), [messages, start, end]);
  const [messageLinkPreviews, setMessageLinkPreviews] = useState({});
  const previewUrls = useMemo(() => {
    const urls = new Set();
    for (const message of visibleMessages) {
      for (const url of extractUrls(extractText(message.text), 3)) {
        if (urls.size >= MESSAGE_LINK_PREVIEW_LIMIT) return urls;
        urls.add(url);
      }
    }
    return urls;
  }, [visibleMessages]);
  const previewTargets = useMemo(() => Array.from(previewUrls), [previewUrls]);

  useEffect(() => {
    let cancelled = false;
    let cursor = 0;
    const worker = async () => {
      while (!cancelled) {
        const url = previewTargets[cursor];
        cursor += 1;
        if (!url) return;
        try {
          const preview = await telegramLinkPreview(url);
          if (!cancelled) setMessageLinkPreviews((previous) => ({ ...previous, [url]: preview }));
        } catch (error) {
          if (!cancelled) setMessageLinkPreviews((previous) => ({ ...previous, [url]: { status: 'error', note: error?.message || 'Предпросмотр недоступен' } }));
        }
      }
    };
    void Promise.all(Array.from({ length: Math.min(4, previewTargets.length) }, worker));
    return () => { cancelled = true; };
  }, [previewTargets]);

  const highlighted = messages.find((message) => matchesMessage(message, target));
  const highlightedSource = highlighted ? {
    kind: 'message',
    label: `Сообщение №${highlighted.messageId ?? highlighted.messageIndex + 1}`,
    author: messageAuthorName(highlighted) || 'Без автора',
    date: highlighted.date || '',
  } : null;

  useEffect(() => {
    const message = messages.find((item) => matchesMessage(item, target));
    if (!message) return;
    const frame = window.requestAnimationFrame(() => {
      const element = document.getElementById(messageDomId(chatIndex, message));
      element?.scrollIntoView?.({ behavior: 'smooth', block: 'center' });
      element?.focus?.({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [chatIndex, messages, target]);

  const chatProfile = profileData?.meta?.scope === 'chat' && analyzedChatIndex === chatIndex ? profileData : null;
  const personProfile = profileData?.meta?.scope === 'user' && analyzedChatIndex === chatIndex && String(analyzedUserId) === String(target?.personId) ? profileData : null;
  const resource = kind === 'resource' ? profileData?.links?.resources?.[target.resourceIndex] : null;
  const title = kind === 'participant' ? person?.name : kind === 'day' ? dateParts(target?.date).title : kind === 'media' ? 'Медиа' : kind === 'resource' ? resource?.name || 'Ресурс' : chat?.name || 'Переписка';
  const subtitle = kind === 'participant' ? `${person?.count || 0} ${pluralRu(person?.count || 0, ['сообщение', 'сообщения', 'сообщений'])} в чате` : kind === 'day' ? dateParts(target?.date).weekday : kind === 'media' ? KIND_LABELS[mediaOf(messages[0])?.kind] || 'Медиа' : kind === 'resource' ? resource?.kindLabel || 'Ссылка' : `${ordinary.length} ${pluralRu(ordinary.length, ['сообщение', 'сообщения', 'сообщений'])} · ${people.length} ${pluralRu(people.length, ['участник', 'участника', 'участников'])}`;

  if (!rawChat || !chat) {
    return <section className="a-page content-page"><div className="a-empty"><MessageCircle size={28} /><h1>Сначала выберите чат</h1><p>Откройте импорт или вернитесь к поиску.</p><button className="a-btn a-btn--dark" type="button" onClick={onBack}>К поиску</button></div></section>;
  }

  const riskProfile = kind === 'participant' ? personProfile : chatProfile;
  useEffect(() => setDiscoveryLimit(12), [riskProfile]);
  const riskItems = riskProfile?.riskCategories || [];
  const discoveryHits = riskProfile?.riskDiscovery?.hits || [];
  const discoveryStatus = riskProfile?.riskDiscovery?.status || 'unavailable';
  const discoveryEnabled = riskProfile?.meta?.riskMode === 'high-recall';
  const discoveryAvailable = discoveryStatus === 'completed' || discoveryStatus === 'partial';
  const riskStatus = riskProfile?.meta?.riskStatus || 'completed';
  const riskUnavailable = riskStatus !== 'completed'
    || Boolean(riskProfile?.meta?.disabledPersonalStages?.includes('risk'));
  const topicNames = Array.from(new Set([
    ...(riskProfile?.topicsAndInterests || []).map((item) => item.name).filter(Boolean),
    ...(riskUnavailable ? [] : riskItems.map((item) => item.name || item.category).filter(Boolean)),
  ]));

  return (
    <section className="a-page content-page">
      <header className="content-head">
        <button className="a-icon-btn" type="button" onClick={onBack} aria-label="Назад к поиску"><ArrowLeft size={19} /></button>
        <span className="content-head__avatar">{kind === 'participant' ? <UserRound size={22} /> : kind === 'day' ? <CalendarDays size={22} /> : kind === 'media' ? <ImageIcon size={22} /> : kind === 'resource' ? <Link2 size={22} /> : <MessageCircle size={22} />}</span>
        <div><h1>{title}</h1><p>{subtitle}{chat?.name && kind !== 'conversation' ? ` · ${chat.name}` : ''}</p></div>
        <div className="content-head__actions">
          <button className="a-btn a-btn--ghost" type="button" onClick={onSearch}><Search size={16} /> Поиск</button>
          {kind === 'participant' ? <button className="a-btn a-btn--dark" type="button" onClick={() => onAnalyzeParticipant?.(person)}><Sparkles size={16} /> Профиль участника</button> : <button className="a-btn a-btn--dark" type="button" onClick={() => onAnalyzeChat?.(chat.index)} disabled={Boolean(busyChat)}>{busyChat === chat.index ? <span className="a-spinner" /> : <Users size={16} />} Профиль чата</button>}
          {riskProfile ? <button className="a-btn a-btn--ghost" type="button" onClick={onOpenReport}>Отчёт</button> : null}
        </div>
      </header>

      {highlightedSource ? (
        <div className="source-banner" role="status">
          <MessageCircle size={18} />
          <div><b>{sourceTitle(highlightedSource)}</b><small>{sourceDetail(highlightedSource)}</small></div>
          <button className="a-icon-btn" type="button" onClick={onSourceClear} aria-label="Закрыть источник"><X size={16} /></button>
        </div>
      ) : null}

      <div className="content-layout">
        <aside className="content-insights" aria-label="Сводка по материалу">
          <InsightCard icon={Tag} title="Темы и категории">
            {topicNames.length ? <div className="content-tags">{topicNames.slice(0, 12).map((name, index) => <span key={`${name}-${index}`}>{name}</span>)}</div> : <p className="content-muted">Постройте профиль, чтобы увидеть темы этого материала.</p>}
          </InsightCard>

          <InsightCard icon={BarChart3} title="Тональность">
            {riskProfile ? <ToneBars sentiment={riskProfile.nlpAnalysis?.sentiment || riskProfile.nlpAnalysis?.tonality} /> : <p className="content-muted">Тональность появится после анализа профиля.</p>}
          </InsightCard>

          {discoveryEnabled ? (
            <InsightCard icon={ShieldAlert} title="Риск: сообщения-кандидаты">
              {riskProfile && discoveryAvailable ? (
                discoveryHits.length ? (
                  <>
                    <div className="content-risks">
                      {discoveryHits.slice(0, discoveryLimit).map((item) => (
                        <button
                          type="button"
                          key={item.id}
                          onClick={() => onOpenContent?.({
                            kind: 'conversation',
                            chatIndex: item.chatIndex ?? chatIndex,
                            messageId: item.messageId,
                            messageIndex: item.messageIndex,
                          })}
                        >
                          <span>{item.name}</span>
                          <small>рейтинг {Number(item.relevanceScore || 0).toFixed(2)} · каналов {item.agreement}</small>
                        </button>
                      ))}
                    </div>
                    {discoveryHits.length > discoveryLimit ? (
                      <button
                        className="a-btn a-btn--ghost content-more"
                        type="button"
                        onClick={() => setDiscoveryLimit((value) => value + 50)}
                      >
                        Показать ещё
                      </button>
                    ) : null}
                    <small>
                      Найдено {discoveryHits.length}. Это релевантные сообщения для проверки,
                      а не вердикт об авторе.{kind !== 'participant' ? ' Категории чата агрегированы.' : ''}
                    </small>
                  </>
                ) : <p className="content-muted">High-recall поиск не нашёл сообщений-кандидатов.</p>
              ) : riskProfile ? (
                <><p className="content-risk-note">{discoveryStatus === 'error' ? 'Поиск сообщений-кандидатов не завершился.' : 'Поиск сообщений-кандидатов отключён.'}</p><small>{riskProfile.riskDiscovery?.note || 'Пустой список здесь не означает отсутствие риска.'}</small></>
              ) : (
                <><p className="content-risk-note">Проверка ещё не выполнялась.</p><small>Постройте профиль заново, чтобы найти сообщения по категориям риска.</small></>
              )}
              {riskProfile && !riskUnavailable && riskItems.length ? (
                <><small>Дополнительный каскад подтвердил категории:</small><div className="content-risks">{riskItems.map((item) => <button type="button" key={item.category} onClick={onOpenReport}><span>{item.name}</span><small>{Math.round(Number(item.confidence || 0) * 100)}%</small></button>)}</div></>
              ) : null}
            </InsightCard>
          ) : (
            <InsightCard icon={ShieldAlert} title="Категории риска">
              {riskProfile && !riskUnavailable ? (
                riskItems.length ? <><div className="content-risks">{riskItems.map((item) => <button type="button" key={item.category} onClick={onOpenReport}><span>{item.name}</span><small>{Math.round(Number(item.confidence || 0) * 100)}%</small></button>)}</div>{kind !== 'participant' ? <small>Совпадения в сообщениях чата, а не вердикт об одном участнике.</small> : null}</> : <p className="content-muted">Подтверждённых категорий риска не выявлено.</p>
              ) : riskProfile ? (
                <><p className="content-risk-note">{riskStatus === 'error' ? 'Проверка категорий риска не завершилась.' : 'Проверка категорий риска отключена.'}</p><small>{riskProfile.meta?.riskNote || 'Пустой список здесь не означает отсутствие риска.'}</small></>
              ) : (
                <><p className="content-risk-note">Проверка ещё не выполнялась.</p><small>Постройте профиль заново, чтобы проверить сообщения на категории риска.</small></>
              )}
            </InsightCard>
          )}

          {riskProfile?.activity ? (
            <InsightCard icon={CalendarDays} title="Активность">
              <dl className="content-facts"><div><dt>Окно</dt><dd>{riskProfile.activity.activeWindow || '—'}</dd></div><div><dt>Пиковые часы</dt><dd>{(riskProfile.activity.peakHours || []).join(', ') || '—'}</dd></div><div><dt>Пиковые дни</dt><dd>{(riskProfile.activity.peakWeekdays || []).join(', ') || '—'}</dd></div></dl>
            </InsightCard>
          ) : null}

          {kind !== 'participant' && people.length ? (
            <InsightCard icon={Users} title="Участники">
              <div className="content-people">{people.slice(0, 8).map((item) => <button type="button" key={item.id} onClick={() => onOpenContent?.({ kind: 'participant', chatIndex, personId: item.id })}><span>{item.name.charAt(0).toUpperCase()}</span><b>{item.name}</b><small>{item.count}</small></button>)}</div>
            </InsightCard>
          ) : null}

          {kind === 'media' && messages[0] ? (
            <InsightCard icon={Hash} title="Источник">
              <dl className="content-facts"><div><dt>Автор</dt><dd>{messages[0].from || 'Без автора'}</dd></div><div><dt>Дата</dt><dd>{String(messages[0].date || '').replace('T', ' ').slice(0, 19) || '—'}</dd></div><div><dt>Сообщение</dt><dd>№{messages[0].messageId ?? messages[0].messageIndex + 1}</dd></div></dl>
            </InsightCard>
          ) : null}

          {kind === 'resource' && resource ? (
            <InsightCard icon={Link2} title="О ресурсе">
              <dl className="content-facts"><div><dt>Тип</dt><dd>{resource.kindLabel || resource.kind || 'other'}</dd></div><div><dt>Тема</dt><dd>{resource.topic || '—'}</dd></div><div><dt>Упоминания</dt><dd>{resource.count || 0}</dd></div>{resource.restricted ? <div><dt>Список РБ</dt><dd>совпадение</dd></div> : null}</dl>
            </InsightCard>
          ) : null}
        </aside>

        <div className="content-material" role="region" aria-label="Содержимое материала">
          {kind === 'media' && messages[0] ? (
            <article className="content-media-detail">
              <Attachment message={messages[0]} urlFor={urlFor} onOpenContent={onOpenContent} chatIndex={chat.index} large />
              {messages[0].text ? <p>{extractText(messages[0].text)}</p> : null}
            </article>
          ) : kind === 'resource' && resource ? (
            <article className="content-resource-detail">
              <Link2 size={30} /><h2>{resource.name || resource.host}</h2>
              {resource.url ? <a href={resource.url} target="_blank" rel="noreferrer">Открыть ресурс <ExternalLink size={16} /></a> : <p className="content-muted">Прямая ссылка не сохранена в профиле.</p>}
              <p>{resource.topic ? `Тема: ${resource.topic}` : 'Тема не определена.'}</p>
              <ResourcePreview resource={resource} />
              <small>Предпросмотр загружает только метаданные. Содержимое страницы не анализируется.</small>
            </article>
          ) : (
            <>
              {start > 0 ? <button className="a-btn a-btn--ghost content-more" type="button" onClick={() => setVisibleWindow({ rawChat, key: contentKey, limit: visibleLimit + 300 })}>Показать предыдущие сообщения</button> : null}
              {end < messages.length ? <button className="a-btn a-btn--ghost content-more" type="button" onClick={() => setVisibleWindow({ rawChat, key: contentKey, limit: visibleLimit + 300 })}>Показать следующие сообщения</button> : null}
              <Thread chat={chat} messages={visibleMessages} urlFor={urlFor} sourceTarget={target} onOpenContent={onOpenContent} linkPreviews={messageLinkPreviews} previewUrls={previewUrls} />
            </>
          )}
        </div>
      </div>
    </section>
  );
}
