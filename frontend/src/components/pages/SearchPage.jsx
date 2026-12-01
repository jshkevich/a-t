import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  CalendarDays,
  CircleUserRound,
  ContactRound,
  FileText,
  Hash,
  Image as ImageIcon,
  Link2,
  Mail,
  MapPin,
  MessageCircle,
  MessageSquareText,
  Mic,
  Phone,
  Search,
  Sparkles,
  Sticker,
  Users,
  Video,
  X,
} from 'lucide-react';
import ChatSearch from '../ChatSearch.jsx';
import MediaDocumentPreview from '../MediaDocumentPreview.jsx';
import { telegramDeleteMediaIndex, telegramLinkPreview, telegramMediaIndex } from '../../api/analyzeClient.js';
import { SEARCH_MODES } from '../../utils/searchModes.js';
import { findMediaFile } from '../../utils/mediaFiles.js';
import { buildMediaUpload } from '../../utils/mediaManifest.js';
import { pluralRu } from '../../utils/format.js';
import { buildWorkspaceBoard, filterWorkspaceBoard } from '../../utils/searchWorkspace.js';
import { collectSearchData } from '../../utils/searchData.js';
import { collectSearchLinks, splitSearchChats } from '../../utils/searchViews.js';

const EMPTY_MEDIA = new Map();
const SEARCH_VIEWS = [
  { id: 'conversations', label: 'Переписки', icon: MessageSquareText },
  { id: 'users', label: 'Пользователи', icon: CircleUserRound },
  { id: 'media', label: 'Медиа', icon: ImageIcon },
  { id: 'links', label: 'Ссылки', icon: Link2 },
  { id: 'data', label: 'Данные', icon: ContactRound },
  { id: 'groups', label: 'Группы', icon: Users },
  { id: 'chats', label: 'Чаты', icon: MessageCircle },
];
const VIEW_FILTERS = {
  conversations: 'days',
  users: 'people',
  media: 'media',
  groups: 'chats',
  chats: 'chats',
};
const VIEW_PLACEHOLDERS = {
  conversations: 'Слово, фраза, /from:Иван, type:видео…',
  users: 'Имя или ID пользователя…',
  media: 'Что изображено, слышно, имя файла или цвет…',
  links: 'Домен, ссылка или слово рядом…',
  data: 'Телефон, email, адрес или контакт…',
  groups: 'Название группы или канала…',
  chats: 'Название личного чата…',
};
const KIND_LABELS = { photo: 'Фото', video: 'Видео', voice: 'Голос', audio: 'Аудио', sticker: 'Стикер', file: 'Файл' };
const IMAGE_EXTENSIONS = /\.(avif|bmp|gif|heic|heif|jpe?g|png|webp)$/i;

function typeLabel(type) {
  const value = String(type || '').toLowerCase();
  if (value.includes('channel')) return 'Канал';
  if (value.includes('group') || value.includes('super')) return 'Группа';
  if (value.includes('personal') || value.includes('private')) return 'Личный чат';
  return 'Чат';
}

function initials(name) {
  return String(name || '?').trim().charAt(0).toUpperCase();
}

function shortText(value, limit = 150) {
  const text = String(value || '').replace(/\s+/g, ' ').trim();
  return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
}

function KindIcon({ kind, size = 18 }) {
  if (kind === 'photo') return <ImageIcon size={size} />;
  if (kind === 'video') return <Video size={size} />;
  if (kind === 'voice') return <Mic size={size} />;
  if (kind === 'audio') return <FileText size={size} />;
  if (kind === 'sticker') return <Sticker size={size} />;
  return <FileText size={size} />;
}

function ChatCard({ chat, index, activeChatIndex, analyzedScope, selectedChatIndex, busyChat, busyUser, onOpen }) {
  const count = chat.textMessageCount ?? chat.messageCount ?? 0;
  return (
    <button
      key={`chat-${chat.index}`}
      type="button"
      className={`board-card board-card--chat tone-${index % 3}${chat.index === activeChatIndex ? ' selected' : ''}`}
      data-chat-index={chat.index}
      onClick={() => onOpen({ kind: 'conversation', chatIndex: chat.index })}
      disabled={Boolean(busyChat) || Boolean(busyUser)}
    >
      <span className="board-card__icon">{typeLabel(chat.type) === 'Канал' ? <Hash size={21} /> : typeLabel(chat.type) === 'Группа' ? <Users size={21} /> : <MessageCircle size={21} />}</span>
      <span className="board-card__type">{typeLabel(chat.type)}</span>
      <b>{chat.name}</b>
      <span className="board-card__preview">{chat.latest.length ? chat.latest.map((item) => item.text).join(' · ') : 'Текстовых сообщений нет'}</span>
      <span className="board-card__foot">
        <small>{count} {pluralRu(count, ['сообщение', 'сообщения', 'сообщений'])}</small>
        <small>{analyzedScope === 'chat' && chat.index === selectedChatIndex ? 'Профиль чата готов' : chat.mediaCount ? `${chat.mediaCount} медиа` : 'Открыть чат'}</small>
        <ArrowRight size={15} />
      </span>
    </button>
  );
}

function PersonCard({ person, activeChatIndex, selectedUserId, selectedChatIndex, busyUser, onOpen }) {
  const busy = busyUser && String(busyUser.id) === String(person.id) && person.chatIndex === busyUser.chatIndex;
  const selected = String(person.id) === String(selectedUserId) && person.chatIndex === selectedChatIndex;
  return (
    <button
      key={`person-${person.chatIndex}-${person.id}`}
      type="button"
      className={`board-card board-card--person${selected ? ' selected' : ''}${busy ? ' busy' : ''}`}
      onClick={() => onOpen({ kind: 'participant', chatIndex: person.chatIndex, personId: person.id, name: person.name })}
      disabled={Boolean(busyUser)}
      aria-busy={Boolean(busy)}
    >
      <span className="person-card__avatar">{initials(person.name)}</span>
      <span className="board-card__type">Участник</span>
      <b>{person.name}</b>
      <span className="board-card__preview">{busy ? 'Проверяем сохранённый профиль…' : `${person.chatName ? `${person.chatName} · ` : ''}${person.messageCount ?? 0} ${pluralRu(person.messageCount ?? 0, ['сообщение', 'сообщения', 'сообщений'])} · профиль по собственной речи`}</span>
      <span className="board-card__foot"><small>{selected ? 'Профиль готов' : person.chatIndex === activeChatIndex ? 'Открыть участника' : 'Открыть чат и участника'}</small>{busy ? <span className="a-spinner" /> : <ArrowRight size={15} />}</span>
    </button>
  );
}

function DayCard({ day, urlFor, onOpen }) {
  return (
    <article key={`day-${day.id}`} className="board-card board-card--day">
      <button
        className="board-card__open"
        type="button"
        aria-label={`Открыть день ${day.title}${day.chatName ? `, ${day.chatName}` : ''}`}
        onClick={() => onOpen({ kind: 'day', chatIndex: day.chatIndex, date: day.date })}
      />
      <header>
        <CalendarDays size={18} />
        <span className="board-card__day-title"><b>{day.title}</b><small>{day.weekday}{day.chatName ? ` · ${day.chatName}` : ''}</small></span>
        <em>{day.messages.length}</em>
        <span className="board-card__open-label">Открыть день <ArrowRight size={13} /></span>
      </header>
      <div className="day-previews">{day.previews.map((item, index) => <p key={index}><b>{item.author}</b>{shortText(item.text, 120)}</p>)}</div>
      {day.media.length ? (
        <div className="day-media">
          {day.media.slice(0, 3).map((item) => {
            const url = urlFor(item.path, item.chatIndex);
            return url ? (
              <span key={item.messageIndex}>
                {item.kind === 'video'
                  ? <video src={url} muted playsInline preload="metadata" aria-label={item.caption || 'Видео'} />
                  : item.kind === 'voice' || item.kind === 'audio'
                    ? <Mic size={18} />
                    : IMAGE_EXTENSIONS.test(item.fileName || item.path || '') || item.kind === 'photo' || item.kind === 'sticker'
                      ? <img src={url} alt={item.caption || 'Медиа'} loading="lazy" />
                      : <FileText size={18} />}
              </span>
            ) : <span key={item.messageIndex}><KindIcon kind={item.kind} /></span>;
          })}
          {day.media.length > 3 ? <small>+{day.media.length - 3}</small> : null}
        </div>
      ) : null}
    </article>
  );
}

function MediaCard({ item, mediaFiles, urlFor, onOpen }) {
  const url = urlFor(item.path, item.chatIndex);
  const file = findMediaFile(mediaFiles, item.path, item.sourcePath);
  const name = item.fileName || item.path || KIND_LABELS[item.kind];
  const isImage = IMAGE_EXTENSIONS.test(name) || item.kind === 'photo' || item.kind === 'sticker';
  const isVideo = item.kind === 'video';
  const isAudio = item.kind === 'voice' || item.kind === 'audio';
  return (
    <article key={`media-${item.chatIndex}-${item.messageIndex}-${item.path}`} className="board-card board-card--media">
      <button
        className="board-card__open"
        type="button"
        aria-label={`Открыть ${KIND_LABELS[item.kind] || 'медиа'} ${name}`}
        onClick={() => onOpen({ kind: 'media', chatIndex: item.chatIndex, messageId: item.messageId, messageIndex: item.messageIndex })}
      />
      {url && isVideo ? <video src={url} muted playsInline preload="metadata" aria-label={item.caption || name} /> : null}
      {url && isImage ? <img src={url} alt={item.caption || 'Медиа из переписки'} loading="lazy" /> : null}
      {url && isAudio ? <span className="board-card__media-placeholder"><Mic size={30} /><small>{name}</small></span> : null}
      {url && !isVideo && !isImage && !isAudio ? <MediaDocumentPreview url={url} file={file} name={name} /> : null}
      {!url || !file ? <span className="board-card__media-placeholder"><KindIcon kind={item.kind} size={30} /><small>{shortText(name, 60)}</small></span> : null}
      <span className="board-card__media-copy"><small>{item.chatName ? `${item.chatName} · ` : ''}{item.author || 'Без автора'}{item.date ? ` · ${item.date.slice(0, 10)}` : ''}</small><b>{shortText(item.caption || name, 100)}</b></span>
    </article>
  );
}

function LinkCard({ link, onOpen, onVisible, preview = null, previewEnabled = false }) {
  const label = String(link.url || '').replace(/^https?:\/\//, '');
  const title = preview?.title || label;
  const description = preview?.description || link.context || 'Ссылка без текста рядом';
  const loading = previewEnabled && !preview;
  const cardRef = useRef(null);

  useEffect(() => {
    if (!onVisible || !cardRef.current) return undefined;
    if (typeof IntersectionObserver === 'undefined') {
      onVisible(link.url);
      return undefined;
    }
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        onVisible(link.url);
        observer.disconnect();
      }
    }, { rootMargin: '240px' });
    observer.observe(cardRef.current);
    return () => observer.disconnect();
  }, [link.url, onVisible]);

  return (
    <article ref={cardRef} className="board-card board-card--link">
      <button
        className="board-card__open"
        type="button"
        aria-label={`Открыть источник ссылки ${label}`}
        onClick={() => onOpen({ kind: 'conversation', chatIndex: link.chatIndex, messageId: link.messageId, messageIndex: link.messageIndex })}
      />
      {preview?.imageDataUrl ? (
        <img className="board-card__link-image" src={preview.imageDataUrl} alt="" loading="lazy" referrerPolicy="no-referrer" />
      ) : loading ? (
        <div className="board-card__link-skeleton" aria-hidden="true" />
      ) : (
        <span className="board-card__icon"><Link2 size={21} /></span>
      )}
      <span className="board-card__type">{preview?.siteName || link.host}</span>
      <b>{shortText(title, 110)}</b>
      <span className="board-card__preview">{shortText(description, 180)}</span>
      <span className="board-card__foot"><small>{link.author || 'Без автора'}{link.date ? ` · ${link.date.slice(0, 10)}` : ''}</small><small>{link.count} {pluralRu(link.count, ['упоминание', 'упоминания', 'упоминаний'])}</small></span>
      <a className="board-card__external" href={link.url} target="_blank" rel="noreferrer">Открыть ссылку <ArrowRight size={14} /></a>
    </article>
  );
}

function DataIcon({ kind, size = 21 }) {
  if (kind === 'phone') return <Phone size={size} />;
  if (kind === 'email') return <Mail size={size} />;
  if (kind === 'address') return <MapPin size={size} />;
  return <MessageCircle size={size} />;
}

function DataCard({ item, onOpen }) {
  const author = item.authors?.length > 1 ? `${item.author} и др.` : item.author;
  return (
    <button
      type="button"
      className="board-card board-card--data"
      onClick={() => onOpen({ kind: 'conversation', chatIndex: item.chatIndex, messageId: item.messageId, messageIndex: item.messageIndex })}
      aria-label={`Открыть источник: ${item.label} ${item.value}`}
    >
      <span className="board-card__icon"><DataIcon kind={item.kind} /></span>
      <span className="board-card__type">{item.label}</span>
      <b title={item.value}>{item.value}</b>
      <span className="board-card__preview">{shortText(item.context, 180)}</span>
      <span className="board-card__foot">
        <small>{author || 'Без автора'}{item.chatName ? ` · ${item.chatName}` : ''}{item.date ? ` · ${item.date.slice(0, 10)}` : ''}</small>
        <small>{item.count} {pluralRu(item.count, ['упоминание', 'упоминания', 'упоминаний'])}</small>
        <ArrowRight size={15} />
      </span>
    </button>
  );
}

export default function SearchPage({
  participants = [],
  chats = [],
  activeChatIndex = null,
  rawChat = null,
  selectedUserId = null,
  selectedChatIndex = null,
  analyzedScope = 'user',
  computeMode = 'auto',
  onChatSelect,
  onOpenContent = null,
  onSelect,
  onImport,
  busyUser = null,
  busyChat = null,
  mediaFiles = EMPTY_MEDIA,
}) {
  const [query, setQuery] = useState('');
  const [searchMode, setSearchMode] = useState('auto');
  const [view, setView] = useState('conversations');
  const [boardScope, setBoardScope] = useState('all');
  const [limits, setLimits] = useState({ days: 60, media: 80 });
  const [mediaUrls, setMediaUrls] = useState(new Map());
  const [mediaSession, setMediaSession] = useState(null);
  const [mediaBusy, setMediaBusy] = useState(false);
  const [mediaError, setMediaError] = useState('');
  const [linkPreviews, setLinkPreviews] = useState({});
  const [visibleLinkUrls, setVisibleLinkUrls] = useState(() => new Set());
  const mediaSessionRef = useRef(null);
  const linkPreviewCacheRef = useRef(new Map());
  const mediaBusyRef = useRef(false);
  const mountedRef = useRef(true);
  const hasQuery = Boolean(query.trim());
  const messageView = view === 'conversations' || view === 'media';
  const uploadPlan = useMemo(
    () => buildMediaUpload(rawChat, activeChatIndex, mediaFiles),
    [rawChat, activeChatIndex, mediaFiles],
  );
  const uploadSignature = useMemo(
    () => JSON.stringify(uploadPlan.entries.map((entry) => [
      entry.sourcePath,
      entry.path,
      entry.kind,
      entry.messageId,
      Number(entry.file.size || 0),
      Number(entry.file.lastModified || 0),
    ])),
    [uploadPlan],
  );
  const activeMediaSession = mediaSession?.chatIndex === activeChatIndex && mediaSession?.signature === uploadSignature
    ? mediaSession
    : null;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      const sessionId = mediaSessionRef.current;
      if (sessionId) void telegramDeleteMediaIndex(sessionId).catch(() => {});
    };
  }, []);

  useEffect(() => {
    if (activeChatIndex === null) setBoardScope('all');
  }, [activeChatIndex]);

  const connectMedia = useCallback(async () => {
    if (!uploadPlan.entries.length || mediaBusyRef.current) return;
    mediaBusyRef.current = true;
    setMediaBusy(true);
    setMediaError('');
    try {
      const result = await telegramMediaIndex(uploadPlan.entries);
      if (!mountedRef.current) {
        void telegramDeleteMediaIndex(result.mediaSessionId).catch(() => {});
        return;
      }
      const previous = mediaSessionRef.current;
      mediaSessionRef.current = result.mediaSessionId;
      setMediaSession({
        id: result.mediaSessionId,
        chatIndex: activeChatIndex,
        signature: uploadSignature,
        files: result.files,
      });
      if (previous && previous !== result.mediaSessionId) {
        void telegramDeleteMediaIndex(previous).catch(() => {});
      }
    } catch (error) {
      if (mountedRef.current) setMediaError(error?.message || 'Не удалось подготовить медиа для поиска');
    } finally {
      mediaBusyRef.current = false;
      if (mountedRef.current) setMediaBusy(false);
    }
  }, [activeChatIndex, uploadPlan, uploadSignature]);

  const reconnectMedia = useCallback(() => {
    const previous = mediaSessionRef.current;
    mediaSessionRef.current = null;
    setMediaSession(null);
    if (previous) void telegramDeleteMediaIndex(previous).catch(() => {});
    // Переподключение запускает общий effect автоматически. Прямой вызов здесь
    // приводил бы к двум загрузкам подряд, когда mock/сеть отвечают быстро.
  }, []);

  useEffect(() => {
    if (!uploadPlan.entries.length || activeMediaSession || mediaBusyRef.current) return;
    void connectMedia();
  }, [activeMediaSession, connectMedia, uploadPlan.entries.length, uploadSignature]);

  const board = useMemo(
    () => buildWorkspaceBoard(rawChat, chats, participants, activeChatIndex, boardScope === 'all'),
    [rawChat, chats, participants, activeChatIndex, boardScope],
  );
  const scopedBoard = useMemo(() => ({
    ...board,
    chats: boardScope === 'active' && activeChatIndex !== null
      ? board.chats.filter((chat) => chat.index === activeChatIndex)
      : board.chats,
  }), [board, boardScope, activeChatIndex]);
  const matchedBoard = useMemo(
    () => filterWorkspaceBoard(scopedBoard, query, 'all'),
    [scopedBoard, query],
  );
  const filtered = useMemo(() => {
    const key = VIEW_FILTERS[view];
    if (!key || key === 'all') return matchedBoard;
    return {
      chats: key === 'chats' ? matchedBoard.chats : [],
      people: key === 'people' ? matchedBoard.people : [],
      days: key === 'days' ? matchedBoard.days : [],
      media: key === 'media' ? matchedBoard.media : [],
    };
  }, [matchedBoard, view]);
  const searchLinks = useMemo(
    () => collectSearchLinks(rawChat, boardScope === 'active' ? activeChatIndex : null, query),
    [rawChat, boardScope, activeChatIndex, query],
  );
  const searchData = useMemo(
    () => collectSearchData(rawChat, boardScope === 'active' ? activeChatIndex : null, query),
    [rawChat, boardScope, activeChatIndex, query],
  );
  const markLinkVisible = useCallback((url) => {
    setVisibleLinkUrls((previous) => {
      if (previous.has(url)) return previous;
      const next = new Set(previous);
      next.add(url);
      return next;
    });
  }, []);

  useEffect(() => {
    if (view !== 'links') return undefined;
    let cancelled = false;
    const cards = searchLinks.filter((link) => visibleLinkUrls.has(link.url));
    const cached = {};
    const pending = [];
    cards.forEach((link) => {
      if (linkPreviewCacheRef.current.has(link.url)) {
        cached[link.url] = linkPreviewCacheRef.current.get(link.url);
      } else {
        pending.push(link);
      }
    });
    if (Object.keys(cached).length) setLinkPreviews((previous) => ({ ...previous, ...cached }));

    let cursor = 0;
    const worker = async () => {
      while (!cancelled) {
        const link = pending[cursor];
        cursor += 1;
        if (!link) return;
        try {
          const preview = await telegramLinkPreview(link.url);
          linkPreviewCacheRef.current.set(link.url, preview);
          if (!cancelled) setLinkPreviews((previous) => ({ ...previous, [link.url]: preview }));
        } catch (error) {
          const fallback = { status: 'error', note: error?.message || 'Предпросмотр недоступен' };
          linkPreviewCacheRef.current.set(link.url, fallback);
          if (!cancelled) setLinkPreviews((previous) => ({ ...previous, [link.url]: fallback }));
        }
      }
    };
    void Promise.all(Array.from({ length: Math.min(4, pending.length) }, worker));
    return () => { cancelled = true; };
  }, [searchLinks, view, visibleLinkUrls]);

  const matchedChatGroups = useMemo(() => splitSearchChats(matchedBoard.chats), [matchedBoard.chats]);
  const chatGroups = useMemo(() => splitSearchChats(filtered.chats), [filtered.chats]);
  const displayChats = view === 'groups' ? chatGroups.groups : chatGroups.chats;
  const activeChat = board.chats.find((chat) => chat.index === activeChatIndex) || null;
  const activeView = SEARCH_VIEWS.find((item) => item.id === view) || SEARCH_VIEWS[0];
  const viewCounts = {
    conversations: hasQuery && activeChatIndex !== null ? null : matchedBoard.days.length,
    users: matchedBoard.people.length,
    media: hasQuery && activeChatIndex !== null ? null : matchedBoard.media.length,
    links: searchLinks.length,
    data: searchData.length,
    groups: matchedChatGroups.groups.length,
    chats: matchedChatGroups.chats.length,
  };
  const localTotal = view === 'conversations'
    ? filtered.days.length
    : view === 'users'
      ? filtered.people.length
      : view === 'media'
        ? filtered.media.length
        : view === 'links'
          ? searchLinks.length
          : view === 'data'
            ? searchData.length
            : displayChats.length;

  useEffect(() => {
    const frame = window.requestAnimationFrame(() => setLimits({ days: 60, media: 80 }));
    return () => window.cancelAnimationFrame(frame);
  }, [query, view, activeChatIndex, boardScope]);

  useEffect(() => {
    const entries = new Map([
      ...board.media.map((item) => [`${item.chatIndex}:${item.path}`, item]),
      ...board.days.flatMap((day) => day.media.map((item) => [`${item.chatIndex}:${item.path}`, item])),
    ]);
    const byFile = new Map();
    const next = new Map();
    entries.forEach((item, key) => {
      const file = findMediaFile(mediaFiles, item.path, item.sourcePath);
      if (!file) return;
      if (!byFile.has(file)) byFile.set(file, URL.createObjectURL(file));
      next.set(key, byFile.get(file));
    });
    const frame = window.requestAnimationFrame(() => setMediaUrls(next));
    return () => {
      window.cancelAnimationFrame(frame);
      byFile.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [board, mediaFiles]);

  const urlFor = useCallback((path, chatIndex) => mediaUrls.get(`${chatIndex}:${path}`) || '', [mediaUrls]);
  const mediaFileFor = useCallback((path, chatIndex) => {
    const item = board.media.find((entry) => entry.chatIndex === chatIndex && entry.path === path);
    return item ? findMediaFile(mediaFiles, item.path, item.sourcePath) : null;
  }, [board.media, mediaFiles]);
  const openChat = useCallback((target) => {
    if (onOpenContent) onOpenContent(target);
    else onChatSelect?.(target.chatIndex);
  }, [onOpenContent, onChatSelect]);
  const openPerson = useCallback((target) => {
    if (onOpenContent) onOpenContent(target);
    else onSelect?.(target.personId, target.name, target.chatIndex);
  }, [onOpenContent, onSelect]);
  const visibleDays = filtered.days.slice(0, limits.days);
  const visibleMedia = filtered.media.slice(0, limits.media);
  const showLocalBoard = view === 'conversations'
    ? !hasQuery
    : view === 'media'
      ? !hasQuery || activeChatIndex === null
      : true;

  if (!rawChat) {
    return (
      <section className="a-page search-page">
        <div className="a-empty">
          <span className="a-empty__icon"><Search size={26} /></span>
          <h1>Сначала добавим источники</h1>
          <p>После импорта здесь появятся чаты, группы, люди, дни переписки и файлы.</p>
          <button className="a-btn a-btn--dark" type="button" onClick={onImport}>Перейти к импорту <ArrowRight size={17} /></button>
        </div>
      </section>
    );
  }

  return (
    <section className="a-page search-page">
      <header className="a-page-head search-page__head">
        <div className="a-eyebrow"><Sparkles size={14} /> Поиск по экспорту</div>
        <h1>Найдите <em>нужное.</em></h1>
        <p>Одно поле и семь разделов: переписки, пользователи, медиа, ссылки, данные, группы и чаты. Смысловой поиск, цвет и вложения объединены в одну выдачу; выбранные фото, видео и аудио автоматически подключаются к временной поисковой сессии.</p>
      </header>

      <label className="board-search">
        <Search size={22} />
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder={VIEW_PLACEHOLDERS[view]}
          aria-label="Поиск по экспорту"
        />
        {query ? <button type="button" onClick={() => setQuery('')} aria-label="Очистить поиск"><X size={18} /></button> : null}
      </label>

      <div className="search-viewbar" role="group" aria-label="Показывать в поиске">
        {SEARCH_VIEWS.map((item) => {
          const Icon = item.icon;
          const count = viewCounts[item.id];
          return (
            <button
              key={item.id}
              type="button"
              className={`search-view${view === item.id ? ' active' : ''}`}
              aria-pressed={view === item.id}
              onClick={() => setView(item.id)}
            >
              <Icon size={15} />
              {item.label}
              {count !== null ? <small>{count}</small> : null}
            </button>
          );
        })}
      </div>

      {messageView ? (
        <div className="search-modebar">
          <span>{activeChat ? `Поиск в чате «${activeChat.name}»` : 'Выберите чат для поиска по сообщениям'}</span>
          <div className="search-modebar__right">
            <div className="search-modes" role="group" aria-label="Режим поиска">
              {SEARCH_MODES.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={searchMode === item.id ? 'active' : ''}
                  aria-pressed={searchMode === item.id}
                  title={item.title}
                  onClick={() => setSearchMode(item.id)}
                >
                  {item.label}
                </button>
              ))}
            </div>
            {view === 'media' && uploadPlan.entries.length ? (
              <button
                className={`search-media-connect${activeMediaSession ? ' connected' : ''}`}
                type="button"
                onClick={connectMedia}
                disabled={mediaBusy}
                title="Медиа подключается автоматически; файлы удаляются с сервера по TTL"
              >
                {mediaBusy ? <span className="a-spinner" /> : <ImageIcon size={14} />}
                {mediaBusy
                  ? 'Подключаем медиа…'
                  : activeMediaSession
                    ? `Медиа: ${activeMediaSession.files}`
                    : mediaError
                      ? 'Повторить подключение'
                      : `Медиа: ${uploadPlan.entries.length}`}
              </button>
            ) : null}
          </div>
        </div>
      ) : null}
      {mediaError ? <div className="chat-search__error" role="alert">{mediaError}</div> : null}

      {(!messageView || !hasQuery) ? (
        <div className="board-toolbar">
          <span className="board-result-count">{localTotal} {pluralRu(localTotal, ['результат', 'результата', 'результатов'])} в «{activeView.label}»</span>
          <div className="board-toolbar__right">
            <div className="board-scope" role="group" aria-label="Область поиска">
              <button type="button" className={boardScope === 'all' ? 'active' : ''} onClick={() => setBoardScope('all')}>Весь экспорт</button>
              <button type="button" className={boardScope === 'active' ? 'active' : ''} onClick={() => setBoardScope('active')} disabled={activeChatIndex === null}>Текущий чат</button>
            </div>
          </div>
        </div>
      ) : null}

      {messageView ? (
        <div className="scope-strip" aria-label="Область анализа">
          {board.chats.map((chat) => {
            const active = chat.index === activeChatIndex;
            return (
              <button
                key={chat.index}
                type="button"
                className={`scope-chip${active ? ' active' : ''}`}
                onClick={() => onChatSelect?.(chat.index)}
                disabled={Boolean(busyChat)}
              >
                {typeLabel(chat.type) === 'Канал' ? <Hash size={15} /> : <MessageCircle size={15} />}
                <span>{chat.name}</span>
                <small>{typeLabel(chat.type)}</small>
                {busyChat === chat.index ? <span className="a-spinner" /> : null}
              </button>
            );
          })}
        </div>
      ) : null}

      {messageView && activeChatIndex === null ? (
        <div className="board-hint"><CircleUserRound size={17} /> {hasQuery ? 'Выберите чат выше — поиск выполняется внутри выбранного чата.' : 'Показаны дни всего экспорта. Выберите чат выше для поиска по сообщениям и медиа.'}</div>
      ) : null}

      {messageView && hasQuery && activeChatIndex !== null ? (
        <ChatSearch
          embedded
          chat={rawChat}
          chatIndex={activeChatIndex}
          computeMode={computeMode}
          mediaSessionId={activeMediaSession?.id || null}
          mediaUrlFor={urlFor}
          mediaFileFor={mediaFileFor}
          query={query}
          mode={searchMode}
          view={view}
          onOpenHit={(hit) => onOpenContent?.(hit.kind === 'text'
            ? { kind: 'conversation', chatIndex: hit.chatIndex ?? activeChatIndex, messageId: hit.messageId, messageIndex: hit.messageIndex }
            : { kind: 'media', chatIndex: hit.chatIndex ?? activeChatIndex, messageId: hit.messageId, messageIndex: hit.messageIndex })}
          onMediaExpired={reconnectMedia}
        />
      ) : null}

      {showLocalBoard ? (localTotal ? (
        <div className="search-board" id="workspace-board">
          {view === 'groups' || view === 'chats' ? displayChats.map((chat, index) => (
            <ChatCard
              key={`chat-${chat.index}`}
              chat={chat}
              index={index}
              activeChatIndex={activeChatIndex}
              analyzedScope={analyzedScope}
              selectedChatIndex={selectedChatIndex}
              busyChat={busyChat}
              busyUser={busyUser}
              onOpen={openChat}
            />
          )) : null}

          {view === 'users' ? filtered.people.map((person) => (
            <PersonCard
              key={`person-${person.chatIndex}-${person.id}`}
              person={person}
              activeChatIndex={activeChatIndex}
              selectedUserId={selectedUserId}
              selectedChatIndex={selectedChatIndex}
              busyUser={busyUser}
              onOpen={openPerson}
            />
          )) : null}

          {view === 'conversations' ? visibleDays.map((day) => (
            <DayCard key={`day-${day.id}`} day={day} urlFor={urlFor} onOpen={onOpenContent || (() => {})} />
          )) : null}

          {view === 'media' ? visibleMedia.map((item) => (
            <MediaCard key={`media-${item.chatIndex}-${item.messageIndex}-${item.path}`} item={item} mediaFiles={mediaFiles} urlFor={urlFor} onOpen={onOpenContent || (() => {})} />
          )) : null}

          {view === 'links' ? searchLinks.map((link) => (
            <LinkCard
              key={`${link.chatIndex}-${link.url}`}
              link={link}
              onOpen={onOpenContent || (() => {})}
              onVisible={markLinkVisible}
              preview={linkPreviews[link.url]}
              previewEnabled={visibleLinkUrls.has(link.url)}
            />
          )) : null}

          {view === 'data' ? searchData.map((item) => (
            <DataCard key={`${item.kind}-${item.key}`} item={item} onOpen={onOpenContent || (() => {})} />
          )) : null}
        </div>
      ) : (
        <div className="a-empty a-empty--small board-empty"><Search size={24} /><b>Ничего не нашли</b><span>Попробуйте другое имя, слово, дату или имя файла.</span></div>
      )) : null}

      {!hasQuery && ((view === 'conversations' && filtered.days.length > limits.days) || (view === 'media' && filtered.media.length > limits.media)) ? (
        <button className="a-btn a-btn--ghost board-more" type="button" onClick={() => setLimits((value) => ({ days: value.days + 60, media: value.media + 80 }))}>Показать ещё</button>
      ) : null}
    </section>
  );
}
