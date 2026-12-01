import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, vi } from 'vitest';
import ContentPage from './ContentPage.jsx';

vi.mock('mammoth', () => ({
  extractRawText: vi.fn(async () => ({ value: 'Текст внутри DOCX' })),
}));

const originalCreateObjectURL = URL.createObjectURL;
afterEach(() => {
  URL.createObjectURL = originalCreateObjectURL;
  vi.unstubAllGlobals();
});

const rawChat = {
  chats: { list: [{
    id: 1, name: 'Группа', type: 'supergroup',
    messages: [
      { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T19:10:00', text: 'первое' },
      { id: 2, type: 'service', action: 'pin_message', date: '2026-11-24T19:11:00' },
      { id: 3, type: 'message', from: 'Пётр', from_id: 'u2', date: '2026-11-24T19:12:00', text: 'точный источник' },
    ],
  }] },
};

it('renders analytics on the left and the conversation thread on the right', async () => {
  const { container } = render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      target={{ kind: 'conversation', chatIndex: 0, messageId: 3, messageIndex: 2 }}
    />,
  );
  expect(screen.getByRole('heading', { name: 'Группа' })).toBeInTheDocument();
  expect(container.querySelector('.content-insights')).toBeInTheDocument();
  expect(container.querySelector('.content-thread')).toBeInTheDocument();
  expect(screen.getByText('Проверка ещё не выполнялась.')).toBeInTheDocument();
  await waitFor(() => expect(container.querySelector('.content-message.is-source')).toHaveTextContent('точный источник'));
  expect(container.querySelector('.content-message.is-source')).toHaveAttribute('id', 'content-message-0-2');
  expect(container.querySelector('.source-banner')).not.toHaveTextContent('точный источник');
  expect(screen.getByText('Закрепляет сообщение')).toBeInTheDocument();
});

it('shows a Telegram-style link preview inside the conversation', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({
      status: 'ok',
      title: 'Пост в социальной сети',
      description: 'Текст поста',
      siteName: 'Example',
      imageDataUrl: 'data:image/jpeg;base64,dGVzdA==',
    }),
  }));
  const chat = { chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
    { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'https://example.org/post' },
  ] }] } };
  const { container } = render(<ContentPage rawChat={chat} activeChatIndex={0} target={{ kind: 'conversation', chatIndex: 0 }} />);

  expect(await screen.findByText('Пост в социальной сети')).toBeInTheDocument();
  expect(screen.getByText('Текст поста')).toBeInTheDocument();
  expect(container.querySelector('.message-link-preview img')).toHaveAttribute('src', 'data:image/jpeg;base64,dGVzdA==');
  expect(screen.getByRole('link', { name: /Пост в социальной сети/ })).toHaveAttribute('href', 'https://example.org/post');
});

it('renders sentiment counts as normalized percentages', () => {
  const { container } = render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      analyzedChatIndex={0}
      target={{ kind: 'conversation', chatIndex: 0 }}
      profileData={{
        meta: { scope: 'chat' },
        nlpAnalysis: { sentiment: { positive: 21, neutral: 123, negative: 6 } },
      }}
    />,
  );

  expect(container.querySelector('.content-tone')).toHaveTextContent('Позитив14%');
  expect(container.querySelector('.content-tone')).toHaveTextContent('Нейтрально82%');
  expect(container.querySelector('.content-tone')).toHaveTextContent('Негатив4%');
  expect(container.querySelector('.content-tone')).not.toHaveTextContent('123%');
});

it('does not invent zero percentages when sentiment has no classified messages', () => {
  const { container } = render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      analyzedChatIndex={0}
      target={{ kind: 'conversation', chatIndex: 0 }}
      profileData={{ meta: { scope: 'chat' }, nlpAnalysis: { sentiment: { positive: 0, neutral: 0, negative: 0 } } }}
    />,
  );
  expect(screen.getByText('Тональность не определена.')).toBeInTheDocument();
  expect(container.querySelector('.content-tone')).toBeNull();
});

it('shows chat risk categories among topic tags without attributing them to one person', () => {
  render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      analyzedChatIndex={0}
      target={{ kind: 'conversation', chatIndex: 0 }}
      profileData={{
        meta: { scope: 'chat' },
        topicsAndInterests: [{ name: 'работа' }],
        riskCategories: [{ category: 'drugs', name: 'Наркотики', confidence: 0.9 }],
      }}
    />,
  );
  expect(screen.getByText('Темы и категории')).toBeInTheDocument();
  expect(screen.getAllByText('Наркотики').length).toBeGreaterThanOrEqual(2);
  expect(screen.getByText('Совпадения в сообщениях чата, а не вердикт об одном участнике.')).toBeInTheDocument();
});

it('does not replace a mismatched message id with a stale ordinal', async () => {
  const { container } = render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      target={{ kind: 'conversation', chatIndex: 0, messageId: 999, messageIndex: 2 }}
    />,
  );
  expect(container.querySelector('.content-message.is-source')).toBeNull();
  expect(screen.queryByRole('status')).not.toBeInTheDocument();
});

it('keeps a bounded window around an old source instead of mounting the whole suffix', async () => {
  const messages = Array.from({ length: 650 }, (_, index) => ({
    id: index + 1, type: 'message', from: 'Иван', from_id: 'u1',
    date: '2026-11-24T19:10:00', text: `сообщение ${index + 1}`,
  }));
  const { container } = render(
    <ContentPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Большой чат', type: 'supergroup', messages }] } }}
      activeChatIndex={0}
      target={{ kind: 'conversation', chatIndex: 0, messageId: 500, messageIndex: 499 }}
    />,
  );
  expect(container.querySelectorAll('.content-message')).toHaveLength(300);
  await waitFor(() => expect(container.querySelector('.content-message.is-source')).toHaveTextContent('сообщение 500'));
  expect(screen.getByRole('button', { name: 'Показать предыдущие сообщения' })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Показать следующие сообщения' })).toBeInTheDocument();
});

it('distinguishes a disabled risk scan from a completed scan with no categories', () => {
  render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      analyzedChatIndex={0}
      target={{ kind: 'conversation', chatIndex: 0 }}
      profileData={{ meta: { scope: 'chat', riskStatus: 'disabled', riskNote: 'Проверка отключена настройкой.' }, riskCategories: [] }}
    />,
  );
  expect(screen.getByText('Проверка категорий риска отключена.')).toBeInTheDocument();
  expect(screen.queryByText(/Подтверждённых категорий риска не выявлено/)).not.toBeInTheDocument();
});

it('keeps a completed empty risk scan distinct from a disabled scan', () => {
  render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      analyzedChatIndex={0}
      target={{ kind: 'conversation', chatIndex: 0 }}
      profileData={{ meta: { scope: 'chat', riskStatus: 'completed' }, riskCategories: [] }}
    />,
  );
  expect(screen.getByText('Подтверждённых категорий риска не выявлено.')).toBeInTheDocument();
  expect(screen.queryByText(/Это не означает отсутствие риска/)).not.toBeInTheDocument();
});

it('shows high-recall candidates separately and opens the exact source message', () => {
  const onOpenContent = vi.fn();
  const hits = Array.from({ length: 13 }, (_, index) => ({
    id: `hit-${index}`,
    category: 'fraud',
    name: 'Мошенничество',
    messageIndex: index,
    messageId: index + 1,
    chatIndex: 0,
    relevanceScore: 0.9 - index / 100,
    agreement: 3,
  }));
  render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      analyzedChatIndex={0}
      target={{ kind: 'conversation', chatIndex: 0 }}
      onOpenContent={onOpenContent}
      profileData={{
        meta: { scope: 'chat', riskStatus: 'completed', riskMode: 'high-recall' },
        riskCategories: [],
        riskDiscovery: { status: 'completed', hits },
      }}
    />,
  );
  expect(screen.getByText('Риск: сообщения-кандидаты')).toBeInTheDocument();
  expect(screen.getByText(/Найдено 13/)).toBeInTheDocument();
  expect(screen.getAllByRole('button', { name: /Мошенничество/ })).toHaveLength(12);
  fireEvent.click(screen.getByRole('button', { name: 'Показать ещё' }));
  expect(screen.getAllByRole('button', { name: /Мошенничество/ })).toHaveLength(13);
  fireEvent.click(screen.getAllByRole('button', { name: /Мошенничество/ })[0]);
  expect(onOpenContent).toHaveBeenCalledWith({
    kind: 'conversation', chatIndex: 0, messageId: 1, messageIndex: 0,
  });
});


it('gives day regions unique names across years', () => {
  const messages = [
    { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2025-11-24T10:00:00', text: 'год назад' },
    { id: 2, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'сейчас' },
  ];
  render(<ContentPage rawChat={{ chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages }] } }} activeChatIndex={0} target={{ kind: 'conversation', chatIndex: 0 }} />);
  expect(screen.getByRole('region', { name: '24 ноября 2025' })).toBeInTheDocument();
  expect(screen.getByRole('region', { name: '24 ноября 2026' })).toBeInTheDocument();
});

it('plays a selected video directly on the media page', () => {
  URL.createObjectURL = vi.fn(() => 'blob:video');
  const chat = {
    chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
      { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: '', media_type: 'video_file', file: 'video_files/clip.mp4' },
    ] }] },
  };
  const { container } = render(
    <ContentPage
      rawChat={chat}
      activeChatIndex={0}
      mediaFiles={new Map([['video_files/clip.mp4', { name: 'clip.mp4', type: 'video/mp4' }]])}
      target={{ kind: 'media', chatIndex: 0, messageId: 1, messageIndex: 0 }}
    />,
  );
  expect(container.querySelector('.content-media-detail video[controls]')).toHaveAttribute('src', 'blob:video');
  expect(container.querySelector('.content-media-detail video')).toHaveAttribute('playsinline');
});

it('selects the attachment belonging to the opened chat when paths repeat', () => {
  URL.createObjectURL = vi.fn((file) => `blob:${file.webkitRelativePath}`);
  const chat = { chats: { list: [
    { id: 'a', name: 'Чат A', type: 'personal_chat', sourcePath: 'Export/Chats/A/message1.json', messages: [
      { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: '', media_type: 'video_file', file: 'video_files/clip.mp4' },
    ] },
    { id: 'b', name: 'Чат B', type: 'personal_chat', sourcePath: 'Export/Chats/B/message1.json', messages: [
      { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: '', media_type: 'video_file', file: 'video_files/clip.mp4' },
    ] },
  ] } };
  const { container } = render(
    <ContentPage
      rawChat={chat}
      activeChatIndex={1}
      mediaFiles={new Map([
        ['Export/Chats/A/video_files/clip.mp4', { name: 'clip.mp4', type: 'video/mp4', webkitRelativePath: 'Export/Chats/A/video_files/clip.mp4' }],
        ['Export/Chats/B/video_files/clip.mp4', { name: 'clip.mp4', type: 'video/mp4', webkitRelativePath: 'Export/Chats/B/video_files/clip.mp4' }],
      ])}
      target={{ kind: 'media', chatIndex: 1, messageId: 1, messageIndex: 0 }}
    />,
  );
  expect(container.querySelector('.content-media-detail video')).toHaveAttribute('src', 'blob:Export/Chats/B/video_files/clip.mp4');
});

it('renders PDF and text documents without forcing a download', async () => {
  URL.createObjectURL = vi.fn((file) => `blob:${file.name}`);
  const makeChat = (file) => ({ chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
    { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: '', media_type: 'document', file },
  ] }] } });
  const pdf = render(<ContentPage rawChat={makeChat('files/report.pdf')} activeChatIndex={0} mediaFiles={new Map([['files/report.pdf', { name: 'report.pdf', type: 'application/pdf' }]])} target={{ kind: 'media', chatIndex: 0, messageId: 1, messageIndex: 0 }} />);
  expect(pdf.container.querySelector('iframe')).toHaveAttribute('title', 'Предпросмотр PDF: report.pdf');
  pdf.unmount();

  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: true,
    blob: async () => ({ size: 12, slice() { return this; }, text: async () => 'Текст файла' }),
  }));
  const text = render(<ContentPage rawChat={makeChat('files/notes.txt')} activeChatIndex={0} mediaFiles={new Map([['files/notes.txt', { name: 'notes.txt', type: 'text/plain' }]])} target={{ kind: 'media', chatIndex: 0, messageId: 1, messageIndex: 0 }} />);
  expect(await screen.findByText('Текст файла')).toBeInTheDocument();
  expect(text.container.querySelector('.content-file-preview--text pre')).toHaveTextContent('Текст файла');
});

it('renders DOCX as text in the media viewer', async () => {
  URL.createObjectURL = vi.fn(() => 'blob:docx');
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: true,
    blob: async () => ({ size: 12, arrayBuffer: async () => new ArrayBuffer(0) }),
  }));
  const chat = { chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
    { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: '', media_type: 'document', file: 'files/notes.docx' },
  ] }] } };
  const { container } = render(<ContentPage rawChat={chat} activeChatIndex={0} mediaFiles={new Map([['files/notes.docx', { name: 'notes.docx', type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' }]])} target={{ kind: 'media', chatIndex: 0, messageId: 1, messageIndex: 0 }} />);
  expect(await screen.findByText('Текст внутри DOCX')).toBeInTheDocument();
  expect(container.querySelector('.content-file-preview--text pre')).toHaveTextContent('Текст внутри DOCX');
});

it('loads a safe metadata preview for a resource page', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ url: 'https://example.com/', title: 'Пример сайта', description: 'Описание страницы', siteName: 'Example', imageDataUrl: 'data:image/jpeg;base64,dGVzdA==', status: 'ok', note: '' }),
  }));
  render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      analyzedChatIndex={0}
      target={{ kind: 'resource', chatIndex: 0, resourceIndex: 0 }}
      profileData={{ links: { checked: false, resources: [{ name: 'Example', host: 'example.com', url: 'https://example.com/', kind: 'other' }] } }}
    />,
  );
  expect(await screen.findByRole('heading', { name: 'Пример сайта' })).toBeInTheDocument();
  expect(screen.getByText('Описание страницы')).toBeInTheDocument();
  expect(screen.getByRole('img', { name: 'Пример сайта' })).toHaveAttribute('src', 'data:image/jpeg;base64,dGVzdA==');
  expect(screen.queryByText('Список РБ')).not.toBeInTheDocument();
  expect(screen.getByText(/содержимое страницы не используется в профиле/i)).toBeInTheDocument();
});

it('shows the restricted list status only for a matched resource', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ url: 'https://example.com/', title: 'Пример сайта', status: 'unsupported', note: '' }),
  }));
  render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      analyzedChatIndex={0}
      target={{ kind: 'resource', chatIndex: 0, resourceIndex: 0 }}
      profileData={{ links: { restrictedCount: 1, resources: [{ name: 'Example', host: 'example.com', url: 'https://example.com/', kind: 'other', restricted: true }] } }}
    />,
  );
  expect(await screen.findByText('Список РБ')).toBeInTheDocument();
  expect(screen.getByText('совпадение')).toBeInTheDocument();
});

it('opens media as content with source metadata instead of a modal', () => {
  const { container } = render(
    <ContentPage
      rawChat={rawChat}
      activeChatIndex={0}
      target={{ kind: 'media', chatIndex: 0, messageId: 3, messageIndex: 2 }}
    />,
  );
  expect(container.querySelector('.content-media-detail')).toBeInTheDocument();
  expect(screen.getByText('Источник')).toBeInTheDocument();
  expect(screen.getAllByText('Пётр').length).toBeGreaterThan(0);
});
