import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, vi } from 'vitest';
import SearchPage from './SearchPage.jsx';

const originalCreateObjectURL = URL.createObjectURL;
beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ mediaSessionId: 'media-test', files: 1, bytes: 1, expiresInSeconds: 3600 }),
  }));
});
afterEach(() => {
  URL.createObjectURL = originalCreateObjectURL;
  vi.unstubAllGlobals();
});

it('uses one search field and never offers a separate profile question', async () => {
  const fetchMock = vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ hits: [{ kind: 'text', author: 'Иван', message: 'рыбалка', messageIndex: 0, sources: ['semantic'] }], total: 1, returned: 1, mode: 'semantic' }),
  });
  vi.stubGlobal('fetch', fetchMock);
  const onQuery = vi.fn();
  render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Группа', type: 'supergroup', messages: [
        { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T19:10:00', text: 'рыбалка' },
      ] }] } }}
      chats={[{ index: 0, name: 'Группа', type: 'supergroup', textMessageCount: 1 }]}
      participants={[{ id: 'u1', name: 'Иван', messageCount: 1 }]}
      activeChatIndex={0}
      profileData={{ username: 'Иван' }}
      onQuery={onQuery}
    />,
  );
  expect(screen.getAllByRole('textbox')).toHaveLength(1);
  expect(screen.queryByText('Спросить у профайла')).not.toBeInTheDocument();
  fireEvent.change(screen.getByRole('textbox', { name: 'Поиск по экспорту' }), { target: { value: 'рыбалка' } });
  fireEvent.click(screen.getByRole('button', { name: 'Смысл' }));
  await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
  const [url, options] = fetchMock.mock.calls[0];
  expect(url).toBe('/telegram/search');
  expect(JSON.parse(options.body)).toMatchObject({ query: 'рыбалка', mode: 'semantic', chatIndex: 0 });
  expect(onQuery).not.toHaveBeenCalled();
  expect(await screen.findByText('рыбалка')).toBeInTheDocument();
});

it('renders people, days and media cards for the active chat', () => {
  const rawChat = {
    chats: { list: [{
      id: 1, name: 'Группа', type: 'supergroup',
      messages: [
        { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T19:10:00', text: 'привет', photo: 'photos/one.jpg' },
      ],
    }] },
  };
  const { container } = render(<SearchPage rawChat={rawChat} chats={[{ index: 0, name: 'Группа', type: 'supergroup', textMessageCount: 1 }]} participants={[{ id: 'u1', name: 'Иван', messageCount: 1 }]} activeChatIndex={0} />);
  expect(screen.getByText('24 ноября')).toBeInTheDocument();
  expect(container.querySelector('.board-card--media')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: /^Пользователи/ }));
  expect(screen.getAllByText('Иван').length).toBeGreaterThan(0);
  expect(container.querySelector('.board-card--person')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: /^Медиа/ }));
  expect(container.querySelector('.board-card--media')).toBeInTheDocument();
});

it('opens a chat as a separate content page from its board card', () => {
  const onOpenContent = vi.fn();
  const { container } = render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Группа', type: 'supergroup', messages: [
        { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T19:10:00', text: 'привет' },
      ] }] } }}
      chats={[{ index: 0, name: 'Группа', type: 'supergroup', textMessageCount: 1 }]}
      participants={[{ id: 'u1', name: 'Иван', messageCount: 1 }]}
      activeChatIndex={0}
      onOpenContent={onOpenContent}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /^Группы/ }));
  expect(container.querySelector('.board-card--chat')).toHaveAttribute('data-chat-index', '0');
  fireEvent.click(container.querySelector('.board-card--chat'));
  expect(onOpenContent).toHaveBeenCalledWith({ kind: 'conversation', chatIndex: 0 });
  expect(screen.queryByRole('region', { name: 'Область профиля' })).not.toBeInTheDocument();
});

it('opens the whole day card on a separate content page without an inline thread', () => {
  const onOpenContent = vi.fn();
  const { container } = render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Группа', type: 'supergroup', messages: [
        { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T19:10:00', text: 'первое' },
        { id: 2, type: 'service', action: 'pin_message', date: '2026-11-24T19:11:00' },
        { id: 3, type: 'message', from: 'Пётр', from_id: 'u2', date: '2026-11-24T19:12:00', text: 'точный источник' },
      ] }] } }}
      chats={[{ index: 0, name: 'Группа', type: 'supergroup', textMessageCount: 2 }]}
      participants={[]}
      activeChatIndex={0}
      onOpenContent={onOpenContent}
    />,
  );
  expect(container.querySelector('.board-card--day details')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Открыть день 24 ноября, Группа' }));
  expect(onOpenContent).toHaveBeenCalledWith({ kind: 'day', chatIndex: 0, date: '2026-11-24' });
});

it('keeps duplicate media paths scoped to their source chat', async () => {
  URL.createObjectURL = vi.fn((file) => `blob:${file.webkitRelativePath}`);
  const rawChat = { chats: { list: [
    { id: 'a', name: 'Чат A', type: 'personal_chat', sourcePath: 'Export/Chats/A/message1.json', messages: [
      { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T19:10:00', text: '', media_type: 'video_file', file: 'video_files/clip.mp4' },
    ] },
    { id: 'b', name: 'Чат B', type: 'personal_chat', sourcePath: 'Export/Chats/B/message1.json', messages: [
      { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T19:10:00', text: '', media_type: 'video_file', file: 'video_files/clip.mp4' },
    ] },
  ] } };
  const { container } = render(
    <SearchPage
      rawChat={rawChat}
      chats={[{ index: 0, name: 'Чат A', type: 'personal_chat' }, { index: 1, name: 'Чат B', type: 'personal_chat' }]}
      participants={[]}
      activeChatIndex={0}
      mediaFiles={new Map([
        ['Export/Chats/A/video_files/clip.mp4', { name: 'clip.mp4', type: 'video/mp4', webkitRelativePath: 'Export/Chats/A/video_files/clip.mp4' }],
        ['Export/Chats/B/video_files/clip.mp4', { name: 'clip.mp4', type: 'video/mp4', webkitRelativePath: 'Export/Chats/B/video_files/clip.mp4' }],
      ])}
      onOpenContent={vi.fn()}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /^Медиа/ }));
  await waitFor(() => expect(container.querySelectorAll('.board-card--media video')).toHaveLength(2));
  expect(Array.from(container.querySelectorAll('.board-card--media video')).map((video) => video.getAttribute('src')).sort()).toEqual([
    'blob:Export/Chats/A/video_files/clip.mp4',
    'blob:Export/Chats/B/video_files/clip.mp4',
  ]);
});

it('shows text document content immediately on the media board', async () => {
  URL.createObjectURL = vi.fn((file) => `blob:${file.name}`);
  const notes = { name: 'notes.txt', size: 24, type: 'text/plain', text: async () => 'Первая строка\nВторая строка' };
  const { container } = render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
        { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: '', media_type: 'document', file: 'files/notes.txt' },
      ] }] } }}
      chats={[{ index: 0, name: 'Чат', type: 'personal_chat' }]}
      participants={[]}
      activeChatIndex={0}
      mediaFiles={new Map([['files/notes.txt', notes]])}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /^Медиа/ }));
  await waitFor(() => expect(container.querySelector('.board-document-preview--text pre')).toHaveTextContent('Первая строка'));
});

it('opens video and document cards as media content instead of a modal', async () => {
  URL.createObjectURL = vi.fn((file) => `blob:${file.name}`);
  const onOpenContent = vi.fn();
  const { container } = render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Группа', type: 'supergroup', messages: [
        { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T19:10:00', text: '', media_type: 'video_file', file: 'video_files/clip.mp4' },
        { id: 2, type: 'message', from: 'Пётр', from_id: 'u2', date: '2026-11-24T19:11:00', text: '', media_type: 'document', file: 'files/report.pdf' },
      ] }] } }}
      chats={[{ index: 0, name: 'Группа', type: 'supergroup', textMessageCount: 0 }]}
      participants={[]}
      activeChatIndex={0}
      mediaFiles={new Map([
        ['video_files/clip.mp4', { name: 'clip.mp4', type: 'video/mp4' }],
        ['files/report.pdf', { name: 'report.pdf', type: 'application/pdf' }],
      ])}
      onOpenContent={onOpenContent}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /^Медиа/ }));
  await waitFor(() => expect(container.querySelector('.board-card--media video')).toHaveAttribute('src', 'blob:clip.mp4'));
  expect(container.querySelector('.board-card--media img')).toBeNull();
  expect(container.querySelector('.board-document-preview--pdf')).toBeInTheDocument();
  fireEvent.click(container.querySelector('.board-card--media video').closest('article').querySelector('.board-card__open'));
  expect(onOpenContent).toHaveBeenCalledWith({ kind: 'media', chatIndex: 0, messageId: 1, messageIndex: 0 });
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
});

it('offers seven search views and separates groups from direct chats', () => {
  const rawChat = { chats: { list: [
    { id: 'a', name: 'Личный чат', type: 'personal_chat', messages: [
      { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'привет' },
    ] },
    { id: 'b', name: 'Рабочая группа', type: 'supergroup', messages: [
      { id: 2, type: 'message', from: 'Пётр', from_id: 'u2', date: '2026-11-24T11:00:00', text: 'встреча' },
    ] },
  ] } };
  const { container } = render(
    <SearchPage
      rawChat={rawChat}
      chats={[{ index: 0, name: 'Личный чат', type: 'personal_chat' }, { index: 1, name: 'Рабочая группа', type: 'supergroup' }]}
      participants={[]}
      activeChatIndex={0}
    />,
  );
  for (const name of ['Переписки', 'Пользователи', 'Медиа', 'Ссылки', 'Данные', 'Группы', 'Чаты']) {
    expect(screen.getByRole('button', { name: new RegExp(`^${name}`) })).toBeInTheDocument();
  }
  fireEvent.click(screen.getByRole('button', { name: /^Группы/ }));
  expect(screen.getByText('Рабочая группа')).toBeInTheDocument();
  expect(screen.queryByText('Личный чат')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: /^Чаты/ }));
  expect(screen.getAllByText('Личный чат').length).toBeGreaterThan(0);
  expect(container.querySelector('.board-card--chat')).toHaveTextContent('Личный чат');
});

it('searches contact data locally and opens the exact source message', () => {
  const onOpenContent = vi.fn();
  const rawChat = { chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
    { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'звони мне +375 (29) 123-45-67' },
    { id: 2, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:01:00', text: 'пиши на ivan@example.com' },
    { id: 3, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:02:00', text: 'живу на ул. Ленина, д. 5' },
    { id: 4, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:03:00', text: 'профиль https://instagram.com/ivan_petrov' },
  ] }] } };
  const { container } = render(
    <SearchPage
      rawChat={rawChat}
      chats={[{ index: 0, name: 'Чат', type: 'personal_chat' }]}
      participants={[]}
      activeChatIndex={0}
      onOpenContent={onOpenContent}
    />,
  );

  expect(screen.getByRole('button', { name: /^Данные\s*3/ })).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: /^Данные/ }));
  expect(container.querySelectorAll('.board-card--data')).toHaveLength(3);
  expect(screen.getByText('+375 (29) 123-45-67')).toBeInTheDocument();
  expect(screen.getByText('ivan@example.com')).toBeInTheDocument();
  expect(screen.queryByText(/instagram\.com/)).toBeNull();

  fireEvent.change(screen.getByRole('textbox', { name: 'Поиск по экспорту' }), { target: { value: 'Ленина' } });
  expect(container.querySelectorAll('.board-card--data')).toHaveLength(1);
  fireEvent.click(container.querySelector('.board-card--data'));
  expect(onOpenContent).toHaveBeenCalledWith({ kind: 'conversation', chatIndex: 0, messageId: 3, messageIndex: 2 });
});

it('loads Telegram-style previews directly on link cards', async () => {
  const fetchMock = vi.fn((url) => {
    if (String(url).includes('/telegram/link-preview')) {
      return Promise.resolve({
        ok: true,
        json: async () => ({
          status: 'ok',
          title: 'Заголовок страницы',
          description: 'Описание страницы',
          siteName: 'Example',
          imageDataUrl: 'data:image/jpeg;base64,dGVzdA==',
        }),
      });
    }
    return Promise.resolve({ ok: true, json: async () => ({}) });
  });
  vi.stubGlobal('fetch', fetchMock);
  const { container } = render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
        { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'Смотри https://example.com/page' },
      ] }] } }}
      chats={[{ index: 0, name: 'Чат', type: 'personal_chat' }]}
      participants={[]}
      activeChatIndex={0}
    />,
  );
  expect(fetchMock.mock.calls.some(([url]) => String(url).includes('/telegram/link-preview'))).toBe(false);
  fireEvent.click(screen.getByRole('button', { name: /^Ссылки/ }));

  expect(await screen.findByText('Заголовок страницы')).toBeInTheDocument();
  expect(screen.getByText('Описание страницы')).toBeInTheDocument();
  expect(container.querySelector('.board-card__link-image')).toHaveAttribute('src', 'data:image/jpeg;base64,dGVzdA==');
});

it('loads previews for link cards beyond the first twelve', async () => {
  const fetchMock = vi.fn((url, options) => {
    if (!String(url).includes('/telegram/link-preview')) return Promise.resolve({ ok: true, json: async () => ({}) });
    const target = JSON.parse(options.body).url;
    return Promise.resolve({
      ok: true,
      json: async () => ({ status: 'ok', title: `Preview ${target}`, siteName: 'Example' }),
    });
  });
  vi.stubGlobal('fetch', fetchMock);
  const messages = Array.from({ length: 14 }, (_, index) => ({
    id: index + 1,
    type: 'message',
    from: 'Иван',
    from_id: 'u1',
    date: `2026-11-24T10:${String(index).padStart(2, '0')}:00`,
    text: `https://example.com/${index + 1}`,
  }));
  render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages }] } }}
      chats={[{ index: 0, name: 'Чат', type: 'personal_chat' }]}
      participants={[]}
      activeChatIndex={0}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /^Ссылки/ }));

  expect(await screen.findByText('Preview https://example.com/14')).toBeInTheDocument();
  expect(fetchMock.mock.calls.filter(([url]) => String(url).includes('/telegram/link-preview'))).toHaveLength(14);
});

it('collects links locally and opens the exact source message', () => {
  const onOpenContent = vi.fn();
  render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
        { id: 7, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: 'Смотри https://example.com/page' },
        { id: 8, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:01:00', text: 'И ещё раз https://example.com/page' },
      ] }] } }}
      chats={[{ index: 0, name: 'Чат', type: 'personal_chat' }]}
      participants={[]}
      activeChatIndex={0}
      onOpenContent={onOpenContent}
    />,
  );
  expect(screen.getByRole('button', { name: /^Ссылки1/ })).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: /^Ссылки/ }));
  expect(screen.getByText('example.com')).toBeInTheDocument();
  expect(screen.getByText('2 упоминания')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: /Открыть ссылку/ })).toHaveAttribute('href', 'https://example.com/page');
  fireEvent.click(screen.getByRole('button', { name: /Открыть источник ссылки/ }));
  expect(onOpenContent).toHaveBeenCalledWith({ kind: 'conversation', chatIndex: 0, messageId: 7, messageIndex: 0 });
});

it('automatically connects media and shows search hits as separate preview cards', async () => {
  URL.createObjectURL = vi.fn(() => 'blob:car.jpg');
  const fetchMock = vi.fn((url) => Promise.resolve({
    ok: true,
    json: async () => String(url).includes('/telegram/media-index')
      ? { mediaSessionId: 'media-session', files: 1, bytes: 5, expiresInSeconds: 3600 }
      : {
          hits: [{ kind: 'photo', author: 'Иван', message: 'photos/car.jpg', mediaPath: 'photos/car.jpg', messageId: 1, messageIndex: 0, chatIndex: 0, date: '2026-11-24T10:00:00', sources: ['media'] }],
          total: 1, returned: 1, mode: 'auto', media: { indexed: 1 },
        },
  }));
  vi.stubGlobal('fetch', fetchMock);
  const onOpenContent = vi.fn();
  const { container } = render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
        { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: '', photo: 'photos/car.jpg' },
      ] }] } }}
      chats={[{ index: 0, name: 'Чат', type: 'personal_chat' }]}
      participants={[]}
      activeChatIndex={0}
      mediaFiles={new Map([['photos/car.jpg', new File(['image'], 'car.jpg', { type: 'image/jpeg' })]])}
      onOpenContent={onOpenContent}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /^Медиа/ }));
  await waitFor(() => expect(fetchMock.mock.calls.some(([url]) => String(url).includes('/telegram/media-index'))).toBe(true));
  expect(await screen.findByRole('button', { name: 'Медиа: 1' })).toBeInTheDocument();
  fireEvent.change(screen.getByRole('textbox', { name: 'Поиск по экспорту' }), { target: { value: 'машина' } });
  await waitFor(() => expect(container.querySelectorAll('.chat-search__media-hit')).toHaveLength(1));
  const searchCall = fetchMock.mock.calls.find(([url]) => String(url).includes('/telegram/search'));
  expect(JSON.parse(searchCall[1].body)).toMatchObject({ mediaSessionId: 'media-session' });
  expect(container.querySelector('.chat-search__media-hit img')).toHaveAttribute('src', 'blob:car.jpg');
  expect(container.querySelector('.chat-search__hit')).toBeNull();
  fireEvent.click(container.querySelector('.chat-search__media-open'));
  expect(onOpenContent).toHaveBeenCalledWith({ kind: 'media', chatIndex: 0, messageId: 1, messageIndex: 0 });
});

it('reconnects expired media automatically and repeats the same search', async () => {
  URL.createObjectURL = vi.fn(() => 'blob:car.jpg');
  let uploads = 0;
  let searches = 0;
  const fetchMock = vi.fn((url, options) => {
    if (String(url).includes('/telegram/media-index')) {
      if (options?.method === 'DELETE') {
        return Promise.resolve({ ok: true, json: async () => ({ deleted: true }) });
      }
      uploads += 1;
      return Promise.resolve({
        ok: true,
        json: async () => ({ mediaSessionId: `media-session-${uploads}`, files: 1, bytes: 5, expiresInSeconds: 3600 }),
      });
    }
    searches += 1;
    if (searches === 1) {
      return Promise.resolve({
        ok: false,
        status: 410,
        json: async () => ({ detail: 'Медиа-сессия истекла или не найдена' }),
      });
    }
    return Promise.resolve({
      ok: true,
      json: async () => ({
        hits: [{ kind: 'photo', author: 'Иван', message: 'photos/car.jpg', mediaPath: 'photos/car.jpg', messageId: 1, messageIndex: 0, chatIndex: 0, sources: ['media'] }],
        total: 1, returned: 1, mode: 'auto', media: { indexed: 1 },
      }),
    });
  });
  vi.stubGlobal('fetch', fetchMock);
  const { container } = render(
    <SearchPage
      rawChat={{ chats: { list: [{ id: 1, name: 'Чат', type: 'personal_chat', messages: [
        { id: 1, type: 'message', from: 'Иван', from_id: 'u1', date: '2026-11-24T10:00:00', text: '', photo: 'photos/car.jpg' },
      ] }] } }}
      chats={[{ index: 0, name: 'Чат', type: 'personal_chat' }]}
      participants={[]}
      activeChatIndex={0}
      mediaFiles={new Map([['photos/car.jpg', new File(['image'], 'car.jpg', { type: 'image/jpeg' })]])}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /^Медиа/ }));
  await screen.findByRole('button', { name: 'Медиа: 1' });
  fireEvent.change(screen.getByRole('textbox', { name: 'Поиск по экспорту' }), { target: { value: 'машина' } });

  await waitFor(() => expect(container.querySelectorAll('.chat-search__media-hit')).toHaveLength(1));
  const searchCalls = fetchMock.mock.calls.filter(([url]) => String(url).includes('/telegram/search'));
  expect(searchCalls).toHaveLength(2);
  expect(JSON.parse(searchCalls[0][1].body).mediaSessionId).toBe('media-session-1');
  expect(JSON.parse(searchCalls[1][1].body).mediaSessionId).toBe('media-session-2');
  expect(uploads).toBe(2);
  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
});
