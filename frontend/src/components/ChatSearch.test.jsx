import { render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import ChatSearch from './ChatSearch.jsx';

afterEach(() => {
  vi.unstubAllGlobals();
});

it('shows a progress panel and media skeletons while searching', async () => {
  vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})));
  const { container } = render(
    <ChatSearch embedded chat={{ messages: [] }} chatIndex={0} query="машина" view="media" />,
  );
  expect(await screen.findByRole('status')).toHaveTextContent('Ищу по выбранному чату');
  expect(container.querySelectorAll('.chat-search__skeleton-card')).toHaveLength(3);
  expect(container.querySelector('.chat-search__progress')).toBeInTheDocument();
});

it('shows text skeletons for conversation search', async () => {
  vi.stubGlobal('fetch', vi.fn(() => new Promise(() => {})));
  const { container } = render(
    <ChatSearch embedded chat={{ messages: [] }} chatIndex={0} query="привет" view="conversations" />,
  );
  expect(await screen.findByRole('status')).toBeInTheDocument();
  expect(container.querySelectorAll('.chat-search__skeleton-row')).toHaveLength(3);
  expect(container.querySelector('.chat-search__skeleton-grid')).toBeNull();
});

it('reconnects an expired media session instead of showing a dead search', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: false,
    status: 410,
    json: async () => ({ detail: 'Медиа-сессия истекла или не найдена' }),
  }));
  const onMediaExpired = vi.fn().mockResolvedValue(undefined);
  render(
    <ChatSearch
      embedded
      chat={{ messages: [] }}
      chatIndex={0}
      query="машина"
      view="media"
      mediaSessionId="expired"
      onMediaExpired={onMediaExpired}
    />,
  );
  await waitFor(() => expect(onMediaExpired).toHaveBeenCalledTimes(1));
  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
});

it('shows a backend media error instead of an endless loading state', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({ hits: [], error: 'Медиапоиск остановлен: превышен лимит 120 с.' }),
  }));
  render(<ChatSearch embedded chat={{ messages: [] }} chatIndex={0} query="машина" view="media" />);
  expect(await screen.findByRole('alert')).toHaveTextContent('Медиапоиск остановлен');
  expect(screen.queryByRole('status')).not.toBeInTheDocument();
});
