import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import AppShell from './AppShell.jsx';

afterEach(() => vi.unstubAllGlobals());

it('makes the closed mobile sidebar inert and traps focus while it is open', async () => {
  vi.stubGlobal('matchMedia', vi.fn((query) => ({
    matches: query.includes('max-width: 860px'),
    media: query,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  })));
  const { container } = render(
    <AppShell route="/search" onNavigate={vi.fn()}>
      <p>Содержимое страницы</p>
    </AppShell>,
  );
  const sidebar = container.querySelector('.a-sidebar');
  const workspace = container.querySelector('.a-workspace');
  const openButton = screen.getByRole('button', { name: 'Открыть меню' });
  expect(sidebar).toHaveAttribute('inert');
  expect(sidebar).toHaveAttribute('aria-hidden', 'true');

  fireEvent.click(openButton);
  const closeButton = screen.getByRole('button', { name: 'Закрыть меню' });
  await waitFor(() => expect(closeButton).toHaveFocus());
  expect(workspace).toHaveAttribute('inert');
  expect(openButton).toHaveAttribute('aria-expanded', 'true');

  fireEvent.keyDown(document, { key: 'Escape' });
  await waitFor(() => expect(openButton).toHaveFocus());
  expect(sidebar).toHaveAttribute('inert');
  expect(workspace).not.toHaveAttribute('inert');
});
