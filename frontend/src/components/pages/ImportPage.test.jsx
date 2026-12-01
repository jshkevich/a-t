import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import ImportPage from './ImportPage.jsx';

describe('ImportPage JSON export guide', () => {
  it('explains where to find the Telegram Desktop export settings and JSON output', () => {
    const { container } = render(<ImportPage />);
    const guide = container.querySelector('.import-guide');

    expect(screen.getByText('Как получить JSON-файл из Telegram')).toBeInTheDocument();
    expect(within(guide).getByText('Настройки → Дополнительно → Экспорт данных Telegram')).toBeInTheDocument();
    expect(within(guide).getAllByText(/Machine-readable JSON/)).toHaveLength(2);
    expect(within(guide).getByText('result.json')).toBeInTheDocument();
    expect(within(guide).getByText('message*.json')).toBeInTheDocument();
    expect(guide.querySelectorAll('li')).toHaveLength(5);
    expect(guide.previousElementSibling).toHaveClass('import-drop');
    expect(within(guide).queryByText(/Не публикуйте архив экспорта/)).not.toBeInTheDocument();
    expect(screen.getByRole('link', { name: /официального сайта/ })).toHaveAttribute('href', 'https://desktop.telegram.org/');

    fireEvent.click(guide.querySelector('summary'));
    expect(guide).toHaveAttribute('open');
  });
});
