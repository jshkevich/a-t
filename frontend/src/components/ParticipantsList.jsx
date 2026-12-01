import { useMemo, useState } from 'react';

export default function ParticipantsList({ participants, subscriptions = [], onSelect, onCancel, onBackToChats = null, busyUser = null }) {
  const [query, setQuery] = useState('');

  // Пока идёт проверка кэша/запуск анализа, клики по участникам заблокированы:
  // второй клик раньше запускал второй параллельный запрос. Выбранный
  // участник подсвечивается и вместо счётчика сообщений показывает стадию.
  const busy = Boolean(busyUser);
  const isBusyUser = (id) => busy && String(busyUser.id) === String(id);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return participants;
    return participants.filter((user) => (
      user.name.toLowerCase().includes(q) || String(user.id).toLowerCase().includes(q)
    ));
  }, [participants, query]);

  return (
    <div className="app-theme center-screen">
      <div className="card picker-card">
        <h2 className="section-title centered-title">
          Кого будем анализировать?
        </h2>
        <p className="picker-sub">
          Найдено участников: {participants.length} (отсортировано по сообщениям)
        </p>

        {busy ? (
          <div className="picker-busy" role="status" aria-live="polite">
            <span className="picker-busy__spinner" aria-hidden="true" />
            Проверяем сохранённый профиль для {busyUser?.name || 'участника'}…
          </div>
        ) : null}

        <div className="sep margin-14" />

        <div className="list-search-label">Быстрый фильтр по имени / ID:</div>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Поиск по имени пользователя..."
          className="participant-search-input"
        />

        <div className="participants-list">
          {filtered.map((user) => (
            <button
              key={user.id}
              className={`user-select-btn${isBusyUser(user.id) ? ' user-select-btn--busy' : ''}`}
              onClick={() => onSelect(user.id, user.name)}
              disabled={busy}
              aria-busy={isBusyUser(user.id) || undefined}
            >
              <div className="user-avatar">{user.name.charAt(0).toUpperCase()}</div>
              <div className="user-info">
                <span className="user-name">{user.name}</span>
                <span className="user-count">
                  {isBusyUser(user.id)
                    ? 'Проверяем сохранённый профиль…'
                    : `${user.messageCount ?? 0} сообщений`}
                </span>
              </div>
              {isBusyUser(user.id) ? (
                <span className="user-busy-spinner" aria-hidden="true" />
              ) : null}
            </button>
          ))}
        </div>

        {subscriptions && subscriptions.length > 0 ? (
          <div className="subs-block">
            <div className="subs-title">Подписки в экспорте (каналы/группы): {subscriptions.length}</div>
            <div className="subs-chips">
              {subscriptions.slice(0, 12).map((s) => (
                <span key={`${s.index}-${s.id}`} className="subs-chip" title={`${s.type} · сообщений: ${s.messageCount}`}>
                  {s.name}
                </span>
              ))}
            </div>
          </div>
        ) : null}

        <div className="picker-actions">
          {onBackToChats ? (
            <button className="secondary-btn flex-1" onClick={onBackToChats}>
              К выбору чатов
            </button>
          ) : null}
          <button className="secondary-btn flex-1" onClick={onCancel}>
            Выбрать другой файл
          </button>
        </div>
      </div>
    </div>
  );
}
