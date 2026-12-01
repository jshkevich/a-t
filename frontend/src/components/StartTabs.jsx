import { Search, Upload, Users } from 'lucide-react';

/**
 * Верхние вкладки стартового экрана: импорт, поиск по чату, участники.
 *
 * Это навигация, а не второй поиск: вкладка «Поиск» открывает то же единое
 * поле (слова + смысл + вложения, один список), что и в профиле. Вкладка
 * «Импорт» — загрузка файла и выбор чата, «Участники» — список людей из
 * загруженного чата. Профиль открывается отдельно, после выбора участника.
 */

const TABS = [
  { path: '/import', label: 'Импорт', icon: Upload },
  { path: '/search', label: 'Поиск', icon: Search },
  { path: '/from:', label: 'Участники', icon: Users },
];

export default function StartTabs({ route, onNavigate }) {
  return (
    <nav className="start-tabs" role="tablist" aria-label="Разделы">
      {TABS.map((tab) => {
        const Icon = tab.icon;
        const active = route === tab.path;
        return (
          <button
            key={tab.path}
            type="button"
            role="tab"
            aria-selected={active}
            aria-current={active ? 'page' : undefined}
            className={`start-tab ${active ? 'active' : ''}`}
            onClick={() => onNavigate(tab.path)}
          >
            <Icon size={16} />
            <span>{tab.label}</span>
          </button>
        );
      })}
    </nav>
  );
}

/** Общая раскладка стартовых вкладок: панель сверху + содержимое вкладки. */
export function StartLayout({ route, onNavigate, children }) {
  return (
    <div className="start-screen">
      <StartTabs route={route} onNavigate={onNavigate} />
      <div className="start-screen__body">{children}</div>
    </div>
  );
}
