import { useEffect, useRef, useState } from 'react';
import {
  FileText,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Settings,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import useDialogFocus from '../utils/useDialogFocus.js';

const IMPORT_NAV = { path: '/import', label: 'Импорт', icon: Upload, hint: 'Источники данных' };
const NAV = [
  { path: '/search', label: 'Поиск и выбор', icon: Search, hint: 'Кого анализируем' },
];
const MOBILE_NAV = [IMPORT_NAV, ...NAV];

function reportDate(value) {
  if (!value) return '';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleDateString('ru-RU', { day: 'numeric', month: 'short' });
}

export default function AppShell({
  children,
  route,
  onNavigate,
  reportAvailable,
  reports = [],
  activeReportId = null,
  onSelectReport,
  onDeleteReport,
  historyBusy = false,
}) {
  const [collapsed, setCollapsed] = useState(() => {
    try {
      return localStorage.getItem('a-t:sidebar-collapsed') === '1';
    } catch {
      return false;
    }
  });
  const [mobileOpen, setMobileOpen] = useState(false);
  const [isMobile, setIsMobile] = useState(() => window.matchMedia?.('(max-width: 860px)').matches ?? false);
  const sidebarRef = useRef(null);
  const workspaceRef = useRef(null);
  const menuButtonRef = useRef(null);
  const mobileModalOpen = isMobile && mobileOpen;
  useDialogFocus(mobileModalOpen, sidebarRef, () => setMobileOpen(false), menuButtonRef);

  useEffect(() => {
    const media = window.matchMedia?.('(max-width: 860px)');
    if (!media) return undefined;
    const update = () => {
      setIsMobile(media.matches);
      if (!media.matches) setMobileOpen(false);
    };
    media.addEventListener?.('change', update);
    return () => media.removeEventListener?.('change', update);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem('a-t:sidebar-collapsed', collapsed ? '1' : '0');
    } catch {
      // localStorage может быть выключен — схема всё равно должна работать.
    }
  }, [collapsed]);

  const go = (path) => {
    if (historyBusy) return;
    setMobileOpen(false);
    if (path === '/report' && !reportAvailable) return;
    onNavigate(path);
  };

  const selectReport = (id) => {
    if (!historyBusy) {
      setMobileOpen(false);
      onSelectReport?.(id);
    }
  };

  const removeReport = (event, id) => {
    event.stopPropagation();
    if (!historyBusy) onDeleteReport?.(id);
  };

  return (
    <div className={`a-shell${collapsed ? ' a-shell--collapsed' : ''}`}>
      {mobileOpen ? <button className="a-sidebar-backdrop" type="button" aria-label="Закрыть меню фоном" onClick={() => setMobileOpen(false)} /> : null}
      <aside id="mobile-sidebar" ref={sidebarRef} className={`a-sidebar${mobileOpen ? ' is-open' : ''}`} aria-label="Основная навигация" aria-hidden={isMobile && !mobileOpen ? true : undefined} inert={isMobile && !mobileOpen}>
        <div className="a-sidebar__top">
          <button className="a-brand" type="button" onClick={() => go('/import')} disabled={historyBusy}>
            <span className="sr-only">Открыть импорт</span>
            <span className="a-brand__mark" aria-hidden="true">a</span>
            <span className="a-brand__text">
              <b>A-T</b>
              <small>Telegram profiler</small>
            </span>
          </button>
          <button
            className="a-icon-btn a-sidebar__collapse"
            type="button"
            onClick={() => setCollapsed((value) => !value)}
            aria-label={collapsed ? 'Развернуть меню' : 'Свернуть меню'}
            title={collapsed ? 'Развернуть меню' : 'Свернуть меню'}
          >
            {collapsed ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
          </button>
          <button className="a-icon-btn a-sidebar__mobile-close" data-modal-close type="button" onClick={() => setMobileOpen(false)} aria-label="Закрыть меню">
            <X size={18} />
          </button>
        </div>

        <nav className="a-nav" aria-label="Основная навигация">
          {NAV.map((item) => {
            const Icon = item.icon;
            const active = route === item.path;
            return (
              <button
                key={item.path}
                type="button"
                className={`a-nav__item${active ? ' active' : ''}`}
                onClick={() => go(item.path)}
                disabled={historyBusy}
                aria-current={active ? 'page' : undefined}
                aria-label={collapsed ? item.label : undefined}
                title={collapsed ? item.label : item.hint}
              >
                <Icon size={18} />
                <span className="a-nav__copy">
                  <b>{item.label}</b>
                  <small>{item.hint}</small>
                </span>
                {active ? <span className="a-nav__dot" aria-hidden="true" /> : null}
              </button>
            );
          })}
        </nav>

        <section className="a-history" aria-label="История отчётов">
          <div className="a-history__head">
            <span>Отчёты</span>
            <small>{reports.length}</small>
          </div>
          <div className="a-history__list">
            {reports.length ? reports.map((report) => {
              const active = report.id === activeReportId;
              return (
                <div className={`a-report-item${active ? ' active' : ''}`} key={report.id}>
                  <button
                    type="button"
                    className="a-report-item__open"
                    onClick={() => selectReport(report.id)}
                    disabled={historyBusy}
                    aria-current={active && route === '/report' ? 'page' : undefined}
                    title={report.title}
                  >
                    <FileText size={16} />
                    <span className="a-report-item__copy">
                      <b>{report.title}</b>
                      <small>{report.messageCount} сообщ.{report.scopeName ? ` · ${report.scopeName}` : ''}{reportDate(report.updatedAt) ? ` · ${reportDate(report.updatedAt)}` : ''}</small>
                      {report.analyzedScope === 'chat' && !report.demo ? <span className="a-report-item__scope">Весь чат</span> : null}
                    </span>
                  </button>
                  <button className="a-report-item__delete" type="button" onClick={(event) => removeReport(event, report.id)} disabled={historyBusy} aria-label={`Удалить отчёт ${report.title}`} title="Удалить отчёт">
                    <Trash2 size={14} />
                  </button>
                </div>
              );
            }) : (
              <p className="a-history__empty">Здесь появятся готовые профили.</p>
            )}
          </div>
        </section>

        <div className="a-sidebar__bottom">
          <button
            type="button"
            className={`a-nav__item a-nav__item--import${route === '/import' ? ' active' : ''}`}
            onClick={() => go('/import')}
            disabled={historyBusy}
            aria-current={route === '/import' ? 'page' : undefined}
            aria-label={collapsed ? IMPORT_NAV.label : undefined}
            title={collapsed ? IMPORT_NAV.label : IMPORT_NAV.hint}
          >
            <Upload size={18} />
            <span className="a-nav__copy">
              <b>{IMPORT_NAV.label}</b>
              <small>{IMPORT_NAV.hint}</small>
            </span>
            {route === '/import' ? <span className="a-nav__dot" aria-hidden="true" /> : null}
          </button>
          <button
            type="button"
            className={`a-nav__item a-nav__item--settings${route === '/settings' ? ' active' : ''}`}
            onClick={() => go('/settings')}
            disabled={historyBusy}
            aria-current={route === '/settings' ? 'page' : undefined}
            aria-label={collapsed ? 'Настройки' : undefined}
            title={collapsed ? 'Настройки' : 'Тема, вычисления и история'}
          >
            <Settings size={18} />
            <span className="a-nav__copy">
              <b>Настройки</b>
              <small>Тема, вычисления и история</small>
            </span>
            {route === '/settings' ? <span className="a-nav__dot" aria-hidden="true" /> : null}
          </button>
          <p className="a-disclaimer">Учебно-исследовательский прототип. Оценки не являются обвинениями.</p>
        </div>
      </aside>

      <div ref={workspaceRef} className="a-workspace" inert={mobileModalOpen} aria-hidden={mobileModalOpen ? true : undefined}>
        <header className="a-mobile-header">
          <button ref={menuButtonRef} className="a-icon-btn" type="button" onClick={() => setMobileOpen(true)} aria-label="Открыть меню" aria-expanded={mobileOpen} aria-controls="mobile-sidebar"><Menu size={20} /></button>
          <button className="a-brand" type="button" onClick={() => go('/import')} disabled={historyBusy}>
            <span className="sr-only">Открыть импорт</span>
            <span className="a-brand__mark" aria-hidden="true">a</span>
            <span className="a-brand__text"><b>A-T</b></span>
          </button>
          <nav aria-label="Мобильная навигация">
            {MOBILE_NAV.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.path}
                  type="button"
                  className={route === item.path ? 'active' : ''}
                  onClick={() => go(item.path)}
                  disabled={historyBusy}
                  aria-label={item.label}
                >
                  <Icon size={18} />
                </button>
              );
            })}
            <button type="button" className={route === '/settings' ? 'active' : ''} onClick={() => go('/settings')} disabled={historyBusy} aria-label="Настройки"><Settings size={18} /></button>
          </nav>
        </header>
        <main className="a-main">{children}</main>
      </div>
    </div>
  );
}
