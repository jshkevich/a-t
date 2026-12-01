import { useEffect, useState } from 'react';
import {
  Check,
  Cpu,
  Database,
  HardDrive,
  LockKeyhole,
  Moon,
  Settings2,
  Sun,
  Trash2,
} from 'lucide-react';
import { pluralRu } from '../../utils/format.js';

function formatBytes(value) {
  const number = Number(value || 0);
  if (!Number.isFinite(number) || number <= 0) return '0 Б';
  if (number < 1024 * 1024) return `${Math.max(1, Math.round(number / 1024))} КБ`;
  if (number < 1024 * 1024 * 1024) return `${(number / (1024 * 1024)).toFixed(1)} МБ`;
  return `${(number / (1024 * 1024 * 1024)).toFixed(2)} ГБ`;
}

const COMPUTE_MODES = [
  { id: 'auto', label: 'Автоматически', hint: 'GPU, если доступен; иначе CPU' },
  { id: 'cpu', label: 'CPU', hint: 'Совместимый режим без видеокарты' },
  { id: 'cuda', label: 'GPU', hint: 'Ускорение на видеокарте NVIDIA' },
];

export default function SettingsPage({
  preferences,
  onChange,
  reportCount,
  storageInfo,
  onClearHistory,
  storageAvailable,
  computeStatus = null,
  computeStatusError = '',
}) {
  const [confirming, setConfirming] = useState(false);
  const compute = computeStatus?.compute || {};
  const gpuAvailable = Boolean(compute.cudaAvailable || compute.gpu || compute.vramTotalMB || compute.mode === 'cuda' || compute.device === 'cuda');
  const serverMode = compute.mode === 'cuda' || compute.device === 'cuda' ? 'GPU' : 'CPU';

  useEffect(() => {
    if (!confirming) return undefined;
    const timer = window.setTimeout(() => setConfirming(false), 5000);
    return () => window.clearTimeout(timer);
  }, [confirming]);

  const clear = () => {
    if (!confirming) {
      setConfirming(true);
      return;
    }
    onClearHistory?.();
    setConfirming(false);
  };

  return (
    <section className="a-page settings-page">
      <header className="a-page-head">
        <div className="a-eyebrow"><Settings2 size={14} /> Настройки</div>
        <h1>Интерфейс <em>под вас.</em></h1>
        <p>Тема и локальная история отчётов. Анализ по-прежнему выполняется на вашем сервере.</p>
      </header>

      <section className="settings-section">
        <div className="a-section-head">
          <div><h2>Тема оформления</h2><p>Палитра Telegram, два режима для разного времени суток</p></div>
        </div>
        <div className="theme-grid" role="group" aria-label="Тема оформления">
          <button
            type="button"
            className={`theme-card${preferences.theme === 'light' ? ' active' : ''}`}
            onClick={() => onChange({ ...preferences, theme: 'light' })}
            aria-pressed={preferences.theme === 'light'}
          >
            <span className="theme-preview theme-preview--light" aria-hidden="true">
              <i /><b /><em /><span />
            </span>
            <span className="theme-card__copy"><Sun size={19} /><b>Светлая</b><small>Дневная палитра Telegram</small></span>
            {preferences.theme === 'light' ? <Check className="theme-card__check" size={18} /> : null}
          </button>
          <button
            type="button"
            className={`theme-card${preferences.theme === 'dark' ? ' active' : ''}`}
            onClick={() => onChange({ ...preferences, theme: 'dark' })}
            aria-pressed={preferences.theme === 'dark'}
          >
            <span className="theme-preview theme-preview--dark" aria-hidden="true">
              <i /><b /><em /><span />
            </span>
            <span className="theme-card__copy"><Moon size={19} /><b>Тёмная</b><small>Ночная палитра Telegram</small></span>
            {preferences.theme === 'dark' ? <Check className="theme-card__check" size={18} /> : null}
          </button>
        </div>
      </section>

      <section className="settings-section">
        <div className="a-section-head">
          <div><h2>Вычисления</h2><p>Выберите, где выполнять новые расчёты профиля</p></div>
          <Cpu size={20} />
        </div>
        <div className="settings-card">
          <div className="compute-status">
            <Cpu size={18} />
            <span>
              <b>{computeStatusError ? 'Состояние сервера недоступно' : computeStatus ? `Сервер: ${serverMode}` : 'Проверяем сервер…'}</b>
              <small>{computeStatusError || (compute.gpu ? `${compute.gpu}${compute.vramTotalMB ? ` · ${compute.vramTotalMB} МБ VRAM` : ''}` : gpuAvailable ? 'Видеокарта доступна' : 'На сервере доступен только CPU')}</small>
            </span>
          </div>
          <div className="compute-options" role="group" aria-label="Режим вычислений">
            {COMPUTE_MODES.map((mode) => {
              const active = (preferences.computeMode || 'auto') === mode.id;
              const disabled = mode.id === 'cuda' && !gpuAvailable;
              return (
                <button
                  key={mode.id}
                  type="button"
                  className={`compute-option${active ? ' active' : ''}`}
                  onClick={() => onChange({ ...preferences, computeMode: mode.id })}
                  aria-pressed={active}
                  disabled={disabled}
                  title={disabled ? 'GPU недоступен на этом сервере' : mode.hint}
                >
                  <b>{mode.label}</b>
                  <small>{disabled ? 'Недоступно на этом сервере' : mode.hint}</small>
                  {active ? <Check size={17} /> : null}
                </button>
              );
            })}
          </div>
          {(preferences.computeMode || 'auto') === 'cuda' && !gpuAvailable ? (
            <p className="settings-warning">GPU выбран, но сейчас недоступен. Backend откатится на CPU; выберите «Автоматически» или «CPU».</p>
          ) : null}
          <p className="compute-note">Выбор применяется к новым расчёнам. Старый отчёт из кэша сохраняет режим, в котором был рассчитан; для смены режима используйте «Пересчитать».</p>
        </div>
      </section>

      <section className="settings-section">
        <div className="a-section-head">
          <div><h2>История отчётов</h2><p>Каждый профиль — отдельный элемент, как диалог</p></div>
          <Database size={20} />
        </div>
        <div className="settings-card">
          <label className="settings-row">
            <span><b>Сохранять отчёты в этом браузере</b><small>Позволяет вернуться к профилю, медиа и DOCX/PDF после перезагрузки. Сырой экспорт и выбранные изображения остаются в IndexedDB на вашем устройстве.</small></span>
            <input
              type="checkbox"
              checked={preferences.persistReports}
              onChange={(event) => onChange({ ...preferences, persistReports: event.target.checked })}
            />
          </label>
          <div className="settings-storage">
            <span><HardDrive size={17} /><b>{reportCount} {pluralRu(reportCount, ['отчёт', 'отчёта', 'отчётов'])}</b></span>
            <span>{storageInfo ? `Используется ${formatBytes(storageInfo.usage)}` : 'Размер хранилища недоступен'}</span>
          </div>
          {!storageAvailable ? <p className="settings-warning">Браузер не разрешил IndexedDB: история будет доступна только до перезагрузки страницы.</p> : null}
          <button className="a-btn a-btn--danger" type="button" onClick={clear} disabled={!reportCount}>
            <Trash2 size={16} /> {confirming ? 'Подтвердить очистку' : 'Очистить историю'}
          </button>
        </div>
      </section>

      <section className="settings-section">
        <div className="settings-card settings-privacy">
          <LockKeyhole size={22} />
          <div><b>Данные остаются у вас</b><p>Экспорт обрабатывается локальным сервером A-T. История браузера не синхронизируется с аккаунтом и удаляется кнопкой выше или средствами браузера.</p></div>
        </div>
      </section>
    </section>
  );
}
