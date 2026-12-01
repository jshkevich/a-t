import { useEffect, useRef, useState } from 'react';
import { Brain, FileJson, Upload } from 'lucide-react';

/**
 * Стартовый экран: загрузка экспорта Telegram.
 *
 * Файл можно перетащить в окно (drag & drop) или выбрать через диалог —
 * оба пути ведут в один onFileSelected(file). Раньше обработчик ждал
 * событие input, из-за чего drop было некуда подключить.
 */
export default function UploadSection({
  onDemoLoad,
  onFileSelected,
  onError,
  notice = '',
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const pickFile = (file) => {
    if (!file) return;
    const name = String(file.name || '').toLowerCase();
    if (!name.endsWith('.json')) {
      onError?.('Нужен JSON-файл экспорта Telegram (result.json).');
      return;
    }
    onError?.('');
    onFileSelected?.(file);
  };

  // Пока файл тащат над страницей, браузер по умолчанию готовится открыть
  // его вместо приложения. Гасим это только на время перетаскивания.
  useEffect(() => {
    const prevent = (event) => {
      if (!event.dataTransfer) return;
      event.preventDefault();
    };
    window.addEventListener('dragover', prevent);
    window.addEventListener('drop', prevent);
    return () => {
      window.removeEventListener('dragover', prevent);
      window.removeEventListener('drop', prevent);
    };
  }, []);

  const handleDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    pickFile(event.dataTransfer?.files?.[0]);
  };

  return (
    <div className="app-theme center-screen">
      <div className="welcome-container">
        <Brain size={64} className="accent-icon" />
        <h1>A-T</h1>
        <p className="subtitle">Веб-приложение для анализа Telegram‑чатов</p>

        {notice ? <div className="import-notice">{notice}</div> : null}

        <div
          className={`dropzone ${dragging ? 'dropzone--active' : ''}`}
          onDragEnter={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragOver={(event) => {
            event.preventDefault();
            if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
            setDragging(true);
          }}
          onDragLeave={(event) => {
            // Счётчик не нужен: уход на дочерний элемент тоже даёт dragleave,
            // но подсветка снимается только когда курсор покинул зону.
            if (!event.currentTarget.contains(event.relatedTarget)) {
              setDragging(false);
            }
          }}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          aria-label="Загрузить экспорт Telegram в формате JSON"
          onKeyDown={(event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault();
              inputRef.current?.click();
            }
          }}
        >
          <div className="dropzone__badge">
            <FileJson size={30} />
          </div>
          <div className="dropzone__title">
            {dragging ? 'Отпустите файл — начнём разбор' : 'Перетащите сюда экспорт Telegram'}
          </div>
          <div className="dropzone__hint">
            Подойдёт <code>result.json</code> из экспорта Telegram Desktop
            или JSON одного чата
          </div>
          <label className="dropzone__btn" onClick={(event) => event.stopPropagation()}>
            <Upload size={18} /> Выбрать файл
            <input
              ref={inputRef}
              type="file"
              accept=".json,application/json"
              aria-label="Файл экспорта Telegram"
              onChange={(event) => {
                pickFile(event.target.files?.[0]);
                event.target.value = '';
              }}
              style={{ display: 'none' }}
            />
          </label>
          <div className="dropzone__note">
            Данные обрабатываются на вашем сервере и не покидают его
          </div>
        </div>

        <button className="demo-link" onClick={onDemoLoad}>
          Нет файла под рукой? Открыть демонстрационный профиль
        </button>
      </div>
    </div>
  );
}
