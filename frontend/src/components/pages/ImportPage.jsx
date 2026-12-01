import { useRef, useState } from 'react';
import {
  ArrowRight,
  CircleHelp,
  ExternalLink,
  FileJson,
  FolderOpen,
  Layers3,
  LockKeyhole,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { formatBytes } from '../../utils/importWorkspace.js';

export default function ImportPage({
  onFilesSelected,
  onDemoLoad,
  onDemoImport,
  onContinue,
  onError,
  sources = [],
  summary = null,
}) {
  const fileInput = useRef(null);
  const folderInput = useRef(null);
  const [dragging, setDragging] = useState(false);

  const acceptFiles = (files) => {
    const list = Array.from(files || []);
    const jsonFiles = list.filter((file) => file.name.toLowerCase().endsWith('.json'));
    if (!jsonFiles.length) {
      onError?.('Выберите JSON-файлы из экспорта Telegram Desktop.');
      return;
    }
    onError?.('');
    // JSON нужен для анализа, остальные файлы папки — для локального просмотра.
    // Они не отправляются на сервер и не смешиваются с текстом.
    onFilesSelected?.(list);
  };

  return (
    <section className="a-page import-page">
      <div className="import-glow" aria-hidden="true" />
      <header className="import-hero">
        <div className="a-eyebrow"><Sparkles size={14} /> Новый профиль</div>
        <h1>Начните с того,<br /><em>что уже есть.</em></h1>
        <p>
          Выберите экспорт Telegram или целую папку. A-T соберёт источники,
          найдёт людей и чаты, а затем построит редактируемый отчёт.
        </p>
      </header>

      <div
        className={`import-drop${dragging ? ' is-dragging' : ''}`}
        onDragEnter={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragOver={(event) => {
          event.preventDefault();
          if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
        }}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
        }}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          acceptFiles(event.dataTransfer?.files);
        }}
      >
        <div className="import-drop__icon"><UploadCloud size={28} /></div>
        <div className="import-drop__copy">
          <h2>{dragging ? 'Отпустите — соберём источники' : 'Перетащите экспорт сюда'}</h2>
          <p>Несколько файлов или папка с <code>message*.json</code> — всё подойдёт.</p>
        </div>
        <div className="import-drop__actions">
          <button className="a-btn a-btn--primary" type="button" onClick={() => fileInput.current?.click()}>
            <FileJson size={17} /> Выбрать файлы
          </button>
          <button className="a-btn a-btn--ghost" type="button" onClick={() => folderInput.current?.click()}>
            <FolderOpen size={17} /> Выбрать папку
          </button>
        </div>
        <input
          ref={fileInput}
          type="file"
          accept=".json,application/json"
          multiple
          hidden
          onChange={(event) => {
            acceptFiles(event.target.files);
            event.target.value = '';
          }}
        />
        <input
          ref={folderInput}
          type="file"
          multiple
          webkitdirectory=""
          directory=""
          hidden
          onChange={(event) => {
            acceptFiles(event.target.files);
            event.target.value = '';
          }}
        />
      </div>

      <details className="import-guide">
        <summary>
          <span><CircleHelp size={18} /> Как получить JSON-файл из Telegram</span>
          <small>Пошаговая инструкция</small>
        </summary>
        <div className="import-guide__body">
          <ol>
            <li>
              <b>Откройте Telegram Desktop</b>
              <span>Установите приложение с <a href="https://desktop.telegram.org/" target="_blank" rel="noreferrer">официального сайта <ExternalLink size={12} /></a>. Для получения JSON используйте Desktop: экспорт из мобильного приложения обычно создаёт HTML.</span>
            </li>
            <li>
              <b>Настройки → Дополнительно → Экспорт данных Telegram</b>
              <span>В разделе «Настройки экспорта чатов» отметьте нужные типы чатов. Снимите галочку «Только мои сообщения», если нужны реплики собеседников для анализа всего чата. При желании включите «Информация об аккаунте».</span>
            </li>
            <li>
              <b>Выберите Machine-readable JSON</b>
              <span>В блоке «Расположение и формат» выберите «Machine-readable JSON» («Машиночитаемый JSON»). Для быстрого экспорта отключите ненужные медиа; если нужен просмотр вложений в A-T, оставьте их и позже выберите всю папку экспорта.</span>
            </li>
            <li>
              <b>Запустите экспорт и дождитесь завершения</b>
              <span>Нажмите «Экспорт». Telegram может попросить подтвердить действие или кратко задержать начало. Дождитесь сообщения «Экспорт данных завершён» и не закрывайте Telegram до окончания. В папке появятся <code>result.json</code> для полного архива либо <code>message*.json</code> для отдельных чатов, а также файлы экспорта.</span>
            </li>
            <li>
              <b>Загрузите результат в A-T</b>
              <span>Нажмите «Выбрать папку» и укажите папку экспорта. Если нужны только тексты, используйте «Выбрать файлы» и выберите JSON.</span>
            </li>
          </ol>
        </div>
      </details>

      <div className="import-trust">
        <span><LockKeyhole size={15} /> Обработка на вашем сервере</span>
        <span><Layers3 size={15} /> Несколько экспортов объединяются</span>
      </div>

      {sources.length ? (
        <section className="import-sources" aria-label="Выбранные источники">
          <div className="a-section-head">
            <div>
              <div className="a-eyebrow">Готово к работе</div>
              <h2>Источники собраны</h2>
            </div>
            <button className="a-btn a-btn--dark" type="button" onClick={onContinue}>
              Выбрать цель <ArrowRight size={17} />
            </button>
          </div>
          <div className="import-stats">
            <div><b>{summary?.files || sources.length}</b><span>файлов</span></div>
            <div><b>{summary?.chats || 0}</b><span>чатов</span></div>
            <div><b>{summary?.textMessages || 0}</b><span>текстовых сообщений</span></div>
          </div>
          <div className="source-list">
            {sources.map((source, index) => (
              <article className="source-card" key={`${source.path}-${index}`}>
                <span className="source-card__icon"><FileJson size={18} /></span>
                <div className="source-card__main">
                  <b title={source.path}>{source.name}</b>
                  <span>{source.chats} чат(а/ов) · {source.textMessages} сообщений</span>
                </div>
                <small>{formatBytes(source.size)}</small>
              </article>
            ))}
          </div>
        </section>
      ) : (
        <div className="import-demo">
          <span>Хотите сначала посмотреть?</span>
          <button type="button" onClick={onDemoLoad}>Открыть синтетический демо-профиль <ArrowRight size={15} /></button>
          <span aria-hidden="true"> · </span>
          <button type="button" onClick={onDemoImport}>Загрузить демо-экспорт <ArrowRight size={15} /></button>
        </div>
      )}
    </section>
  );
}
