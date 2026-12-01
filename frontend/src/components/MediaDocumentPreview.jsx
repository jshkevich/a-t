import { useEffect, useState } from 'react';
import { FileText } from 'lucide-react';
import pdfWorker from 'pdfjs-dist/build/pdf.worker.min.mjs?url';

const TEXT_EXTENSIONS = new Set(['txt', 'md', 'csv', 'log', 'xml', 'yaml', 'yml', 'ini', 'toml', 'js', 'ts', 'py', 'html', 'htm', 'css', 'json']);

function documentKind(name) {
  const extension = String(name || '').split('.').pop()?.toLowerCase();
  if (extension === 'pdf') return 'pdf';
  if (extension === 'docx') return 'docx';
  if (TEXT_EXTENSIONS.has(extension)) return 'text';
  return 'other';
}

/** Компактный preview для карточки доски; полный текст остаётся в /content. */
export default function MediaDocumentPreview({ url, file, name }) {
  const kind = documentKind(name);
  const [text, setText] = useState('');
  const [pdfImage, setPdfImage] = useState('');
  const [error, setError] = useState(false);

  useEffect(() => {
    if (!url || !['text', 'docx'].includes(kind)) return undefined;
    let cancelled = false;
    setText('');
    setError(false);
    const load = async () => {
      try {
        if (kind === 'docx') {
          if (!file || Number(file.size || 0) > 20 * 1024 * 1024) throw new Error('too large');
          const mammoth = await import('mammoth');
          const result = await mammoth.extractRawText({ arrayBuffer: await file.arrayBuffer() });
          if (!cancelled) setText(String(result.value || '').slice(0, 1200));
        } else {
          if (!file) throw new Error('missing file');
          const blob = file.size > 512 * 1024 ? file.slice(0, 512 * 1024) : file;
          if (!cancelled) setText(String(await blob.text()).slice(0, 1200));
        }
      } catch {
        if (!cancelled) setError(true);
      }
    };
    load();
    return () => { cancelled = true; };
  }, [url, file, kind, name]);

  useEffect(() => {
    if (kind !== 'pdf' || !file) return undefined;
    let cancelled = false;
    let task = null;
    setPdfImage('');
    setError(false);
    const render = async () => {
      try {
        if (Number(file.size || 0) > 20 * 1024 * 1024) throw new Error('too large');
        const pdfjs = await import('pdfjs-dist');
        pdfjs.GlobalWorkerOptions.workerSrc = `${pdfWorker}?v=2`;
        task = pdfjs.getDocument({
          data: new Uint8Array(await file.arrayBuffer()),
          isEvalSupported: false,
          useSystemFonts: true,
        });
        const pdf = await task.promise;
        const page = await pdf.getPage(1);
        const base = page.getViewport({ scale: 1 });
        const targetWidth = 840;
        const scale = targetWidth / base.width;
        const viewport = page.getViewport({ scale });
        const canvas = window.document.createElement('canvas');
        canvas.width = Math.ceil(viewport.width);
        canvas.height = Math.ceil(viewport.height);
        const context = canvas.getContext('2d', { alpha: false });
        context.fillStyle = '#fff';
        context.fillRect(0, 0, canvas.width, canvas.height);
        await page.render({ canvasContext: context, viewport, background: '#fff' }).promise;
        if (!cancelled) setPdfImage(canvas.toDataURL('image/jpeg', 0.82));
      } catch {
        if (!cancelled) setError(true);
      } finally {
        if (task && !cancelled) await task.destroy().catch(() => {});
      }
    };
    render();
    return () => {
      cancelled = true;
      if (task) void task.destroy().catch(() => {});
    };
  }, [url, file, kind, name]);

  if (kind === 'pdf' && url) {
    return (
      <div className="board-document-preview board-document-preview--pdf" aria-hidden="true">
        {pdfImage ? <img src={pdfImage} alt="" /> : null}
        {!pdfImage && !error ? <span className="a-spinner" /> : null}
        {error ? <span className="board-document-preview__fallback"><FileText size={30} /><small>{name}</small></span> : null}
      </div>
    );
  }
  if (kind === 'text' || kind === 'docx') {
    return (
      <div className="board-document-preview board-document-preview--text" aria-hidden="true">
        {text ? <pre>{text}</pre> : null}
        {!text && !error ? <span className="a-spinner" /> : null}
        {error ? <span className="board-document-preview__fallback"><FileText size={30} /><small>{name}</small></span> : null}
      </div>
    );
  }
  return <div className="board-document-preview board-document-preview--fallback" aria-hidden="true"><span className="board-document-preview__fallback"><FileText size={30} /><small>{name}</small></span></div>;
}
