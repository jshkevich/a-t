import { useEffect, useRef, useState } from 'react';
import { HelpCircle, X } from 'lucide-react';

function clamp01(x) {
  const n = Number(x);
  if (Number.isNaN(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

/**
 * Одна строка признака: название слева, значение справа, рядом кнопка «?».
 *
 * Кнопка открывает меню с объяснением: откуда взялось значение, каким методом
 * посчитано, как читать уверенность и где метод ошибается. Меню закрывается
 * повторным кликом, кликом вне строки и по Esc.
 *
 * `children` — широкая часть под строкой (полоса тональности, график, цитаты):
 * она остаётся видимой, когда меню закрыто.
 */
export default function FeatureRow({
  label,
  value,
  confidence,
  note,
  explanation,
  children,
  wide = false,
}) {
  const [open, setOpen] = useState(false);
  const [placement, setPlacement] = useState({ side: 'below', maxHeight: null });
  const rootRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const onPointerDown = (event) => {
      if (rootRef.current && !rootRef.current.contains(event.target)) setOpen(false);
    };
    const onKeyDown = (event) => {
      if (event.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  // Меню раскрывается вниз, но у нижней кромки окна разворачивается вверх:
  // иначе объяснение последней строки уходит за экран и его не дочитать.
  // Меряем в обработчике клика, а не в эффекте: лишний ре-рендер не нужен.
  const toggleMenu = () => {
    if (open) {
      setOpen(false);
      return;
    }
    const rect = rootRef.current?.getBoundingClientRect();
    if (rect) {
      const spaceBelow = window.innerHeight - rect.bottom - 12;
      const spaceAbove = rect.top - 12;
      const side = spaceBelow < 260 && spaceAbove > spaceBelow ? 'above' : 'below';
      const space = side === 'above' ? spaceAbove : spaceBelow;
      setPlacement({ side, maxHeight: Math.max(180, Math.min(520, space)) });
    }
    setOpen(true);
  };


  const conf = confidence === undefined || confidence === null ? null : clamp01(confidence);
  const labelId = `feature-${String(label).replace(/[^a-zA-Zа-яА-Я0-9]+/g, '-')}`;

  return (
    <div className={`feature-row ${wide ? 'feature-row--wide' : ''}`} ref={rootRef}>
      <div className="feature-head">
        <div className="feature-label-wrap">
          <span className="feature-label" id={labelId}>
            {label}
          </span>
          {conf !== null && conf > 0 ? (
            <span className="confidence-pill">Уверенность {Math.round(conf * 100)}%</span>
          ) : null}
          {note ? <span className="feature-note">{note}</span> : null}
        </div>

        <div className="feature-value">{value ?? '—'}</div>

        {explanation ? (
          <button
            type="button"
            className={`feature-explain ${open ? 'is-open' : ''}`}
            onClick={toggleMenu}
            aria-expanded={open}
            aria-controls={`${labelId}-menu`}
            aria-label={`Как получено: ${label}`}
            title="Как это получено"
          >
            <HelpCircle size={16} />
          </button>
        ) : null}

        {open ? (
          <div
            className={`explain-menu explain-menu--${placement.side}`}
            id={`${labelId}-menu`}
            role="dialog"
            aria-label={`Объяснение: ${label}`}
            style={placement.maxHeight ? { maxHeight: `${placement.maxHeight}px` } : undefined}
          >
            <div className="explain-menu__head">
              <span>Как получено: {label}</span>
              <button
                type="button"
                className="explain-menu__close"
                onClick={() => setOpen(false)}
                aria-label="Закрыть объяснение"
              >
                <X size={14} />
              </button>
            </div>
            <div className="explain-menu__body">{explanation}</div>
          </div>
        ) : null}
      </div>

      {children ? <div className="feature-extra">{children}</div> : null}
    </div>
  );
}

/** Строка «показатель — значение» внутри меню объяснения. */
export function ExplainStat({ name, value }) {
  return (
    <div className="explain-stat">
      <span className="explain-stat__name">{name}</span>
      <span className="explain-stat__value">{value}</span>
    </div>
  );
}

/** Цитата-доказательство внутри меню. */
export function ExplainQuote({ text }) {
  if (!text) return null;
  return <div className="explain-quote">«{text}»</div>;
}
