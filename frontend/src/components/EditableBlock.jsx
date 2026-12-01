import { useEffect, useRef } from 'react';

/** Простое текстовое поле документа: без HTML, только plain text. */
export default function EditableBlock({
  value,
  onChange,
  editing = false,
  as = 'div',
  className = '',
  placeholder = 'Добавьте текст…',
}) {
  const ref = useRef(null);
  const Tag = as;

  useEffect(() => {
    if (!ref.current || editing) return;
    if (ref.current.innerText !== String(value || '')) {
      ref.current.innerText = String(value || '');
    }
  }, [value, editing]);

  return (
    <Tag
      ref={ref}
      className={`${className}${editing ? ' is-editable' : ''}`}
      contentEditable={editing}
      suppressContentEditableWarning
      data-placeholder={placeholder}
      onBlur={(event) => {
        const next = String(event.currentTarget.innerText || '').replace(/\u00a0/g, ' ').trim();
        if (next !== value) onChange?.(next);
      }}
      onPaste={(event) => {
        event.preventDefault();
        const text = event.clipboardData?.getData('text/plain') || '';
        document.execCommand('insertText', false, text);
      }}
      onKeyDown={(event) => {
        if (event.key === 'Escape') event.currentTarget.blur();
      }}
    />
  );
}
