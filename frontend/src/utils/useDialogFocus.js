import { useEffect, useRef } from 'react';

const FOCUSABLE = 'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

/** Удерживает фокус в открытом меню/диалоге и возвращает его при закрытии. */
export default function useDialogFocus(active, containerRef, onClose, returnFocusRef = null) {
  const closeRef = useRef(onClose);
  useEffect(() => {
    closeRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    if (!active) return undefined;
    const previous = document.activeElement;
    const returnTarget = returnFocusRef?.current || previous;
    const container = containerRef.current;
    const frame = window.requestAnimationFrame(() => {
      const preferred = container?.querySelector('[data-modal-close]');
      const first = container?.querySelector(FOCUSABLE);
      (preferred || first || container)?.focus?.();
    });

    const onKeyDown = (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        closeRef.current?.();
        return;
      }
      if (event.key !== 'Tab' || !container) return;
      const items = Array.from(container.querySelectorAll(FOCUSABLE))
        .filter((element) => element.tabIndex >= 0 && !element.hasAttribute('hidden'));
      if (!items.length) {
        event.preventDefault();
        container.focus?.();
        return;
      }
      const first = items[0];
      const last = items[items.length - 1];
      if (event.shiftKey && (document.activeElement === first || !container.contains(document.activeElement))) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && (document.activeElement === last || !container.contains(document.activeElement))) {
        event.preventDefault();
        first.focus();
      }
    };

    document.addEventListener('keydown', onKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener('keydown', onKeyDown);
      if (returnTarget?.isConnected) returnTarget.focus?.();
    };
  }, [active, containerRef, returnFocusRef]);
}
