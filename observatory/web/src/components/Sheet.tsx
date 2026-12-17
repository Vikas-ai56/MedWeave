import { useEffect, useRef, type ReactNode } from "react";

/** A slide-over panel: focus moves in, Escape closes, focus returns to where it was. */
export function Sheet({ title, kicker, onClose, children }: { title: ReactNode; kicker?: ReactNode; onClose: () => void; children: ReactNode }) {
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const before = document.activeElement as HTMLElement | null;
    panel.current?.focus();
    const key = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("keydown", key);
      before?.focus?.();
    };
  }, [onClose]);
  return (
    <>
      <div className="sheet-backdrop" onClick={onClose} aria-hidden />
      <div className="sheet" role="dialog" aria-modal="true" aria-label={typeof title === "string" ? title : undefined} tabIndex={-1} ref={panel}>
        <header>
          <div className="stack" style={{ gap: 6 }}>
            {kicker && <span className="label">{kicker}</span>}
            <h2>{title}</h2>
          </div>
          <button type="button" className="btn ghost icon" onClick={onClose} aria-label="Close">
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden>
              <path d="M2 2l10 10M12 2L2 12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
          </button>
        </header>
        <div className="body">{children}</div>
      </div>
    </>
  );
}
