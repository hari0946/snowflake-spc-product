/** Shown on every screen that is built but not yet connected to the backend. */
export default function PreviewNote({ children, className = '' }) {
  return (
    <p role="note" className={`m-0 rounded-[12px] border border-dashed border-orange bg-card px-3.5 py-2 text-[12.5px] font-semibold text-orange-ink ${className}`}>
      {children}
    </p>
  );
}
