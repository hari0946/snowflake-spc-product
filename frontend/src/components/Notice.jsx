export default function Notice({ tone = 'info', title, children, action }) {
  const error = tone === 'error';
  return (
    <div role={error ? 'alert' : 'status'}
      className={`flex flex-wrap items-center justify-between gap-3 rounded-[14px] border px-[18px] py-3.5 ${error ? 'border-bad bg-card' : 'border-dashed border-line bg-card'}`}>
      <div className="min-w-0">
        <b className={`block font-display text-[14px] font-semibold ${error ? 'text-bad' : ''}`}>{title}</b>
        {children && <span className="block text-[13px] text-mut [overflow-wrap:anywhere]">{children}</span>}
      </div>
      {action}
    </div>
  );
}
