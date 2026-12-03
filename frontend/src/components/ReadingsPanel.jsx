import { prettyUtc, toInput } from '../lib/time.js';

export const parameterLabel = (p) => `${p.tag || 'Unnamed parameter'} (ID ${p.param_id}) · machine ${p.machine_id ?? 'not set'}${p.uom ? ` · ${p.uom}` : ''}`;

function Field({ label, htmlFor, children, className = '' }) {
  return (
    <div className={`flex min-w-0 flex-col gap-1 ${className}`}>
      <label htmlFor={htmlFor} className="font-mono text-[11px] font-semibold uppercase tracking-[.07em] text-orange-ink">{label}</label>
      {children}
    </div>
  );
}

const control = 'min-h-[42px] w-full min-w-0 rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg disabled:opacity-60';

/** The readings the cards are calculated from (the reference's "readings being used" strip). */
export default function ReadingsPanel({ parameters, draft, product, error, dirty, onParameter, onProduct, onChange, onApply, onSaveLimits, saved, meta, progress }) {
  const selected = parameters.find((p) => p.param_id === draft.paramId);
  const products = selected?.products ?? [];
  const bounds = product ? { min: toInput(product.first_at), max: toInput(product.last_at, { roundUp: true }) } : null;
  return (
    <form aria-label="Readings used" noValidate onSubmit={(e) => { e.preventDefault(); onApply(); }}
      className="rounded-[14px] border border-t-4 border-line border-t-orange bg-card px-[18px] py-4">
      <div className="grid gap-3 min-[620px]:grid-cols-2 min-[1180px]:grid-cols-[minmax(0,2fr)_minmax(0,1fr)_minmax(0,1.25fr)_minmax(0,1.25fr)_96px_auto]">
        <Field label="Parameter" htmlFor="f-param">
          <select id="f-param" className={control} value={draft.paramId ?? ''} onChange={(e) => onParameter(Number(e.target.value))}>
            {parameters.map((p) => (
              <option key={p.param_id} value={p.param_id}>{parameterLabel(p)}{p.products.length ? '' : ' — no readings'}</option>
            ))}
          </select>
        </Field>
        <Field label="Product" htmlFor="f-product">
          <select id="f-product" className={control} value={draft.productId ?? ''} onChange={(e) => onProduct(e.target.value)} disabled={!products.some((x) => x.product_id !== null)}>
            {!products.some((x) => x.product_id !== null) && <option value="">No product</option>}
            {products.filter((x) => x.product_id !== null).map((x) => (
              <option key={x.product_id} value={x.product_id}>{x.product_id} ({x.n_readings} readings)</option>
            ))}
          </select>
        </Field>
        <Field label="Start (UTC)" htmlFor="f-start">
          <input id="f-start" type="datetime-local" step="1" className={control} value={draft.start} min={bounds?.min} max={bounds?.max} disabled={!bounds}
            aria-invalid={Boolean(error)} aria-describedby={error ? 'f-error' : undefined} onChange={(e) => onChange({ start: e.target.value })} />
        </Field>
        <Field label="End (UTC)" htmlFor="f-end">
          <input id="f-end" type="datetime-local" step="1" className={control} value={draft.end} min={bounds?.min} max={bounds?.max} disabled={!bounds}
            aria-invalid={Boolean(error)} aria-describedby={error ? 'f-error' : undefined} onChange={(e) => onChange({ end: e.target.value })} />
        </Field>
        <Field label="Group size" htmlFor="f-size">
          <input id="f-size" type="number" inputMode="numeric" min="2" max="25" className={control} value={draft.size} disabled={!bounds} onChange={(e) => onChange({ size: e.target.value })} />
        </Field>
        <div className="flex items-end">
          <button type="submit" disabled={!bounds}
            className={`min-h-[42px] w-full whitespace-nowrap rounded-full border px-5 text-[13px] disabled:opacity-50 ${dirty ? 'border-[#c9302a] bg-[#c9302a] text-white' : 'border-solid bg-solid text-white'}`}>
            Show results
          </button>
        </div>
      </div>
      <div className="mt-3 grid items-end gap-3 min-[620px]:grid-cols-[repeat(3,minmax(0,180px))_minmax(0,1fr)]">
        {[['lsl', 'Lower limit (LSL)'], ['usl', 'Upper limit (USL)'], ['target', 'Target']].map(([field, label]) => (
          <Field key={field} label={label} htmlFor={`f-${field}`}>
            <input id={`f-${field}`} type="text" inputMode="decimal" placeholder="your value" className={control} value={draft[field] ?? ''} disabled={!bounds} onChange={(e) => onChange({ [field]: e.target.value })} />
          </Field>
        ))}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pb-1">
          {onSaveLimits && <button type="button" onClick={onSaveLimits} className="rounded-full border border-orange bg-card px-4 py-2 text-[12px] font-bold text-orange-ink">Save limits…</button>}
          <p className="m-0 min-w-[220px] flex-1 text-[12px] leading-snug text-mut">Your product’s specification limits, for the capability results. Press Show results to try typed values without saving them. Save limits stores them in the database.</p>
        </div>
      </div>
      {saved && <p role="status" className="m-0 mt-2 text-[13px] font-semibold">{saved}</p>}
      {error && <p id="f-error" role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">{error}</p>}
      <div className="mt-2.5 flex flex-wrap justify-between gap-x-6 gap-y-1 text-[12.5px] text-mut">
        <span>
          {product
            ? `Available: ${prettyUtc(product.first_at)} to ${prettyUtc(product.last_at)} · ${product.n_readings} readings`
            : selected ? 'This parameter has no readings that can be selected.' : ''}
        </span>
        <span aria-live="polite">
          {progress?.loading ? `Calculating ${progress.done} of ${progress.total}…`
            : meta ? `Used ${meta.n_used} · excluded ${meta.n_excluded} · missing ${meta.n_null}` : ''}
        </span>
      </div>
    </form>
  );
}
