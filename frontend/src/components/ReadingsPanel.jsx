// Import two time helpers: one to show UTC time and one to fill a date box.
import { prettyUtc, toInput } from '../lib/time.js';

// Export parameterLabel, which writes a parameter as "tag (ID n) · machine X · unit".
export const parameterLabel = (p) => `${p.tag || 'Unnamed parameter'} (ID ${p.param_id}) · machine ${p.machine_id ?? 'not set'}${p.uom ? ` · ${p.uom}` : ''}`;

// Define Field, a small labelled box that wraps one form control.
function Field({ label, htmlFor, children, className = '' }) {
  // Return the field.
  return (
    // Draw the column that holds the label and the control.
    <div className={`flex min-w-0 flex-col gap-1 ${className}`}>
      {/* Draw the label linked to the control by its id. */}
      <label htmlFor={htmlFor} className="font-mono text-[11px] font-semibold uppercase tracking-[.07em] text-orange-ink">{label}</label>
      {/* Show the control that was passed inside. */}
      {children}
    </div>
  );
}

// Define the CSS classes shared by the form controls.
const control = 'min-h-[42px] w-full min-w-0 rounded-[10px] border border-line bg-card px-3 text-[13px] text-fg disabled:opacity-60';

/** The readings the cards are calculated from (the reference's "readings being used" strip). */
// Define ReadingsPanel, the form where the person picks parameter, product, dates and group size.
export default function ReadingsPanel({ parameters, draft, product, error, dirty, onParameter, onProduct, onChange, onApply, onSaveLimits, saved, meta, progress }) {
  // Find the parameter that is currently selected.
  const selected = parameters.find((p) => p.param_id === draft.paramId);
  // Get its products, or an empty list.
  const products = selected?.products ?? [];
  // Work out the earliest and latest allowed times from the chosen product, or null when there is none.
  const bounds = product ? { min: toInput(product.first_at), max: toInput(product.last_at, { roundUp: true }) } : null;
  // Return the form.
  return (
    // Draw the form; sending it asks for the results to be drawn without reloading the page.
    <form aria-label="Readings used" noValidate onSubmit={(e) => { e.preventDefault(); onApply(); }}
      // Style the form box.
      className="rounded-[14px] border border-t-4 border-line border-t-orange bg-card px-[18px] py-4">
      {/* Draw the grid that holds the first row of controls. */}
      <div className="grid gap-3 min-[620px]:grid-cols-2 min-[1180px]:grid-cols-[minmax(0,2fr)_minmax(0,1fr)_minmax(0,1.25fr)_minmax(0,1.25fr)_96px_auto]">
        {/* Draw the Parameter field. */}
        <Field label="Parameter" htmlFor="f-param">
          {/* Draw the parameter drop-down; choosing an item tells the parent which one. */}
          <select id="f-param" className={control} value={draft.paramId ?? ''} onChange={(e) => onParameter(Number(e.target.value))}>
            {/* Go through all parameters. */}
            {parameters.map((p) => (
              // Draw one option with its label, adding " — no readings" when it has none.
              <option key={p.param_id} value={p.param_id}>{parameterLabel(p)}{p.products.length ? '' : ' — no readings'}</option>
            ))}
          </select>
        </Field>
        {/* Draw the Product field. */}
        <Field label="Product" htmlFor="f-product">
          {/* Draw the product drop-down, disabled when there is no product to choose. */}
          <select id="f-product" className={control} value={draft.productId ?? ''} onChange={(e) => onProduct(e.target.value)} disabled={!products.some((x) => x.product_id !== null)}>
            {/* If there is no product, show a "No product" option. */}
            {!products.some((x) => x.product_id !== null) && <option value="">No product</option>}
            {/* Go through the products that have an id. */}
            {products.filter((x) => x.product_id !== null).map((x) => (
              // Draw one option with the product id and its number of readings.
              <option key={x.product_id} value={x.product_id}>{x.product_id} ({x.n_readings} readings)</option>
            ))}
          </select>
        </Field>
        {/* Draw the Start field. */}
        <Field label="Start (UTC)" htmlFor="f-start">
          {/* Draw the start date box, limited to the available readings. */}
          <input id="f-start" type="datetime-local" step="1" className={control} value={draft.start} min={bounds?.min} max={bounds?.max} disabled={!bounds}
            // Mark it invalid when there is an error and tell the parent when it changes.
            aria-invalid={Boolean(error)} aria-describedby={error ? 'f-error' : undefined} onChange={(e) => onChange({ start: e.target.value })} />
        </Field>
        {/* Draw the End field. */}
        <Field label="End (UTC)" htmlFor="f-end">
          {/* Draw the end date box, limited to the available readings. */}
          <input id="f-end" type="datetime-local" step="1" className={control} value={draft.end} min={bounds?.min} max={bounds?.max} disabled={!bounds}
            // Mark it invalid when there is an error and tell the parent when it changes.
            aria-invalid={Boolean(error)} aria-describedby={error ? 'f-error' : undefined} onChange={(e) => onChange({ end: e.target.value })} />
        </Field>
        {/* Draw the Group size field. */}
        <Field label="Group size" htmlFor="f-size">
          {/* Draw the number box (2 to 25) for the group size. */}
          <input id="f-size" type="number" inputMode="numeric" min="2" max="25" className={control} value={draft.size} disabled={!bounds} onChange={(e) => onChange({ size: e.target.value })} />
        </Field>
        {/* Draw the box that holds the button. */}
        <div className="flex items-end">
          {/* Draw the "Show results" button, disabled when there is no data. */}
          <button type="submit" disabled={!bounds}
            // Style the button; it turns red when the form has changes that are not yet shown.
            className={`min-h-[42px] w-full whitespace-nowrap rounded-full border px-5 text-[13px] disabled:opacity-50 ${dirty ? 'border-[#c9302a] bg-[#c9302a] text-white' : 'border-solid bg-solid text-white'}`}>
            Show results
          </button>
        </div>
      </div>
      {/* Draw the second row of controls (the specification limits). */}
      <div className="mt-3 grid items-end gap-3 min-[620px]:grid-cols-[repeat(3,minmax(0,180px))_minmax(0,1fr)]">
        {/* Go through the three limit boxes: lower limit, upper limit and target. */}
        {[['lsl', 'Lower limit (LSL)'], ['usl', 'Upper limit (USL)'], ['target', 'Target']].map(([field, label]) => (
          // Draw the field for one limit.
          <Field key={field} label={label} htmlFor={`f-${field}`}>
            {/* Draw the text box for the limit, where the person types their own value. */}
            <input id={`f-${field}`} type="text" inputMode="decimal" placeholder="your value" className={control} value={draft[field] ?? ''} disabled={!bounds} onChange={(e) => onChange({ [field]: e.target.value })} />
          </Field>
        ))}
        {/* Draw the area with the save button and the help text. */}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pb-1">
          {/* If saving is allowed, show the "Save limits…" button. */}
          {onSaveLimits && <button type="button" onClick={onSaveLimits} className="rounded-full border border-orange bg-card px-4 py-2 text-[12px] font-bold text-orange-ink">Save limits…</button>}
          {/* Explain what the limit boxes are for and what Save limits does. */}
          <p className="m-0 min-w-[220px] flex-1 text-[12px] leading-snug text-mut">Your product’s specification limits, for the capability results. Press Show results to try typed values without saving them. Save limits stores them in the database.</p>
        </div>
      </div>
      {/* If there is a "saved" message, show it. */}
      {saved && <p role="status" className="m-0 mt-2 text-[13px] font-semibold">{saved}</p>}
      {/* If there is an error, show it as an alert. */}
      {error && <p id="f-error" role="alert" className="m-0 mt-2 text-[13px] font-semibold text-bad">{error}</p>}
      {/* Draw the line of information under the form. */}
      <div className="mt-2.5 flex flex-wrap justify-between gap-x-6 gap-y-1 text-[12.5px] text-mut">
        {/* Draw the left part. */}
        <span>
          {/* Check whether a product is selected. */}
          {product
            // If so, show the available time range and number of readings.
            ? `Available: ${prettyUtc(product.first_at)} to ${prettyUtc(product.last_at)} · ${product.n_readings} readings`
            // Otherwise show a message that the parameter has no readings, or nothing.
            : selected ? 'This parameter has no readings that can be selected.' : ''}
        </span>
        {/* Draw the right part, announced politely to screen readers. */}
        <span aria-live="polite">
          {/* While calculating, show how many are done out of the total. */}
          {progress?.loading ? `Calculating ${progress.done} of ${progress.total}…`
            // Otherwise show how many readings were used, excluded and missing.
            : meta ? `Used ${meta.n_used} · excluded ${meta.n_excluded} · missing ${meta.n_null}` : ''}
        </span>
      </div>
    </form>
  );
}
