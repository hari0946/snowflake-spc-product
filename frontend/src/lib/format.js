/** A readable number: at most about four significant figures, no exponent for ordinary sizes. null / undefined / non-finite -> null. */
export function num(v) {
  if (v === null || v === undefined || typeof v !== 'number' || !Number.isFinite(v)) return null;
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e7 || a < 1e-4) return v.toExponential(2).replace('-', '−');
  const decimals = a >= 1000 ? 0 : a >= 100 ? 1 : a >= 1 ? 2 : Math.min(6, 2 - Math.floor(Math.log10(a)));
  const s = v.toFixed(decimals).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
  return s.replace('-', '−');
}

export const pText = (p) => (num(p) === null ? null : p < 0.001 ? 'p < 0.001' : `p = ${p.toFixed(3)}`);

export function words(code) {
  if (!code) return null;
  const s = String(code).replace(/_/g, ' ').toLowerCase();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Joins the parts that exist with a middle dot; null when none exists. */
export const dot = (...parts) => parts.filter((x) => x !== null && x !== undefined).join(' · ') || null;

export const interval = (lo, hi) => (num(lo) === null || num(hi) === null ? null : `${num(lo)} to ${num(hi)}`);
