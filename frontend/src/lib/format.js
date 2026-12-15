/** A readable number: at most about four significant figures, no exponent for ordinary sizes. null / undefined / non-finite -> null. */
// Export num, which turns a number into readable text.
export function num(v) {
  // Return null for anything that is not a normal finite number.
  if (v === null || v === undefined || typeof v !== 'number' || !Number.isFinite(v)) return null;
  // Return "0" for zero.
  if (v === 0) return '0';
  // Take the size of the number without its sign.
  const a = Math.abs(v);
  // For very large or very tiny numbers, use exponent form with two digits and a proper minus sign.
  if (a >= 1e7 || a < 1e-4) return v.toExponential(2).replace('-', '−');
  // Choose how many decimals to show: fewer for big numbers, more for small ones, at most 6.
  const decimals = a >= 1000 ? 0 : a >= 100 ? 1 : a >= 1 ? 2 : Math.min(6, 2 - Math.floor(Math.log10(a)));
  // Round to those decimals and remove trailing zeros and a dangling dot.
  const s = v.toFixed(decimals).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
  // Return the text with a proper minus sign.
  return s.replace('-', '−');
}

// Export pText, which writes a p-value as "p < 0.001" or "p = 0.123", or null when it is not a number.
export const pText = (p) => (num(p) === null ? null : p < 0.001 ? 'p < 0.001' : `p = ${p.toFixed(3)}`);

// Export words, which turns a code like "NOT_RECORDED" into "Not recorded".
export function words(code) {
  // Return null when there is no code.
  if (!code) return null;
  // Replace underscores with spaces and make everything lower case.
  const s = String(code).replace(/_/g, ' ').toLowerCase();
  // Make the first letter a capital and return the text.
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Joins the parts that exist with a middle dot; null when none exists. */
// Export dot, which joins the parts that exist with " · " and returns null when none exist.
export const dot = (...parts) => parts.filter((x) => x !== null && x !== undefined).join(' · ') || null;

// Export interval, which writes a range like "1 to 5" or null when an end is missing.
export const interval = (lo, hi) => (num(lo) === null || num(hi) === null ? null : `${num(lo)} to ${num(hi)}`);
