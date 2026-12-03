export default function BrandMark({ className }) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" className={className}>
      <path d="M3 6H29M3 26H29" fill="none" stroke="#f58220" strokeWidth="2.6" strokeLinecap="round" />
      <path d="M5 19L12 13L19 18L27 12" fill="none" stroke="#2c2e2e" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="5" cy="19" r="3" fill="#2c2e2e" /><circle cx="12" cy="13" r="3" fill="#2c2e2e" /><circle cx="19" cy="18" r="3" fill="#2c2e2e" />
      <circle cx="27" cy="12" r="3.6" fill="#c9302a" />
    </svg>
  );
}
