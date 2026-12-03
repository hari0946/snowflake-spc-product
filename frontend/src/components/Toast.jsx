export default function Toast({ message }) {
  return (
    <div role="status" aria-live="polite"
      className={`fixed bottom-[calc(24px+env(safe-area-inset-bottom,0px))] left-1/2 z-20 max-w-[calc(100%-32px)] -translate-x-1/2 rounded-xl bg-solid px-5 py-3 font-bold text-white transition-[translate,visibility] duration-300 ${message ? 'visible translate-y-0' : 'invisible translate-y-40'}`}>
      {message}
    </div>
  );
}
