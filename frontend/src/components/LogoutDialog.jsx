import { useEffect, useRef } from 'react';
import Icon from './Icon.jsx';

/** "Log out of ordyn?" from the design reference. Focus stays inside it; Escape and "Stay logged in" close it. */
export default function LogoutDialog({ onStay, onLogOut }) {
  const box = useRef(null);
  useEffect(() => {
    const before = document.activeElement;
    box.current.querySelector('button').focus();
    return () => before?.focus?.();
  }, []);
  const keys = (e) => {
    if (e.key === 'Escape') { onStay(); return; }
    if (e.key !== 'Tab') return;
    const items = [...box.current.querySelectorAll('button')];
    const edge = e.shiftKey ? items[0] : items[items.length - 1];
    if (document.activeElement === edge) { e.preventDefault(); (e.shiftKey ? items[items.length - 1] : items[0]).focus(); }
  };
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[rgba(30,31,30,.55)] p-5 backdrop-blur-[5px]">
      <div ref={box} role="dialog" aria-modal="true" aria-labelledby="logout-title" aria-describedby="logout-text" onKeyDown={keys}
        className="auth-card w-full max-w-[390px] rounded-[26px_10px] border border-line bg-card px-7 py-[26px] text-center shadow-[0_40px_70px_-30px_rgba(0,0,0,.6)]">
        <div className="mx-auto mb-3.5 grid size-[58px] place-items-center rounded-[18px] bg-panel2 text-brand"><Icon name="logout" className="size-7" /></div>
        <h2 id="logout-title" className="m-0 mb-1.5 text-xl font-bold">Log out of ordyn?</h2>
        <p id="logout-text" className="m-0 mb-5 text-[13.5px] leading-relaxed text-mut">You will need to log in again to see your plant.</p>
        <div className="grid grid-cols-2 gap-2.5">
          <button type="button" onClick={onStay} className="min-h-11 rounded-full border border-line bg-card text-[13px] text-fg">Stay logged in</button>
          <button type="button" onClick={onLogOut} className="min-h-11 rounded-full border border-[#c9302a] bg-[#c9302a] text-[13px] text-white">Log out</button>
        </div>
      </div>
    </div>
  );
}
