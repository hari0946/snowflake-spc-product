import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import AuthGate from './auth/AuthGate.jsx';
import './index.css';

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <AuthGate>{({ user, onLogOut }) => <App user={user} onLogOut={onLogOut} />}</AuthGate>
  </StrictMode>,
);
