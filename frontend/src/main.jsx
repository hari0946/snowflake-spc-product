// Import StrictMode, a React helper that warns about risky code while the app is being developed.
import { StrictMode } from 'react';
// Import createRoot, the function that lets React draw the app inside one element of the web page.
import { createRoot } from 'react-dom/client';
// Import App, the main component that holds the whole screen a logged-in person sees.
import App from './App.jsx';
// Import AuthGate, the wrapper that shows the log-in screens until the backend says who the person is.
import AuthGate from './auth/AuthGate.jsx';
// Import the global stylesheet so its styles apply to the whole page.
import './index.css';

// Find the page element with id "root" and tell React to draw the app inside it.
createRoot(document.getElementById('root')).render(
  // Wrap the app in StrictMode so React reports mistakes during development.
  <StrictMode>
    {/* AuthGate calls this function once the person is logged in, and it draws App with the user and the log-out action. */}
    <AuthGate>{({ user, onLogOut }) => <App user={user} onLogOut={onLogOut} />}</AuthGate>
  {/* Close the StrictMode wrapper that was opened above. */}
  </StrictMode>,
);
