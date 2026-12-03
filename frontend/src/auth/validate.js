// Form checks of the sign-in screens. The backend must repeat them when sign-in is built: a check in the browser protects nothing.
export const MIN_PASSWORD = 12;                    // the design: "Use at least 12 characters."

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const emailProblem = (email) => (!email.trim() ? 'Enter your work email.' : EMAIL.test(email.trim()) ? null : 'Enter an email address like name@company.com.');
const only = (problems) => Object.fromEntries(Object.entries(problems).filter(([, text]) => text));

export const checkLogin = ({ email, password }) => only({ email: emailProblem(email), password: password ? null : 'Enter your password.' });

export const checkCreate = ({ name, email, password, again }) => only({
  name: name.trim() ? null : 'Enter your full name.',
  email: emailProblem(email),
  password: password.length >= MIN_PASSWORD ? null : `Use at least ${MIN_PASSWORD} characters.`,
  again: !again ? 'Type the password again.' : again === password ? null : 'The two passwords are not the same.',
});
