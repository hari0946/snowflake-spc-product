// Form checks of the sign-in screens. The backend must repeat them when sign-in is built: a check in the browser protects nothing.
// Export the minimum password length (12 characters) that the design asks for.
export const MIN_PASSWORD = 12;                    // the design: "Use at least 12 characters."

// Define the pattern an email must match: some text, an @ sign, more text, a dot and more text, with no spaces.
const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
// Define a function that returns a message for a bad email, or null when the email is fine.
const emailProblem = (email) => (!email.trim() ? 'Enter your work email.' : EMAIL.test(email.trim()) ? null : 'Enter an email address like name@company.com.');
// Define a helper that keeps only the fields that have a problem message and drops the empty ones.
const only = (problems) => Object.fromEntries(Object.entries(problems).filter(([, text]) => text));

// Export checkLogin, which checks the log-in form: the email and that a password was typed.
export const checkLogin = ({ email, password }) => only({ email: emailProblem(email), password: password ? null : 'Enter your password.' });

// Export checkCreate, which checks the create-account form.
export const checkCreate = ({ name, email, password, again }) => only({
  // The name must not be empty.
  name: name.trim() ? null : 'Enter your full name.',
  // The email must pass the email check.
  email: emailProblem(email),
  // The password must be at least the minimum length.
  password: password.length >= MIN_PASSWORD ? null : `Use at least ${MIN_PASSWORD} characters.`,
  // The second password box must be filled in and match the first one.
  again: !again ? 'Type the password again.' : again === password ? null : 'The two passwords are not the same.',
});
