// Import Component, the base class for React components that can catch drawing errors.
import { Component } from 'react';

/** If one drawing fails, only that drawing is replaced by a message: the rest of the page keeps working. */
// Define DrawBoundary, a wrapper that catches a failure in the drawing inside it.
export default class DrawBoundary extends Component {
  // Run when the wrapper is created; it receives the props.
  constructor(props) {
    // Pass the props to the parent class so React sets them up.
    super(props);
    // Start with "failed" set to false because nothing has gone wrong yet.
    this.state = { failed: false };
  }

  // React calls this when something inside the wrapper fails while drawing.
  static getDerivedStateFromError() {
    // Record that a failure happened so render() shows a message instead.
    return { failed: true };
  }

  // Define render(), which decides what to show.
  render() {
    // If the drawing failed, show a clear message that the chart could not be drawn and must not be read as "no signal".
    if (this.state.failed) return <p role="alert" className="m-0 py-3 text-[13px] font-semibold text-bad">This chart could not be drawn. Its numbers are not shown, so do not take this as “no signal”.</p>;
    // Otherwise show the drawing that was passed inside the wrapper.
    return this.props.children;
  }
}
