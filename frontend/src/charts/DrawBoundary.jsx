import { Component } from 'react';

/** If one drawing fails, only that drawing is replaced by a message: the rest of the page keeps working. */
export default class DrawBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) return <p role="alert" className="m-0 py-3 text-[13px] font-semibold text-bad">This chart could not be drawn. Its numbers are not shown, so do not take this as “no signal”.</p>;
    return this.props.children;
  }
}
