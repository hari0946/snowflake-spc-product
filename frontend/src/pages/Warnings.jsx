// Warnings. Two parts: (1) the machine's STORED warnings, connected and read only; (2) the design's 19 rule explanations, each on ITS example readings,
// which are not warnings about the plant.
// Import React state.
import { useState } from 'react';
// Import the note shown on screens that use sample data.
import PreviewNote from '../components/PreviewNote.jsx';
// Import Viewer, the component that lists and opens items.
import Viewer from '../charts/Viewer.jsx';
// Import RULES, the sample rule pictures.
import RULES from '../charts/sample-rules.json';
// Import the list of rule groups.
import { RULE_GROUPS } from '../components/menu.js';
// Import StoredWarnings, the list of real stored warnings.
import StoredWarnings from '../warnings/StoredWarnings.jsx';

// Define the Warnings page; it receives the group, search text and callbacks.
export default function Warnings({ group, search, onSearch, onTitle }) {
  // Store which rule is open; an open rule takes the whole page.
  const [open, setOpen] = useState(null);                  // the open rule: its detail view takes the whole page
  // Create a function that remembers the open rule and tells the banner its title.
  const title = useState(() => (name) => { setOpen(name); onTitle(name); })[0];
  // Return the page.
  return (
    // Open an empty wrapper so several elements can be returned.
    <>
      {/* Draw a section that is hidden while a rule is open. */}
      <div className="contents [&[hidden]]:hidden" hidden={Boolean(open)}>
        {/* Draw the stored warnings from the backend. */}
        <StoredWarnings />
        {/* Draw the heading "How each rule works". */}
        <h2 className="m-0 mt-2 text-xl font-bold">How each rule works</h2>
      </div>
      {/* Show a note that the rule pictures below use made-up sample data. */}
      <PreviewNote>SAMPLE DATA, not connected. The rule pictures below use example readings from the design. These are not warnings about your plant.</PreviewNote>
      {/* Draw the rule viewer with the sample rules, the groups, the search box and the title callback. */}
      <Viewer items={RULES} groups={RULE_GROUPS} group={group} search={search} onSearch={onSearch} onTitle={title} noun="rule" backLabel="All rules" warnings />
    </>
  );
}
