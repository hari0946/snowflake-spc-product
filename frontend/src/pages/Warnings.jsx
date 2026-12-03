// Warnings. Two parts: (1) the machine's STORED warnings, connected and read only; (2) the design's 19 rule explanations, each on ITS example readings,
// which are not warnings about the plant.
import { useState } from 'react';
import PreviewNote from '../components/PreviewNote.jsx';
import Viewer from '../charts/Viewer.jsx';
import RULES from '../charts/sample-rules.json';
import { RULE_GROUPS } from '../components/menu.js';
import StoredWarnings from '../warnings/StoredWarnings.jsx';

export default function Warnings({ group, search, onSearch, onTitle }) {
  const [open, setOpen] = useState(null);                  // the open rule: its detail view takes the whole page
  const title = useState(() => (name) => { setOpen(name); onTitle(name); })[0];
  return (
    <>
      <div className="contents [&[hidden]]:hidden" hidden={Boolean(open)}>
        <StoredWarnings />
        <h2 className="m-0 mt-2 text-xl font-bold">How each rule works</h2>
      </div>
      <PreviewNote>SAMPLE DATA, not connected. The rule pictures below use example readings from the design. These are not warnings about your plant.</PreviewNote>
      <Viewer items={RULES} groups={RULE_GROUPS} group={group} search={search} onSearch={onSearch} onTitle={title} noun="rule" backLabel="All rules" warnings />
    </>
  );
}
