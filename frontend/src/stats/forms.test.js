import { describe, expect, it } from 'vitest';
import { CARDS } from './cards.js';
import { FORMS, readForm } from './forms.js';

describe('calculator forms', () => {
  it('belong to cards that this page cannot fill from readings', () => {
    for (const name of Object.keys(FORMS)) {
      const card = CARDS.find((c) => c.name === name);
      expect([name, card?.needs !== undefined || name === 'Dixon\'s Q test']).toEqual([name, true]);      // Dixon: a shorter range of its own
    }
  });
  it('start empty: nothing can be sent until every needed box is typed', () => {
    for (const [name, form] of Object.entries(FORMS)) {
      for (const field of form.fields) {
        expect([name, 'value' in field || 'default' in field]).toEqual([name, false]);
        if (field.init) expect(['param', 'from', 'to', 'machine']).toContain(field.init);          // only the page's own selection may be filled in
      }
      expect([name, readForm(form, {}).problem]).toEqual([name, expect.stringMatching(/^Enter: /)]);
    }
  });
  it('send only what was typed, as numbers', () => {
    const form = FORMS['Chance an X-bar chart detects a shift'];
    expect(readForm(form, { n: '5', shift_sigma: '1.5', L: '' })).toEqual({ values: { n: 5, shift_sigma: 1.5 } });
    expect(readForm(form, { n: '2.5', shift_sigma: '1' }).problem).toMatch(/whole number/);
    expect(readForm(form, { n: '5', shift_sigma: 'abc' }).problem).toMatch(/a number/);
    expect(readForm(FORMS['Weibull reliability'], { failures: '10, 20 30' }).values).toEqual({ failures: [10, 20, 30] });
    expect(readForm(FORMS['Response surface model'], { x: '-1,-1\n1,1', y: '1,2' }).values.x).toEqual([[-1, -1], [1, 1]]);
    expect(readForm(FORMS['Measurement uncertainty'], { sources: 'ruler, b, 0.01, rectangular' }).values.sources)
      .toEqual([{ source: 'ruler', type: 'B', value: 0.01, distribution: 'rectangular' }]);
    expect(readForm(FORMS['Measurement uncertainty'], { sources: 'ruler, C, 1' }).problem).toMatch(/Check this line/);
  });
  it('send a cost only for the boxes that were filled', () => {
    const form = FORMS['Cost of poor quality'];
    expect(form.request(readForm(form, { period: '2026-01', internal_failure: '100' }).values).body)
      .toEqual({ entries: [{ period: '2026-01', category: 'internal_failure', amount: 100 }] });
  });
});
