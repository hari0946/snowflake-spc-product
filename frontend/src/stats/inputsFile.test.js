import { describe, expect, it } from 'vitest';
import { CARDS } from './cards.js';
import { FORMS, readForm } from './forms.js';
import { LIMITS_CARD, blankFile, parseCsv, readInputs } from './inputsFile.js';
import { plan } from './useInputCards.js';
import { looksLikeCardSheet } from '../upload/CardSheet.jsx';

const PARAMETERS = [{ param_id: 5, tag: 'FILL', machine_id: 'M1', products: [] }, { param_id: 6, tag: 'TEMP', machine_id: 'M1', products: [] }, { param_id: 7, tag: 'TEMP', machine_id: 'M2', products: [] }];
const CONTEXT = { parameters: PARAMETERS, draft: { paramId: 5, start: '2026-01-01T08:00:00', end: '2026-01-01T09:00:00' }, machine: 'M1' };
const file = (...rows) => ['CARD,FIELD,VALUE', ...rows].join('\r\n');

describe('the blank inputs file', () => {
  const rows = parseCsv(blankFile(CARDS.map((c) => c.name)));
  it('lists every box of every input card with an EMPTY value', () => {
    expect(rows[0]).toEqual(['CARD', 'FIELD', 'VALUE', 'NEEDED', 'WHAT TO WRITE']);
    const boxes = Object.entries(FORMS).flatMap(([name, form]) => form.fields.map((x) => `${name}|${x.name}`));
    expect(rows.slice(1).filter((r) => r[0] !== LIMITS_CARD).map((r) => `${r[0]}|${r[1]}`).sort()).toEqual(boxes.sort());
    expect(rows.slice(1).filter((r) => r[2] !== '')).toEqual([]);
  });
  it('loaded unfilled, asks for nothing', () => {
    expect(readInputs(blankFile(CARDS.map((c) => c.name)), CONTEXT)).toEqual({ limits: {}, limitsFor: null, namesOwner: false, cards: [], problems: [], filled: 0, blank: Object.keys(FORMS).length });
  });
});

describe('a filled inputs file', () => {
  it('reads one card per set of rows, joining the rows of a table, and uses the page selection for empty selection boxes', () => {
    const read = readInputs(file('OEE,planned_min,480', 'OEE,run_min,', 'Chi-square test of independence,table,"30,10"', 'Chi-square test of independence,table,"15,25"',
      'One-sample t-test,mu0,50', `${LIMITS_CARD},usl,55`), CONTEXT);
    expect(read.limits).toEqual({ usl: '55' });
    expect(read.cards.map((c) => c.name)).toEqual(['OEE', 'Chi-square test of independence', 'One-sample t-test']);
    expect(readForm(FORMS['Chi-square test of independence'], read.cards[1].typed).values.table).toEqual([[30, 10], [15, 25]]);
    expect(read.cards[2].typed).toEqual({ param_id: '5', from: '2026-01-01T08:00:00', to: '2026-01-01T09:00:00', mu0: '50' });
    expect(readForm(FORMS.OEE, read.cards[0].typed).problem).toMatch(/^Enter: /);          // the unfilled boxes are asked for, never filled in
  });
  it('accepts tags, dates with a space and choice labels, and refuses what it cannot read for certain', () => {
    const ok = readInputs(file('Pearson correlation,param_y,FILL', 'Pearson correlation,from,2026-01-02 08:00', 'Capability for count data,model,Defects'), CONTEXT);
    expect(ok.cards[0].typed).toMatchObject({ param_y: '5', from: '2026-01-02T08:00:00' });
    expect(ok.cards[1].typed.model).toBe('poisson');
    const bad = readInputs(file('Pearson correlation,param_y,TEMP', 'One-sample t-test,from,02-01-2026 08:00', 'OEE,run_min,1', 'OEE,run_min,2', 'Capability for count data,model,often',
      'No such card,x,1', 'OEE,colour,red', `${LIMITS_CARD},lsl,low`), CONTEXT);
    expect(bad.cards).toEqual([]);
    const said = bad.problems.map((p) => `${p.card}: ${p.text}`).join('\n');
    for (const words of [/tag of 2 parameters/, /YYYY-MM-DD/, /more than one row/, /write one of/, /No such card \/ x/, /OEE \/ colour/, /lsl must be one number/]) expect(said).toMatch(words);
  });
  it('refuses a file without the three columns, such as a readings file', () => {
    expect(readInputs('MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T,2026-01-01,1,192', CONTEXT).error).toMatch(/not an inputs file/);
  });
  it('reads quoted cells with commas, quotes and line breaks', () => {
    expect(parseCsv('a,"b,c","say ""hi""","two\nlines"\r\n')).toEqual([['a', 'b,c', 'say "hi"', 'two\nlines']]);
  });
});

describe('limits in the sheet', () => {
  it('belong to the parameter the sheet names, by tag or ID', () => {
    const read = readInputs(file(`${LIMITS_CARD},parameter,FILL`, `${LIMITS_CARD},lsl,45`), CONTEXT);
    expect([read.limits, read.limitsFor, read.namesOwner, read.filled]).toEqual([{ lsl: '45' }, 5, true, 2]);
    const unknown = readInputs(file(`${LIMITS_CARD},parameter,TEMP`, `${LIMITS_CARD},lsl,45`), CONTEXT);        // two parameters have this tag
    expect([unknown.limitsFor, unknown.namesOwner]).toEqual([null, true]);                                  // so they are applied to none
    expect(unknown.problems[0].text).toMatch(/tag of 2/);
  });
  it('are not used, and say so, when nothing says which parameter they are for', () => {
    const todo = plan({ name: 'a.csv', text: file(`${LIMITS_CARD},lsl,45`) }, CONTEXT);
    expect(todo.problems.map((p) => p.text).join(' ')).toMatch(/does not say which parameter/);
    expect(plan({ name: 'a.csv', paramId: 5, text: file(`${LIMITS_CARD},lsl,45`) }, CONTEXT).problems).toEqual([]);
  });
});

describe('a sheet dropped on the Upload page', () => {
  it('is told apart from a readings file, so that it is never uploaded as readings', () => {
    expect(looksLikeCardSheet('﻿CARD,FIELD,VALUE,NEEDED\r\nOEE,run_min,1')).toBe(true);
    expect(looksLikeCardSheet('MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T,2026-01-01,1,192')).toBe(false);
  });
});
