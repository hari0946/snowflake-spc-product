// Menu of the design reference. Only the Statistics pages are built; every other entry says so when chosen.
export const STAT_GROUPS = [
  ['A', 'Basic statistics', 22], ['B', 'Subgroups and constants', 10], ['F', 'Several parameters together', 2], ['G', 'Capability and performance', 24],
  ['H', 'Distribution, normality and outliers', 16], ['I', 'Comparing groups and relationships', 19], ['J', 'Measurement system', 8],
  ['K', 'Detection speed and risk', 6], ['L', 'Sampling, reliability, plant metrics, experiments', 10],
];

export const GROUP_NAME = Object.fromEntries(STAT_GROUPS.map(([k, n]) => [k, n]));

export const GROUP_COLOUR = { A: '#c9302a', B: '#f58220', F: '#2c2e2d', G: '#a89a90', H: '#c9302a', I: '#f58220', J: '#2c2e2d', K: '#a89a90', L: '#c9302a' };

export const LATER_TOP = [
  { title: 'Overview', items: [['Plant health', null, 'plant']] },
  { title: 'Data', items: [['Upload CSV', null, 'upload']] },
];

export const CHART_GROUPS = [['limits', 'Control limit types'], ['meas', 'Measurements'], ['memory', 'Charts that remember (EWMA, CUSUM)'], ['counts', 'Counts'],
  ['multi', 'Several measurements together'], ['shape', 'Data shape'], ['other', 'Pareto, gauge and sampling']];

export const RULE_GROUPS = [['r-we', 'Western Electric and Nelson'], ['r-aiag', 'AIAG'], ['r-lab', 'Westgard (lab)'], ['r-other', 'Other signals']];

export const LATER = [
  { title: 'Charts', items: [['All charts', 57, 'c-all'], ['Control limit types', 3, 'c-limits'], ['Measurements', 22, 'c-meas'], ['Charts that remember (EWMA, CUSUM)', 8, 'c-memory'],
    ['Counts', 11, 'c-counts'], ['Several measurements together', 6, 'c-multi'], ['Data shape', 4, 'c-shape'], ['Pareto, gauge and sampling', 3, 'c-other']] },
  { title: 'Warnings', items: [['All rules', 19, 'Warnings'], ['Western Electric and Nelson', 9, 'r-we'], ['AIAG', 2, 'r-aiag'], ['Westgard (lab)', 5, 'r-lab'], ['Other signals', 3, 'r-other']] },
  { title: 'Account', items: [['Log out', null, 'logout']] },
  { title: 'More', items: [['Quality fit', null, 'Quality fit'], ['Measuring tools', null, 'Measuring tools'], ['History', null, 'History']] },
];
