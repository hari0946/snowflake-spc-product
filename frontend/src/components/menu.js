// Menu of the design reference. Only the Statistics pages are built; every other entry says so when chosen.
// Export STAT_GROUPS, the list of statistics groups shown in the menu.
export const STAT_GROUPS = [
  // Each group is written as [letter, name, number of cards]; these are groups A, B, F and G.
  ['A', 'Basic statistics', 22], ['B', 'Subgroups and constants', 10], ['F', 'Several parameters together', 2], ['G', 'Capability and performance', 24],
  // These are groups H, I and J.
  ['H', 'Distribution, normality and outliers', 16], ['I', 'Comparing groups and relationships', 19], ['J', 'Measurement system', 8],
  // These are groups K and L.
  ['K', 'Detection speed and risk', 6], ['L', 'Sampling, reliability, plant metrics, experiments', 10],
];

// Export GROUP_NAME, a lookup that turns a group letter into its name.
export const GROUP_NAME = Object.fromEntries(STAT_GROUPS.map(([k, n]) => [k, n]));

// Export GROUP_COLOUR, the colour used on the left edge of the cards of each group.
export const GROUP_COLOUR = { A: '#c9302a', B: '#f58220', F: '#2c2e2d', G: '#a89a90', H: '#c9302a', I: '#f58220', J: '#2c2e2d', K: '#a89a90', L: '#c9302a' };

// Export LATER_TOP, the menu sections shown above the statistics list.
export const LATER_TOP = [
  // The Overview section holds the Plant health entry.
  { title: 'Overview', items: [['Plant health', null, 'plant']] },
  // The Data section holds the Upload CSV entry.
  { title: 'Data', items: [['Upload CSV', null, 'upload']] },
];

// Export CHART_GROUPS, the chart groups as [key, name] pairs (the first four).
export const CHART_GROUPS = [['limits', 'Control limit types'], ['meas', 'Measurements'], ['memory', 'Charts that remember (EWMA, CUSUM)'], ['counts', 'Counts'],
  // The rest of the chart groups.
  ['multi', 'Several measurements together'], ['shape', 'Data shape'], ['other', 'Pareto, gauge and sampling']];

// Export RULE_GROUPS, the warning-rule groups as [key, name] pairs.
export const RULE_GROUPS = [['r-we', 'Western Electric and Nelson'], ['r-aiag', 'AIAG'], ['r-lab', 'Westgard (lab)'], ['r-other', 'Other signals']];

// Export LATER, the menu sections shown below the statistics list.
export const LATER = [
  // The Charts section: the All charts entry and the first chart groups, each with its count and icon.
  { title: 'Charts', items: [['All charts', 57, 'c-all'], ['Control limit types', 3, 'c-limits'], ['Measurements', 22, 'c-meas'], ['Charts that remember (EWMA, CUSUM)', 8, 'c-memory'],
    // The remaining chart groups of the Charts section.
    ['Counts', 11, 'c-counts'], ['Several measurements together', 6, 'c-multi'], ['Data shape', 4, 'c-shape'], ['Pareto, gauge and sampling', 3, 'c-other']] },
  // The Warnings section: the All rules entry and the four rule groups.
  { title: 'Warnings', items: [['All rules', 19, 'Warnings'], ['Western Electric and Nelson', 9, 'r-we'], ['AIAG', 2, 'r-aiag'], ['Westgard (lab)', 5, 'r-lab'], ['Other signals', 3, 'r-other']] },
  // The Account section holds the Log out entry.
  { title: 'Account', items: [['Log out', null, 'logout']] },
  // The More section holds the entries for pages that are not built yet.
  { title: 'More', items: [['Quality fit', null, 'Quality fit'], ['Measuring tools', null, 'Measuring tools'], ['History', null, 'History']] },
];
