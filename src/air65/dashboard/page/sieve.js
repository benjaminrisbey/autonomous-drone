// Which of many are shown, by what was ticked and by how far their numbers may go. Runs and Flights
// both sift with it. What was chosen is kept as short text, so that it can stand in the address of the
// page: `only` is "state=finished~group=Racing", and `within` is "clean=0.86:~hours=:4".
//
// A filter is {id, name, of}: `of` says what one of them is there, as a word or as several. Of the
// words of one filter any will do, but every filter has to be met.

const BETWEEN = "~";
const parted = said => said ? said.split(BETWEEN) : [];

export const chosen = only => parted(only).map(one => { const at = one.indexOf("="); return [one.slice(0, at), one.slice(at + 1)]; });
// The same with that one ticked, or no longer.
export function toggled(only, id, word) {
  const one = `${id}=${word}`, all = parted(only);
  return (all.includes(one) ? all.filter(other => other !== one) : [...all, one]).join(BETWEEN);
}
// And with that word alone of its filter, or with none.
export const picked = (only, id, word) => [...parted(only).filter(one => !one.startsWith(`${id}=`)), ...word ? [`${id}=${word}`] : []].join(BETWEEN);

const words = (filter, one) => [filter.of(one)].flat();
// Whether one of them meets every filter but the one called `but`.
export const meets = (one, filters, only, but = "") => filters.every(filter => {
  const wanted = filter.id === but ? [] : chosen(only).filter(([id]) => id === filter.id).map(([, word]) => word);
  return !wanted.length || words(filter, one).some(word => wanted.includes(word));
});
// How many there would be of each word of a filter, with what the others leave.
export function counted(all, filters, only, filter) {
  const left = all.filter(one => meets(one, filters, only, filter.id)), n = new Map();
  for (const one of left) for (const word of words(filter, one)) n.set(word, (n.get(word) || 0) + 1);
  return n;
}

// The limits that numbers have to keep: {clean: [.86, null]}.
export const spans = within => Object.fromEntries(chosen(within).map(([id, said]) => [id, said.split(":").map(n => n === "" ? null : +n)]));
export function spanned(within, id, from, to) {
  const others = parted(within).filter(one => !one.startsWith(`${id}=`)), said = n => n == null ? "" : String(+n.toPrecision(6));
  return (from == null && to == null ? others : [...others, `${id}=${said(from)}:${said(to)}`]).join(BETWEEN);
}
// `numbers` are {id, of}. One of them without that number keeps no limit of it.
export const keeps = (one, numbers, within, but = "") => Object.entries(spans(within)).every(([id, [from, to]]) => {
  const number = numbers.find(n => n.id === id);
  if (!number || id === but) return true;
  const value = number.of(one);
  return value != null && Number.isFinite(value) && (from == null || value >= from) && (to == null || value <= to);
});
