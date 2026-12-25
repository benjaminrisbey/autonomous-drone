// The help of every page, as text: what one is looking at, the words on it, and its keys. keys.js
// puts it on the page, on ? and on the button Help.

const WORDS = {
  pilot: ["Pilot", "The program that flies the drone. A training makes one."],
  clean: ["Clean", "Without touching anything."],
  test: ["Test", "1,000 simulated drones that the pilot never flew before."],
  points: ["Points earned", "For getting on along the track. Crashes cost some."],
  score: ["Points", "Up to 100 for a flight: for getting round, then for how smooth and fast it was and how it landed."],
  gate: ["Gate", "An opening between the pipes. A lap goes through all of them."],
  joint: ["Joint", "A coloured corner, by which the camera finds its way."],
  lap: ["Lap", "Once round, from gate 1 to gate 1."],
  practice: ["Practice", "A simulated drone. Nothing real moves."],
  stop: ["Stop motors", "Cuts the power. The drone drops where it is."],
  land: ["Land", "The drone slows down and sinks to the floor."]};

// By a page's name: what it is, and its words.
const PAGES = {
  training: ["A pilot learns to fly here, in a simulator.", ["pilot", "clean", "test", "points"]],
  results: ["Every training there has been, the best at the top.", ["pilot", "clean", "test", "lap"]],
  guide: ["How it all works, step by step.", ["pilot", "gate", "joint"]],
  flights: ["Flights that are over, to watch again.", ["clean", "score", "lap", "gate"]],
  fly: ["The drone flies from here, or a simulated one to practise with.", ["practice", "stop", "land", "gate", "joint"]]};

const keys = lines => lines.map(([some, says]) => `<div class="pair">${some ? `<span>${some.split("  ").map(key => `<kbd>${key}</kbd>`).join("")}</span>` : "<span></span>"}<p>${says}</p></div>`).join("");

// The help of that page. `own` is the page's own keys and `everywhere` those that are alike on all,
// both as keys.js has them.
export function drawer(page, own, everywhere) {
  const [what, words] = PAGES[page] || PAGES.training;
  return `<header><h2>Help</h2><button data-help="shut">Close<kbd>Esc</kbd></button></header><div class="about"><p class="what-it-is">${what}</p><dl>${words.map(word => `<div><dt>${WORDS[word][0]}</dt><dd>${WORDS[word][1]}</dd></div>`).join("")}</dl>`
    + `${own.length ? `<h3>Keys here</h3>${keys(own)}` : ""}<h3>Keys on every page</h3>${keys(everywhere)}</div><footer><a href="/#tab=start">Show me round again</a><a href="/#tab=guide">The whole guide</a></footer>`;
}
