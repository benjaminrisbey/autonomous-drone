// Fly in words for somebody who has never flown it: what goes on, and what to do about it. All of
// it follows from what the ground station answered, which `model` holds as in fly-screen.js.

import {fix, real} from "./draw.js";
import {deaf} from "./fly-screen.js";

export const PRACTICE = {look: "b", name: "Practice"}, REAL = {look: "ink", name: "Real drone"};
export const HOVER_S = 5;  // a hover holds still for so long
const NUMBERS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
export const number = n => NUMBERS[n] ?? String(n);
export const large = says => says.charAt(0).toUpperCase() + says.slice(1);
export const counted = (n, what) => `${number(n)} ${what}${n === 1 ? "" : "s"}`;
const listed = names => names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;

// What there is to fly, by the station's name for it, with how many laps that is unless told otherwise.
export const PLANS = {
  hover: {name: "Hover", says: () => `Up, ${HOVER_S} s still, and down`, next: "slow"},
  slow: {name: "Slow lap", says: laps => laps > 1 ? large(counted(laps, "lap")) : "", next: "race"},
  race: {name: "Race", says: laps => large(counted(laps, "lap")), next: "slow"}};
export const LAPS = {hover: 0, slow: 1, race: 3};

// Why a flight ended by itself, in the station's words, and as it is said here.
const ENDS = {
  "stopped by hand": "It lost touch with this page, so it stopped",
  "the radio has stopped": "The radio link broke, so the motors stopped",
  "the drone has switched its motors off": "The drone switched its own motors off",
  "the drone is silent": "The drone went silent, so it was stopped",
  "the battery is empty": "The battery was empty, so it stopped",
  "the computer is too slow": "This computer was too slow, so it stopped",
  "no video": "It lost the video and stopped itself",
  "it can't see where it stands": "It couldn't see where it stands, so it stayed down",
  "out of time": "Its time was up, so it stopped itself",
  "crashed, by its tilt": "It crashed and stopped itself",
  "lost: it gets through no more gates": "It got stuck and stopped itself",
  "the drone didn't start its motors": "The drone didn't start its motors",
  "the drone doesn't answer": "The drone doesn't answer, so it wasn't started",
  "the drone isn't in acro mode: look at its mode switch": "The drone is in the wrong mode, so it wasn't started"};
// The same for a flight that is only known by its log.
export const ended = why => ENDS[why] || (why.startsWith("lost") ? "It got lost and stopped itself" : "It stopped itself");
const OWN_STOPS = ["You pressed Esc.", "You stopped the motors."];

// Whether somebody stopped this flight on purpose, which is no fault.
export const stopped = model => !!model.state?.ended && OWN_STOPS.includes(model.state.last?.happened);
export const landed = model => !!model.state?.ended && model.state.state === "landed";

// What a flight came to, once it is over.
function over(model) {
  const {state: s, scene} = model, last = s.last || {}, laps = s.laps || [];
  if (landed(model)) return {look: "go", says: laps.length ? `Landed. ${large(counted(laps.length, "lap"))} in ${laps.reduce((a, b) => a + b, 0).toFixed(2)} s.` : "Landed"};
  if (stopped(model)) return {says: scene.choice?.plan === "hover" || !real(s.next_gate) ? "You stopped it" : `You stopped it in lap ${Math.min(laps.length + 1, scene.choice?.laps || 1)}`};
  const why = last.why || "", says = !ENDS[why] && s.state === "not started" ? "The motors were not started" : ended(why);
  return {look: "r", says, more: last.happened || s.why || ""};
}

// What is still missing for a take-off: the station's checks that aren't there, and those of them
// that somebody has to see to.
export const missing = model => (model.state?.checks || []).filter(row => !row.ok);
export const toDo = model => missing(model).filter(row => !row.waits);

function onTheGround(model) {
  const {state: s, scene} = model, left = toDo(model), practice = scene.real === false;
  if (s.state === "ready") return {look: "go", says: "Ready. Hold Start for one second."};
  if (!s.checks || !left.length) return {says: "Getting ready", more: s.checks ? "" : s.why || ""};
  if (left.length === 1 && left[0].name === "Room") return {look: practice ? "" : "wanted", says: "Is anybody near the track?", more: practice ? "" : "Look before you answer."};
  return {look: "wanted", says: `Still missing: ${listed(left.map(row => row.name.toLowerCase()))}`};
}

function inTheAir(model) {
  const {state: s, scene} = model, laps = (s.laps || []).length, want = scene.choice?.laps || 1, now = Math.min(laps + 1, want), gate = real(s.next_gate) ? `Gate ${s.next_gate + 1} is next` : "";
  switch (s.state) {
    case "looking round": return {says: "Looking for the gates"};
    case "slow lap": return {says: want === 1 ? "Flying a slow lap" : `Slow lap ${now} of ${want}`, more: gate};
    case "racing": return laps < want ? {says: `Racing, lap ${now} of ${want}`, more: gate} : {says: "Slowing down"};
    case "flying back": return {says: "Flying back to land"};
    default: return {says: large(s.state)};
  }
}

// What the line at the top says: its `look`, the answer, and what else is needed to act. See answer.js.
export function told(model) {
  const {state: s, station, scene} = model;
  if (!s) {
    if (station.trouble) return {look: "r", says: "The program that flies didn't stay on"};
    return {says: station.starting || station.up ? "Starting" : "Nothing is flying. Practise first?"};
  }
  const mode = scene.real == null ? null : scene.real ? REAL : PRACTICE;
  if (model.gone) return {mode, look: "r", says: "The program that flies doesn't answer", more: "A flight ends by itself then. Keep away until the drone is still."};
  if (deaf(model)) return {mode, look: "r", says: "Esc doesn't reach the drone now", more: "Click anywhere on this page."};
  if (s.motors) return {mode, look: "y", ...inTheAir(model)};
  if (s.ended) return {mode, ...over(model)};
  if (s.state === "motors stopped") return {mode, says: "Motors off"};
  return {mode, ...onTheGround(model)};
}
