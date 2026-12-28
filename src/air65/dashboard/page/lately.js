// What Fly remembers of the flight that it shows. The ground station says only how things are now, so
// the page keeps what it said before: the curves of the lap, the best lap to hold against it, and how
// the radio and the battery did. A page that was opened in the middle of a flight knows what came since.

const MOST = 1200;  // answers that are kept of a lap: two minutes of them
const SHOWN = 48;  // of the radio link
const TRAIL = 12;  // of the sticks

const NOTHING = {flight: null, now: 0, rows: [], best: null, laps: 0, links: [], sticks: [], from: null, top: 0, least: null, doubt: 0, slowest: 0};

export class Lately {
  constructor(told = {}) { Object.assign(this, structuredClone(NOTHING), told); }

  // One answer of the station, during a flight. Whatever it says of the lap so far goes to the curves.
  note(state) {
    if (!state.motors) return;
    // Its clock goes back where another flight has begun.
    if (state.t == null || state.t < this.now - .5 || this.flight !== null && state.flight !== this.flight) Object.assign(this, structuredClone(NOTHING));
    if (state.t == null) return;
    this.flight = state.flight ?? null;
    this.now = state.t;
    const done = state.laps || [];
    if (done.length > this.laps) {  // the rows are those of the lap that has just ended
      const s = done.at(-1);
      if (s <= Math.min(...done) && this.rows.length) this.best = {s, splits: state.last_splits || [], rows: this.rows};
      [this.rows, this.laps] = [[], done.length];
    }
    // Until its first lap begins, and in a hover, the time in the air stands in for that of the lap.
    if (state.this_lap != null && this.rows[0]?.air) this.rows = [];
    this.rows.push({t: state.this_lap ?? state.t, speed: state.speed || 0, height: state.height || 0, ...state.this_lap == null && {air: true}});
    if (this.rows.length > MOST) this.rows.shift();
    if (state.sticks) this.sticks = [...this.sticks, state.sticks].slice(-TRAIL);
    if (state.link != null) this.links = [...this.links, state.link].slice(-SHOWN);
    this.top = Math.max(this.top, state.speed || 0);
    if (state.volts != null) this.least = Math.min(this.least ?? Infinity, state.volts);
    this.doubt = Math.max(this.doubt, state.doubt_cm || 0);
    this.slowest = Math.max(this.slowest, state.health?.worst_ms || 0);
    if (state.charge != null) this.from ??= {charge: state.charge, laps: done.length + part(state)};
  }

  // How many more laps like those of this flight the battery holds, until so little is left. It is
  // known once a whole lap was flown.
  more(state, least) {
    if (!this.from || state.charge == null) return null;
    const flown = (state.laps?.length || 0) + part(state) - this.from.laps, each = (this.from.charge - state.charge) / flown;
    return flown >= 1 && each > 0 ? Math.max(0, Math.floor((state.charge - least) / each)) : null;
  }
}

// How much of its lap it has flown, by the gates.
const part = ({splits, gates}) => gates ? Math.min(1, (splits?.length || 0) / gates) : 0;
