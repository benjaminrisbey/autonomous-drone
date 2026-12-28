//! A made-up transmitter, to try everything behind the adapter without one.
//!
//! It makes the radio signal of an NTSC camera as the adapter would deliver it, at the speed at which
//! that would. The picture has a clock in it, so whoever receives it can tell how late it is: 16 white
//! or black fields, the highest bit first, and a 17th that makes the number of white ones even. They
//! say when the middle line of the picture was sent, in tenths of a millisecond of the time of day.

use std::f64::consts::TAU;
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use fpv_dsp::{Cf32, Decoder, DecoderOpts, DecoderStats, Frame, FrontEnd, FrontEndOpts};

const RATE: f64 = 40e6; // samples a second, as the adapter sends them
const BLOCK: usize = 8192;
const CARRIER: f64 = 7e6; // Hz off the middle of what the adapter hears
const LINE: f64 = 1.0 / 15_734.264; // s
const BURST: f64 = 315e6 / 88.0; // Hz
const HALVES: u64 = 525; // half lines in a field
const SHOWN: std::ops::Range<f64> = 9.4e-6..62.0e-6; // the part of a line that is picture, s
const FIRST: u64 = 18; // lines from the sync pulse to the top of the picture
const LINES: u64 = 240;
const MHZ: f32 = 0.05; // for each hundredth of the way from black to white

const AHEAD: Duration = Duration::from_millis(400); // the signal is made this long before it is sent
const CELLS: usize = 320; // across the picture
const STRIPES: f64 = 10.0; // down the picture
pub const BITS: usize = 17;
pub const CLOCK: [f64; 4] = [0.075, 0.08, 0.05, 0.1]; // left, top, width of a bit and height

pub struct Test {
    state: Arc<Mutex<State>>,
}

#[derive(Default)]
struct State {
    decoder: DecoderStats,
    busy: [Duration; 3], // the three threads that turn the signal into pictures, since the start
    signal_s: f64,
    late: Duration, // how far the made-up transmitter is behind
}

impl Test {
    pub fn start(
        decoder: DecoderOpts,
        front_end: FrontEndOpts,
        show: Box<dyn FnMut(&Frame) + Send>,
    ) -> Test {
        let (to_antenna, made) =
            sync_channel::<Vec<Cf32>>((AHEAD.as_secs_f64() * RATE) as usize / BLOCK);
        let (to_decoder, blocks) = sync_channel::<Vec<Cf32>>(256);
        let state = Arc::new(Mutex::new(State::default()));
        let (own, sent) = (state.clone(), state.clone());
        let day = SystemTime::now().duration_since(UNIX_EPOCH).unwrap() + AHEAD;
        let began = Instant::now() + AHEAD;
        // Making the signal takes most of a core. So it is made a little ahead, or the picture would
        // be late whenever this computer has something else to do for a moment.
        std::thread::spawn(move || {
            let mut signal = Signal::new(day.as_secs_f64());
            while to_antenna.send(signal.block()).is_ok() {}
        });
        std::thread::spawn(move || {
            for (i, block) in made.iter().enumerate() {
                let due = began + Duration::from_secs_f64(((i + 1) * BLOCK) as f64 / RATE);
                let now = Instant::now();
                sent.lock().unwrap().late = now.saturating_duration_since(due);
                std::thread::sleep(due.saturating_duration_since(now));
                if to_decoder.send(block).is_err() {
                    return;
                }
            }
        });
        std::thread::spawn(move || {
            let mut front = FrontEnd::new(RATE, CARRIER, None, decoder, front_end);
            let mut back = Decoder::new(front.fs_demod(), Some(show), decoder).two_core();
            let (mut video, mut clicks) = (Vec::new(), Vec::new());
            let mut busy = Duration::ZERO;
            for block in blocks {
                let began = Instant::now();
                front.demod(&block, &mut video, Some(&mut clicks));
                busy += began.elapsed();
                back.decode(&video, Some(&clicks));
                let (filter, track) = back.busy();
                let mut s = own.lock().unwrap();
                s.decoder = back.stats();
                s.busy = [busy, filter, track];
                s.signal_s += block.len() as f64 / RATE;
            }
        });
        Test { state }
    }

    pub fn report(&self) -> String {
        let s = self.state.lock().unwrap();
        let locked = 100.0 * s.decoder.lock_recent;
        let most = s.busy.iter().max().unwrap().as_secs_f64();
        let late = match s.late.as_millis() {
            0..5 => String::new(),
            ms => format!("THIS COMPUTER MAKES THE TEST {ms} ms TOO LATE, "),
        };
        format!(
            "Test picture, {locked:.0} % of lines, decoder busy {:.0} %, {late}",
            100.0 * most / s.signal_s.max(1e-9)
        )
    }
}

/// What a camera's transmitter sends, one block of samples after another.
struct Signal {
    began: f64, // time of day, s
    sample: u64,
    phase: u32,        // the whole circle is 2^32
    circle: Vec<Cf32>, // the carrier at 4096 phases: working out each sample anew takes too long
    random: u64,
    line: Option<(u64, Vec<[f32; 3]>)>, // the one being sent: brightness and the two colour parts
}

impl Signal {
    fn new(began: f64) -> Signal {
        Signal {
            began,
            sample: 0,
            phase: 0,
            circle: (0..4096)
                .map(|i| Cf32::from_polar(1200.0, (TAU * f64::from(i) / 4096.0) as f32))
                .collect(),
            random: 0x2545_f491_4f6c_dd1d,
            line: None,
        }
    }

    fn block(&mut self) -> Vec<Cf32> {
        (0..BLOCK).map(|_| self.next()).collect()
    }

    fn next(&mut self) -> Cf32 {
        let level = self.level(self.sample as f64 / RATE);
        self.sample += 1;
        let hz = CARRIER as f32 + 1e6 * MHZ * (level - 20.0);
        self.phase = self
            .phase
            .wrapping_add((hz * (4_294_967_296.0 / RATE) as f32) as u32);
        let carrier = self.circle[(self.phase >> 20) as usize];
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        let noise = |bits: u64| ((bits & 0xffff) as f32 / 65536.0 - 0.5) * 60.0;
        carrier + Cf32::new(noise(self.random), noise(self.random >> 16))
    }

    /// From -40, for a sync pulse, over 0, for black, to 100, for white.
    fn level(&mut self, t: f64) -> f32 {
        let half = (2.0 * t / LINE) as u64;
        let since_half = t - half as f64 * LINE / 2.0;
        let (field, of_field) = (half / HALVES, half % HALVES);
        match of_field {
            6..12 if since_half < LINE / 2.0 - 4.7e-6 => return -40.0,
            0..6 | 12..18 if since_half < 2.3e-6 => return -40.0,
            0..18 => return 0.0,
            _ => (),
        }
        let line = half / 2;
        let since = t - line as f64 * LINE;
        let colour = || (TAU * (BURST * t).fract()) as f32;
        if since < 4.7e-6 {
            return -40.0;
        }
        if (5.3e-6..7.8e-6).contains(&since) {
            return -20.0 * colour().sin();
        }
        let top = (field * HALVES + 6) / 2 + FIRST;
        if !SHOWN.contains(&since) || !(top..top + LINES).contains(&line) {
            return 0.0;
        }
        if self.line.as_ref().is_none_or(|(which, _)| *which != line) {
            self.line = Some((line, self.drawn(field, line - top)));
        }
        let across = (since - SHOWN.start) / (SHOWN.end - SHOWN.start);
        let [y, u, v] = self.line.as_ref().unwrap().1[(across * CELLS as f64) as usize];
        if u.abs() + v.abs() < 1e-3 {
            return 100.0 * y;
        }
        let (sin, cos) = colour().sin_cos();
        100.0 * (y + u * sin + v * cos)
    }

    fn drawn(&self, field: u64, line: u64) -> Vec<[f32; 3]> {
        let middle = ((field * HALVES + 6) / 2 + FIRST + LINES / 2) as f64 * LINE;
        let clock = clock(self.began + middle);
        // Of each two fields, the first has the lower lines.
        let down = (2 * line + 1 - field % 2) as f64 + 0.5;
        (0..CELLS)
            .map(|i| {
                let across = (i as f64 + 0.5) / CELLS as f64;
                let [r, g, b] = picture(across, down / (2 * LINES) as f64, field, clock);
                let y = 0.299 * r + 0.587 * g + 0.114 * b;
                [y, 0.492 * (b - y), 0.877 * (r - y)]
            })
            .collect()
    }
}

/// The bits to show for a time of day.
fn clock(time: f64) -> u32 {
    let tenths = (time * 1e4).round() as u64 as u32 & 0xffff;
    tenths << 1 | tenths.count_ones() & 1
}

/// Red, green and blue at a place in the picture, from 0 to 1 across and down: soft grey stripes that
/// stand still, the clock, and a magenta spot that goes round, much as a gate's joint looks.
fn picture(x: f64, y: f64, field: u64, clock: u32) -> [f32; 3] {
    let [left, top, width, height] = CLOCK;
    let bit = ((x - left) / width).floor();
    if (top..top + height).contains(&y) && (0.0..BITS as f64).contains(&bit) {
        let on = clock >> (BITS - 1 - bit as usize) & 1;
        return [on as f32; 3];
    }
    let turn = TAU * field as f64 / 240.0;
    let (east, south) = (x - 0.5 - 0.25 * turn.cos(), y - 0.6 - 0.25 * turn.sin());
    if (4.0 / 3.0 * east).hypot(south) < 0.05 {
        return [0.8, 0.1, 0.6];
    }
    [0.35 + 0.1 * (TAU * STRIPES * y).sin() as f32; 3]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shrink::{HEIGHT, WIDTH, shrunk};

    /// Which bits are white in a small picture.
    fn read(small: &[u8]) -> u32 {
        let [left, top, width, height] = CLOCK;
        (0..BITS).fold(0, |bits, i| {
            let x = ((left + (i as f64 + 0.5) * width) * WIDTH as f64) as usize;
            let y = ((top + height / 2.0) * HEIGHT as f64) as usize;
            bits << 1 | u32::from(small[(y * WIDTH + x) * 3 + 1] > 128)
        })
    }

    /// How far down the stripes lie at the left edge of a small picture, in rows.
    fn stripes(small: &[u8]) -> f64 {
        let (mut sin, mut cos) = (0.0, 0.0);
        // Whole stripes below the clock.
        for y in HEIGHT / 5..HEIGHT * 9 / 10 {
            let angle = TAU * STRIPES * (y as f64 + 0.5) / HEIGHT as f64;
            for x in 5..WIDTH / 5 {
                let bright = f64::from(small[(y * WIDTH + x) * 3 + 1]);
                sin += bright * angle.sin();
                cos += bright * angle.cos();
            }
        }
        (-cos).atan2(sin) / (TAU * STRIPES) * HEIGHT as f64
    }

    #[test]
    fn the_decoder_gets_the_picture_back() {
        let got = Arc::new(Mutex::new(Vec::new()));
        let sink = {
            let got = got.clone();
            Box::new(move |f: &Frame| {
                got.lock().unwrap().push(shrunk(f.data, f.width, f.height));
            })
        };
        let mut front = FrontEnd::new(
            RATE,
            CARRIER,
            Some(sink),
            crate::decoder(),
            crate::front_end(),
        );
        let mut signal = Signal::new(1000.0);
        for _ in 0..(0.5 * RATE) as usize / BLOCK {
            front.feed(&signal.block());
        }
        let got = got.lock().unwrap();
        assert!(got.len() > 22, "{} pictures", got.len());
        let clocks: Vec<u32> = got.iter().skip(8).map(|p| read(p)).collect();
        for pair in clocks.windows(2) {
            assert_eq!(pair[0].count_ones() % 2, 0);
            let apart = (pair[1] >> 1).wrapping_sub(pair[0] >> 1) & 0xffff;
            assert!((166..=168).contains(&apart), "{clocks:?}");
        }

        // What stands still stays where it is from one field to the next.
        for pair in got[8..].windows(2) {
            let jump = stripes(&pair[1]) - stripes(&pair[0]);
            assert!(jump.abs() < 0.1, "{jump:.2} rows");
        }

        // The spot is where it was drawn, and as magenta.
        let field = ((clocks[0] >> 1) as f64 / 1e4 - (1000.0 * 1e4 % 65536.0) / 1e4) * 59.94;
        let turn = TAU * field.floor() / 240.0;
        let (x, y) = (0.5 + 0.25 * turn.cos(), 0.6 + 0.25 * turn.sin());
        let (mut sum, mut across, mut down) = (0.0, 0.0, 0.0);
        // Sharp edges in the clock have coloured fringes, as they do on a television.
        let below = (0.2 * HEIGHT as f64) as usize * WIDTH;
        for (i, p) in got[8].chunks(3).enumerate().skip(below) {
            if i32::from(p[0].min(p[2])) - i32::from(p[1]) > 60 {
                sum += 1.0;
                across += (i % WIDTH) as f64 + 0.5;
                down += (i / WIDTH) as f64 + 0.5;
            }
        }
        assert!((300.0..700.0).contains(&sum), "{sum} magenta pixels");
        let (off_x, off_y) = (
            across / sum - x * WIDTH as f64,
            down / sum - y * HEIGHT as f64,
        );
        assert!(
            off_x.abs() < 3.0 && off_y.abs() < 3.0,
            "off by {off_x:.1}, {off_y:.1}"
        );
    }
}
