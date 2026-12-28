//! Receives the drone's analog video with an RTL8812BU Wi-Fi adapter, and sends every picture to the
//! program that flies the drone. fpv-snowcatcher does the receiving; this only passes its pictures on.
//!
//! `--test` needs no adapter: it makes up a transmitter's signal, which goes the same way.

mod link;
mod shrink;
mod signal;

use std::io::BufRead;
use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use clap::Parser;
use fpv_dsp::channels::Channel;
use fpv_dsp::{Antennas, DecoderOpts, Frame, FrontEndOpts};
use fpv_radio::{Live, LiveConfig};

use crate::link::Link;

const REPORT: Duration = Duration::from_secs(5);

#[derive(Parser)]
#[command(version, about = "Sends the drone's video to air65")]
struct Args {
    /// The drone's video channel, such as R1
    #[arg(required_unless_present = "test")]
    channel: Option<String>,
    /// Where air65 listens, such as 172.31.49.215:5599
    #[arg(long)]
    to: String,
    /// How much the receiver amplifies, in dB. Less if the drone is close
    #[arg(long, default_value_t = 30)]
    gain_db: u32,
    /// Send a made-up picture with a clock in it, without an adapter
    #[arg(long)]
    test: bool,
    /// Stop after so many seconds
    #[arg(long)]
    seconds: Option<u64>,
}

/// Each field is a picture, as the gate finder has learned. Nothing that blends one picture with
/// the last: that looks nicer, but isn't where things are.
fn decoder() -> DecoderOpts {
    DecoderOpts {
        repair: true,
        // The lines of every second field lie between those of the others. Without this, what stands
        // still would jump up and down by half a row of the small picture, 60 times a second.
        smooth_lines: true,
        ..Default::default()
    }
}

fn front_end() -> FrontEndOpts {
    FrontEndOpts {
        channel_filter: true,
    }
}

fn main() {
    env_logger::Builder::new()
        .filter_level(log::LevelFilter::Warn)
        .init();
    let args = Args::parse();
    let link = Arc::new(Link::to(args.to.clone()));
    let pass_on = {
        let link = link.clone();
        move |f: &Frame| link.show(shrink::shrunk(f.data, f.width, f.height))
    };

    // Without a keyboard there is no Enter to wait for, and it goes on until it is told to end.
    let (stop, stopped) = channel::<()>();
    let on_signal = stop.clone();
    ctrlc::set_handler(move || {
        let _ = on_signal.send(());
    })
    .expect("nothing else here listens for Ctrl-C");
    std::thread::spawn(move || {
        if matches!(std::io::stdin().lock().read_line(&mut String::new()), Ok(n) if n > 0) {
            let _ = stop.send(());
        }
    });
    let ends = args.seconds.map(Duration::from_secs);
    let mut ran = Duration::ZERO;
    let mut on = |report: &dyn Fn() -> String| -> bool {
        let wait = ends.map_or(REPORT, |e| REPORT.min(e - ran));
        let over = !matches!(stopped.recv_timeout(wait), Err(RecvTimeoutError::Timeout));
        ran += wait;
        println!("{}{}", report(), link.report(wait));
        !over && ends.is_none_or(|e| ran < e)
    };

    println!("Sending to {}. Enter or Ctrl-C stops it.", args.to);
    if cfg!(windows) && ["127.", "localhost"].iter().any(|h| args.to.starts_with(h)) {
        println!(
            "That is slow if air65 runs in WSL: Windows then holds the end of each picture back \
             until the next one comes, 17 ms. Use WSL's own address, from: wsl hostname -I"
        );
    }
    if args.test {
        let test = signal::Test::start(decoder(), front_end(), Box::new(pass_on));
        while on(&|| test.report()) {}
        return;
    }
    let name = args.channel.expect("clap asks for it");
    let Some(channel) = Channel::parse(&name) else {
        eprintln!("{name} is no video channel. They are A1 to R8.");
        std::process::exit(2);
    };
    if !rtl8822b::fw::find_firmware().is_some_and(|file| file.exists()) {
        eprintln!(
            "The adapter's firmware is missing: rtw8822b_fw.bin, in a folder called firmware beside \
             this program. The README says where it comes from."
        );
        std::process::exit(2);
    }
    let mut live = Live::start(
        LiveConfig {
            tx_mhz: u32::from(channel.mhz()),
            gain_db: args.gain_db,
            decoder: decoder(),
            frontend: front_end(),
            antennas: Antennas::Both,
            on_lines: None,
        },
        Arc::new(pass_on),
    );
    while on(&|| {
        let s = live.status();
        let snr = s
            .snr_db
            .map_or("no signal".into(), |d| format!("{d:.0} dB"));
        format!(
            "{name} {:?}, {snr}, {:.0} % of lines, decoder busy {:.0} %, {} blocks lost, ",
            s.state,
            100.0 * s.decoder.lock_recent,
            100.0 * s.dsp_load,
            s.filled + s.queue_drops
        )
    }) {}
    live.stop();
}
