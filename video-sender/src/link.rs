//! The way to the program that flies the drone: plain pictures over a connection, one after another.

use std::io::Write;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const AGAIN: Duration = Duration::from_millis(300);
const PATIENCE: Duration = Duration::from_secs(1);

#[derive(Default)]
struct Shared {
    next: Mutex<Option<Vec<u8>>>,
    here: Condvar,
    sent: AtomicU64,
    dropped: AtomicU64,
}

/// Only the newest picture waits. An older one that hasn't gone out yet is worth nothing to a pilot.
pub struct Link {
    shared: Arc<Shared>,
}

impl Link {
    /// Keeps trying to connect, as the other program is started and stopped more often.
    pub fn to(address: String) -> Link {
        let shared = Arc::new(Shared::default());
        let own = shared.clone();
        std::thread::Builder::new()
            .name("link".into())
            .spawn(move || {
                loop {
                    if let Some(line) = connected(&address) {
                        own.next.lock().unwrap().take(); // it may be old
                        send(&own, line);
                    }
                    std::thread::sleep(AGAIN);
                }
            })
            .expect("a thread");
        Link { shared }
    }

    pub fn show(&self, picture: Vec<u8>) {
        if self.shared.next.lock().unwrap().replace(picture).is_some() {
            self.shared.dropped.fetch_add(1, Ordering::Relaxed);
        }
        self.shared.here.notify_one();
    }

    /// About the time since the last report.
    pub fn report(&self, over: Duration) -> String {
        let sent = self.shared.sent.swap(0, Ordering::Relaxed);
        let dropped = self.shared.dropped.swap(0, Ordering::Relaxed);
        format!(
            "{:.1} pictures sent a second, {dropped} left out",
            sent as f64 / over.as_secs_f64().max(1e-9)
        )
    }
}

fn connected(address: &str) -> Option<TcpStream> {
    let found = address.to_socket_addrs().ok()?;
    let line = found
        .into_iter()
        .find_map(|a| TcpStream::connect_timeout(&a, PATIENCE).ok())?;
    line.set_nodelay(true).ok()?;
    line.set_write_timeout(Some(PATIENCE)).ok()?;
    Some(line)
}

fn send(shared: &Shared, mut line: TcpStream) {
    loop {
        let waiting = shared.next.lock().unwrap();
        let picture = shared
            .here
            .wait_while(waiting, |next| next.is_none())
            .unwrap()
            .take()
            .expect("there is one");
        if line.write_all(&picture).is_err() {
            return;
        }
        shared.sent.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;

    #[test]
    fn it_connects_again_and_sends_whole_pictures() {
        let here = TcpListener::bind("127.0.0.1:0").unwrap();
        let link = Link::to(here.local_addr().unwrap().to_string());
        for _ in 0..2 {
            let (mut line, _) = here.accept().unwrap();
            for level in 0..5u8 {
                std::thread::sleep(Duration::from_millis(20));
                link.show(vec![level; 5000]);
                let mut got = vec![0; 5000];
                line.read_exact(&mut got).unwrap();
                assert_eq!(got, vec![level; 5000]);
            }
            drop(line);
            // It only notices once it writes.
            for _ in 0..5 {
                link.show(vec![9; 5000]);
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    #[test]
    fn only_the_newest_picture_waits() {
        let link = Link::to("127.0.0.1:1".into()); // nobody is there
        for level in 0..10u8 {
            link.show(vec![level]);
        }
        assert_eq!(*link.shared.next.lock().unwrap(), Some(vec![9]));
        assert_eq!(link.shared.dropped.load(Ordering::Relaxed), 9);
    }
}
