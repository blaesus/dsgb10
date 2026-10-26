//! Client side of the rank-0 socket: one connection, many requests multiplexed by req_id.
//! Reconnects with backoff; requests in flight when the connection drops end with an error.
//!
//! Images (protocol version 2): a request's images go ahead of its SUBMIT, those the engine needs
//! (whose spans end after the prefix it is expected to reuse) and that this connection has not sent
//! lately. An engine that lacks some answers NeedImages; they are sent and the request again, which
//! its caller does not see.

use crate::image::Image;
use crate::protocol::{read_frame, Done, DoneReason, Frame, HelloEngine, Submit, Tokens, MIN_VERSION, VERSION};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, watch};

#[derive(Debug)]
pub enum Event {
    Tokens(Tokens),
    Done(Done),
}

struct Pending {
    tx: mpsc::UnboundedSender<Event>,
    n_top: u32,
    /// a request with images: its SUBMIT and images, for sending again (NeedImages), and how often it was
    resend: Option<(Submit, Vec<Arc<Image>>, u32)>,
}

/// The pixels this connection sent (most likely still in the engine's cache), least recently used out.
const SENT_BUDGET: usize = 256 << 20;

#[derive(Default)]
struct Conn {
    tx: Option<mpsc::UnboundedSender<Vec<u8>>>,
    pending: HashMap<u64, Pending>,
    /// key -> (bytes, last use)
    sent: HashMap<u64, (usize, u64)>,
    sent_bytes: usize,
    clock: u64,
}

impl Conn {
    /// IMAGE frames for the images whose spans end after `from` (all of them unless `force` is false: those
    /// not sent lately), then the SUBMIT: one buffer, so nothing comes between them.
    fn frames(&mut self, s: &Submit, images: &[Arc<Image>], from: u32, force: bool) -> Vec<u8> {
        let mut b = Vec::new();
        for (r, im) in s.images.iter().zip(images) {
            if r.start as usize + im.span() <= from as usize {
                continue;
            }
            self.clock += 1;
            let clock = self.clock;
            if let Some(e) = self.sent.get_mut(&im.key) {
                e.1 = clock;
                if !force {
                    continue;
                }
            } else {
                self.sent.insert(im.key, (im.rgb.len(), clock));
                self.sent_bytes += im.rgb.len();
            }
            b.extend(Frame::Image { key: im.key, width: im.width, height: im.height, rgb: im.rgb.clone() }.encode());
        }
        while self.sent_bytes > SENT_BUDGET {
            let k = *self.sent.iter().min_by_key(|(_, e)| e.1).unwrap().0;
            self.sent_bytes -= self.sent.remove(&k).unwrap().0;
        }
        b.extend(Frame::Submit(s.clone()).encode());
        b
    }
}

struct Inner {
    path: PathBuf,
    conn: Mutex<Conn>,
    next_req: AtomicU64,
    info: watch::Sender<Option<HelloEngine>>,
}

#[derive(Clone)]
pub struct EngineClient {
    inner: Arc<Inner>,
}

impl EngineClient {
    /// Start connecting to the engine socket (in the background, forever).
    pub fn start(path: PathBuf) -> EngineClient {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner { path, conn: Mutex::new(Conn::default()), next_req: AtomicU64::new(1), info });
        tokio::spawn(run(inner.clone()));
        EngineClient { inner }
    }

    /// The engine's HELLO while connected.
    pub fn info(&self) -> Option<HelloEngine> {
        self.inner.info.borrow().clone()
    }

    pub async fn wait_connected(&self, timeout: Duration) -> Option<HelloEngine> {
        let mut rx = self.inner.info.subscribe();
        let _ = tokio::time::timeout(timeout, rx.wait_for(|i| i.is_some())).await;
        self.info()
    }

    /// Send a request (its req_id is assigned here) with its images (`s.images`' pixels, in order).
    /// Events arrive on the receiver; the last one is always Done.
    pub fn submit(&self, mut s: Submit, images: Vec<Arc<Image>>) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        s.req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let mut c = self.inner.conn.lock().unwrap();
        let wtx = c.tx.clone().ok_or("engine not connected")?;
        let n_top = if s.flags & crate::protocol::FLAG_LOGPROBS != 0 { s.n_top_logprobs } else { 0 };
        let frames = if s.images.is_empty() { Frame::Submit(s.clone()).encode() } else { c.frames(&s, &images, s.prefix_hint, false) };
        let resend = (!s.images.is_empty()).then(|| (s.clone(), images, 0));
        c.pending.insert(s.req_id, Pending { tx, n_top, resend });
        if wtx.send(frames).is_err() {
            c.pending.remove(&s.req_id);
            return Err("engine not connected".into());
        }
        Ok((s.req_id, rx))
    }

    pub fn cancel(&self, req_id: u64) {
        self.send(Frame::Cancel { req_id });
    }

    pub fn release(&self, session_id: u64) {
        self.send(Frame::Release { session_id });
    }

    fn send(&self, f: Frame) {
        if let Some(tx) = &self.inner.conn.lock().unwrap().tx {
            let _ = tx.send(f.encode());
        }
    }
}

async fn run(inner: Arc<Inner>) {
    let mut backoff = Duration::from_millis(100);
    let mut logged_down = false;
    loop {
        match UnixStream::connect(&inner.path).await {
            Ok(stream) => {
                let r = connection(&inner, stream).await;
                // a socket forwarded from another host (service.sh's DSGB10_FRONT_HOST) accepts while the
                // engine is down and closes before HELLO: that is the engine being down, not a connection
                if inner.info.borrow().is_some() {
                    backoff = Duration::from_millis(100);
                    logged_down = false;
                    match r {
                        Ok(()) => eprintln!("engine: connection closed"),
                        Err(e) => eprintln!("engine: connection lost: {e}"),
                    }
                } else if !logged_down {
                    eprintln!("engine: {} closed before HELLO ({}); retrying", inner.path.display(), r.err().unwrap_or_default());
                    logged_down = true;
                }
                inner.info.send_replace(None);
                let pending = {
                    let mut c = inner.conn.lock().unwrap();
                    c.tx = None;
                    std::mem::take(&mut c.pending)
                };
                for (req_id, p) in pending {
                    let _ = p.tx.send(Event::Done(Done {
                        req_id,
                        reason: DoneReason::Error,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        queue_us: 0,
                        prefill_us: 0,
                        decode_us: 0,
                        error: "engine connection lost".into(),
                    }));
                }
            }
            Err(e) => {
                if !logged_down {
                    eprintln!("engine: cannot connect to {}: {e}; retrying", inner.path.display());
                    logged_down = true;
                }
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

async fn connection(inner: &Arc<Inner>, stream: UnixStream) -> Result<(), String> {
    let (mut rd, mut wr) = stream.into_split();
    // the engine's HELLO first (it sends it on accepting), then ours in its version: an engine of version 1
    // takes only that
    let (ty, p) = read_frame(&mut rd).await.map_err(|e| e.to_string())?.ok_or("closed before HELLO")?;
    let hello = match Frame::decode(ty, &p, |_| 0)? {
        Frame::HelloEngine(h) => h,
        f => return Err(format!("expected HELLO, got {f:?}")),
    };
    if !(MIN_VERSION..=VERSION).contains(&hello.version) {
        return Err(format!("engine speaks protocol version {}, we speak {MIN_VERSION} to {VERSION}", hello.version));
    }
    wr.write_all(&Frame::Hello { version: hello.version }.encode()).await.map_err(|e| e.to_string())?;
    eprintln!(
        "engine: connected to {} ({}; protocol {}, context {}, vocab {}, eos {}, {} sessions{})",
        inner.path.display(),
        hello.name,
        hello.version,
        hello.max_context,
        hello.vocab_size,
        hello.eos_id,
        hello.max_sessions,
        if hello.features & crate::protocol::FEAT_IMAGES != 0 { ", images" } else { "" }
    );
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    {
        let mut c = inner.conn.lock().unwrap();
        c.tx = Some(tx);
        c.sent.clear();
        c.sent_bytes = 0;
    }
    inner.info.send_replace(Some(hello));
    let writer = tokio::spawn(async move {
        while let Some(b) = rx.recv().await {
            if wr.write_all(&b).await.is_err() {
                break;
            }
        }
    });
    let result = loop {
        let (ty, p) = match read_frame(&mut rd).await {
            Ok(Some(f)) => f,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e.to_string()),
        };
        let frame = {
            let c = inner.conn.lock().unwrap();
            Frame::decode(ty, &p, |id| c.pending.get(&id).map_or(0, |p| p.n_top))
        };
        match frame {
            Ok(Frame::Tokens(t)) => {
                let c = inner.conn.lock().unwrap();
                if let Some(p) = c.pending.get(&t.req_id) {
                    let _ = p.tx.send(Event::Tokens(t));
                }
            }
            Ok(Frame::Done(mut d)) => {
                let mut c = inner.conn.lock().unwrap();
                if d.reason == DoneReason::NeedImages {
                    // the images from where the engine restarts, and the request again (the same req_id)
                    let again = c.pending.get_mut(&d.req_id).and_then(|p| p.resend.as_mut()).filter(|r| r.2 < 2).map(|r| {
                        r.2 += 1;
                        (r.0.clone(), r.1.clone())
                    });
                    if let Some((s, images)) = again {
                        eprintln!("engine: req {} needs its images from position {}: sent again", d.req_id, d.cached_tokens);
                        let b = c.frames(&s, &images, d.cached_tokens, true);
                        if c.tx.as_ref().is_some_and(|tx| tx.send(b).is_ok()) {
                            continue;
                        }
                    }
                    d.reason = DoneReason::Error;
                    d.error = "the engine lacks the request's images".into();
                }
                if let Some(p) = c.pending.remove(&d.req_id) {
                    let _ = p.tx.send(Event::Done(d));
                }
            }
            Ok(f) => break Err(format!("unexpected frame from engine: {f:?}")),
            Err(e) => break Err(e),
        }
    };
    writer.abort();
    result
}
