use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// 3. Graceful Shutdown Controller (In-Flight Counter + 503 Draining + Condvar)
// ============================================================================

struct ShutdownInner {
    draining: AtomicBool,
    in_flight: AtomicUsize,
    drain_lock: Mutex<()>,
    drain_cv: Condvar,
}

/// Rejection returned when the server is draining and refuses new requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShutdownRejection {
    pub status_code: u16,
    pub retry_after_secs: u32,
    pub body: String,
}

impl ShutdownRejection {
    fn draining() -> Self {
        Self {
            status_code: 503,
            retry_after_secs: 5,
            body: r#"{"error":{"message":"server is shutting down","type":"server_error"}}"#
                .to_string(),
        }
    }
}

/// RAII guard tracking an active in-flight HTTP request.
pub struct InFlightGuard {
    inner: Arc<ShutdownInner>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let prev = self.inner.in_flight.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 && self.inner.draining.load(Ordering::Acquire) {
            let _guard = self.inner.drain_lock.lock().unwrap();
            self.inner.drain_cv.notify_all();
        }
    }
}

/// Coordinates graceful shutdown: rejects new requests with HTTP 503 once
/// draining begins and notifies waiters when all in-flight requests finish.
#[derive(Clone)]
pub struct ShutdownController {
    inner: Arc<ShutdownInner>,
}

impl Default for ShutdownController {
    fn default() -> Self {
        Self::new()
    }
}

impl ShutdownController {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(ShutdownInner {
                draining: AtomicBool::new(false),
                in_flight: AtomicUsize::new(0),
                drain_lock: Mutex::new(()),
                drain_cv: Condvar::new(),
            }),
        }
    }

    /// Acquires an in-flight slot or rejects with 503 if shutdown has started.
    pub fn try_acquire(&self) -> Result<InFlightGuard, ShutdownRejection> {
        if self.inner.draining.load(Ordering::Acquire) {
            return Err(ShutdownRejection::draining());
        }
        self.inner.in_flight.fetch_add(1, Ordering::AcqRel);
        // Re-check after incrementing to close the race window with `begin_shutdown`.
        if self.inner.draining.load(Ordering::Acquire) {
            let prev = self.inner.in_flight.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                let _g = self.inner.drain_lock.lock().unwrap();
                self.inner.drain_cv.notify_all();
            }
            return Err(ShutdownRejection::draining());
        }
        Ok(InFlightGuard {
            inner: Arc::clone(&self.inner),
        })
    }

    /// Transitions the controller into draining mode.
    pub fn begin_shutdown(&self) {
        self.inner.draining.store(true, Ordering::Release);
        if self.inner.in_flight.load(Ordering::Acquire) == 0 {
            let _g = self.inner.drain_lock.lock().unwrap();
            self.inner.drain_cv.notify_all();
        }
    }

    pub fn is_draining(&self) -> bool {
        self.inner.draining.load(Ordering::Acquire)
    }

    pub fn in_flight(&self) -> usize {
        self.inner.in_flight.load(Ordering::Acquire)
    }

    /// Waits until all in-flight requests complete or `timeout` elapses.
    /// Returns `true` if cleanly drained, `false` if timed out.
    pub fn wait_for_drain(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.drain_lock.lock().unwrap();
        while self.inner.in_flight.load(Ordering::Acquire) > 0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let rem = deadline - now;
            let (g, wait_res) = self.inner.drain_cv.wait_timeout(guard, rem).unwrap();
            guard = g;
            if wait_res.timed_out() && self.inner.in_flight.load(Ordering::Acquire) > 0 {
                return false;
            }
        }
        true
    }
}

