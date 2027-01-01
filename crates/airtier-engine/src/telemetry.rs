/// In-process hardware utilization telemetry for Phase 4 (90-95% GPU+CPU target).
///
/// Tracks per-phase timing so we can verify GPU and CPU are both busy during decode.
/// GPU busy time is measured by bracketing CUDA stream work with CPU-side timestamps
/// (the CUDA stream is synchronous from the host's perspective, so wall-clock time
/// spent inside CUDA calls ≈ GPU busy time on this hardware).
use std::sync::atomic::{AtomicU64, AtomicBool, Ordering};
use std::time::Instant;

/// Global telemetry enable flag.
static TELEMETRY_ENABLED: AtomicBool = AtomicBool::new(false);

pub fn telemetry_enabled() -> bool {
    TELEMETRY_ENABLED.load(Ordering::Relaxed)
}

pub fn set_telemetry_enabled(enabled: bool) {
    TELEMETRY_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Initialize telemetry from the `AIRTIER_TELEMETRY` environment variable.
/// Call once at program startup.
pub fn init_from_env() {
    if std::env::var_os("AIRTIER_TELEMETRY").is_some() {
        set_telemetry_enabled(true);
    }
}

/// A named timing phase. Call `begin()`/`end()` around work to accumulate busy time.
pub struct PhaseTimer {
    #[allow(dead_code)]
    name: String,
    total_ns: AtomicU64,
    call_count: AtomicU64,
    active: AtomicBool,
    start: std::sync::Mutex<Option<Instant>>,
}

impl PhaseTimer {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            total_ns: AtomicU64::new(0),
            call_count: AtomicU64::new(0),
            active: AtomicBool::new(false),
            start: std::sync::Mutex::new(None),
        }
    }

    pub fn begin(&self) {
        if !telemetry_enabled() {
            return;
        }
        if self.active.swap(true, Ordering::Relaxed) {
            return; // already active
        }
        *self.start.lock().unwrap() = Some(Instant::now());
    }

    pub fn end(&self) {
        if !telemetry_enabled() {
            return;
        }
        if !self.active.swap(false, Ordering::Relaxed) {
            return; // not active
        }
        if let Some(start) = self.start.lock().unwrap().take() {
            let elapsed = start.elapsed().as_nanos() as u64;
            self.total_ns.fetch_add(elapsed, Ordering::Relaxed);
            self.call_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn ms(&self) -> f64 {
        self.total_ns.load(Ordering::Relaxed) as f64 / 1_000_000.0
    }

    pub fn calls(&self) -> u64 {
        self.call_count.load(Ordering::Relaxed)
    }
}

/// Global telemetry registry. All phases are registered here for summary reporting.
pub struct Telemetry {
    pub gpu_trunk_ms: PhaseTimer,
    pub cpu_expert_ms: PhaseTimer,
    pub gpu_moe_ms: PhaseTimer,
    pub ssd_read_ms: PhaseTimer,
    pub total_decode_ms: PhaseTimer,
    pub tokens_decoded: AtomicU64,
    pub vram_peak_bytes: AtomicU64,
    pub ram_peak_bytes: AtomicU64,
    pub ssd_read_bytes: AtomicU64,
}

impl Telemetry {
    pub fn new() -> Self {
        Self {
            gpu_trunk_ms: PhaseTimer::new("gpu_trunk"),
            cpu_expert_ms: PhaseTimer::new("cpu_expert"),
            gpu_moe_ms: PhaseTimer::new("gpu_moe"),
            ssd_read_ms: PhaseTimer::new("ssd_read"),
            total_decode_ms: PhaseTimer::new("total_decode"),
            tokens_decoded: AtomicU64::new(0),
            vram_peak_bytes: AtomicU64::new(0),
            ram_peak_bytes: AtomicU64::new(0),
            ssd_read_bytes: AtomicU64::new(0),
        }
    }

    pub fn record_token(&self, n: u64) {
        self.tokens_decoded.fetch_add(n, Ordering::Relaxed);
    }

    pub fn record_ssd_read(&self, bytes: u64, ms: f64) {
        self.ssd_read_bytes.fetch_add(bytes, Ordering::Relaxed);
        let _ = ms;
    }

    /// Record total decode wall-clock time in milliseconds.
    pub fn record_decode_ms(&self, ms: f64) {
        self.total_decode_ms
            .total_ns
            .fetch_add((ms * 1_000_000.0) as u64, Ordering::Relaxed);
        self.total_decode_ms
            .call_count
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Print a one-line utilization summary.
    pub fn summary(&self) -> String {
        let tokens = self.tokens_decoded.load(Ordering::Relaxed);
        let tok_ms = if tokens > 0 {
            self.total_decode_ms.ms() / tokens as f64
        } else {
            0.0
        };
        let gpu_busy = if self.total_decode_ms.ms() > 0.0 {
            (self.gpu_trunk_ms.ms() + self.gpu_moe_ms.ms()) / self.total_decode_ms.ms() * 100.0
        } else {
            0.0
        };
        let cpu_busy = if self.total_decode_ms.ms() > 0.0 {
            self.cpu_expert_ms.ms() / self.total_decode_ms.ms() * 100.0
        } else {
            0.0
        };
        format!(
            "AIRTIER_TELEMETRY: tokens={} ms/tok={:.2} gpu_busy={:.1}% cpu_busy={:.1}% gpu_trunk={:.1}ms cpu_expert={:.1}ms gpu_moe={:.1}ms ssd_read={:.1}ms ssd_bytes={}",
            tokens,
            tok_ms,
            gpu_busy,
            cpu_busy,
            self.gpu_trunk_ms.ms(),
            self.cpu_expert_ms.ms(),
            self.gpu_moe_ms.ms(),
            self.ssd_read_ms.ms(),
            self.ssd_read_bytes.load(Ordering::Relaxed),
        )
    }
}

impl Default for Telemetry {
    fn default() -> Self {
        Self::new()
    }
}

/// Global telemetry singleton.
static TELEMETRY: std::sync::OnceLock<Telemetry> = std::sync::OnceLock::new();

pub fn telemetry() -> &'static Telemetry {
    TELEMETRY.get_or_init(Telemetry::new)
}

/// RAII guard for timing a phase.
pub struct TimedPhase<'a> {
    timer: &'a PhaseTimer,
}

impl<'a> TimedPhase<'a> {
    pub fn new(timer: &'a PhaseTimer) -> Self {
        timer.begin();
        Self { timer }
    }
}

impl<'a> Drop for TimedPhase<'a> {
    fn drop(&mut self) {
        self.timer.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn phase_timer_accumulates() {
        set_telemetry_enabled(true);
        let t = PhaseTimer::new("test");
        t.begin();
        t.end();
        assert_eq!(t.calls(), 1);
        set_telemetry_enabled(false);
    }

    #[test]
    fn telemetry_summary_formats() {
        set_telemetry_enabled(true);
        let tel = Telemetry::new();
        tel.record_token(10);
        tel.gpu_trunk_ms.begin();
        thread::sleep(Duration::from_millis(2));
        tel.gpu_trunk_ms.end();
        let s = tel.summary();
        assert!(s.contains("tokens=10"));
        assert!(s.contains("gpu_busy"));
        set_telemetry_enabled(false);
    }
}
