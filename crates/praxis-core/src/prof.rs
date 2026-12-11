//! Opt-in, low-overhead wall-clock phase profiler.
//!
//! Off by default; a caller turns it on with [`set_enabled`] (the CLI does so for
//! `--profile`). While off, [`span`] costs a single relaxed atomic load and never reads the
//! clock.
//!
//! Spans aggregate by name (total time + call count). Nested spans are reported
//! independently, so a parent includes its children's time. A span opened on several threads
//! at once adds up the time of each, so its total can exceed the wall time of the phase.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Aggregate of every span recorded under one name.
#[derive(Clone, Debug)]
pub struct SpanStat {
    pub name: &'static str,
    pub total: Duration,
    pub count: u64,
}

fn registry() -> &'static Mutex<Vec<SpanStat>> {
    static REG: OnceLock<Mutex<Vec<SpanStat>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(Vec::new()))
}

/// Whether spans are being recorded.
#[inline]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Turns span recording on or off for the whole process.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Add `elapsed` to the span `name`.
pub fn record(name: &'static str, elapsed: Duration) {
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = reg
        .iter_mut()
        .find(|s| std::ptr::eq(s.name, name) || s.name == name)
    {
        s.total += elapsed;
        s.count += 1;
    } else {
        reg.push(SpanStat {
            name,
            total: elapsed,
            count: 1,
        });
    }
}

/// RAII guard that records the time between creation and drop.
pub struct Span {
    name: &'static str,
    start: Option<Instant>,
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            record(self.name, start.elapsed());
        }
    }
}

#[inline]
#[must_use = "a span records when dropped; bind it to a named variable"]
pub fn span(name: &'static str) -> Span {
    Span {
        name,
        start: enabled().then(Instant::now),
    }
}

/// Time a closure under `name`.
#[inline]
pub fn time<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    let _s = span(name);
    f()
}

/// Snapshot of all spans in first-seen order.
pub fn snapshot() -> Vec<SpanStat> {
    registry().lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Snapshot and clear all spans.
pub fn take() -> Vec<SpanStat> {
    std::mem::take(&mut *registry().lock().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_aggregate_by_name() {
        set_enabled(true);
        let _ = take();
        for _ in 0..3 {
            let _s = span("test.a");
        }
        time("test.b", || ());
        let stats = take();
        let a = stats.iter().find(|s| s.name == "test.a").unwrap();
        assert_eq!(a.count, 3);
        assert!(stats.iter().any(|s| s.name == "test.b" && s.count == 1));
    }
}
