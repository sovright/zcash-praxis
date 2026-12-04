//! Blocking waits that do not starve the rayon pool.
//!
//! Decryption hands work to a side thread whose own parallel loops need pool workers. When
//! the caller is itself a pool worker (decryption runs inside `par_iter`, say), a plain
//! blocking wait on that thread can leave no worker free to serve it, and both sides wait
//! forever. The helpers here keep a pool worker running queued jobs while it waits; on any
//! other thread they are the ordinary blocking calls.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::thread::ScopedJoinHandle;
use std::time::Duration;

/// Whether the current thread belongs to a rayon pool.
fn on_pool_thread() -> bool {
    rayon::current_thread_index().is_some()
}

/// Polls `done` on a pool worker, running queued jobs between polls.
fn wait(mut done: impl FnMut() -> bool) {
    while !done() {
        if !matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

/// `ScopedJoinHandle::join`.
pub(crate) fn join<T>(handle: ScopedJoinHandle<'_, T>) -> std::thread::Result<T> {
    if on_pool_thread() {
        wait(|| handle.is_finished());
    }
    handle.join()
}

/// Runs `f` next to the scoped thread behind `handle`, then joins that thread. If `f` panics
/// the thread is still joined here, where a pool worker keeps serving the pool, before the
/// panic continues: left to the end of the scope, the join would block the worker outright.
pub(crate) fn join_after<T, R>(
    handle: ScopedJoinHandle<'_, T>,
    f: impl FnOnce() -> R,
) -> (R, std::thread::Result<T>) {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => (r, join(handle)),
        Err(payload) => {
            let _ = join(handle);
            resume_unwind(payload)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    /// A side thread that needs the pool, joined from the pool's only worker.
    #[test]
    fn join_serves_the_pool_from_its_only_worker() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool_sum = |n: u64| pool.install(|| (0..n).into_par_iter().sum::<u64>());
        let total = pool.install(|| {
            std::thread::scope(|s| {
                let side = s.spawn(|| pool_sum(100_000));
                join(side).unwrap()
            })
        });
        assert_eq!(total, 4_999_950_000);
    }

    /// The work beside the side thread panics: the thread must still be joined cooperatively,
    /// or the scope would wait for it on the only worker that can serve it.
    #[test]
    fn join_after_joins_before_a_panic_continues() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool_sum = |n: u64| pool.install(|| (0..n).into_par_iter().sum::<u64>());
        let outcome = pool.install(|| {
            catch_unwind(AssertUnwindSafe(|| {
                std::thread::scope(|s| {
                    let side = s.spawn(|| pool_sum(100_000));
                    join_after(side, || panic!("work beside the side thread failed"))
                })
            }))
        });
        assert!(outcome.is_err());

        let (r, side) = pool.install(|| {
            std::thread::scope(|s| {
                let side = s.spawn(|| pool_sum(1_000));
                join_after(side, || 7)
            })
        });
        assert_eq!((r, side.unwrap()), (7, 499_500));
    }
}
