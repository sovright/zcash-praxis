//! Blocking waits that do not starve the rayon pool.
//!
//! Encryption and decryption hand work to a side thread whose own parallel loops need pool
//! workers. When the caller is itself a pool worker (the operation runs inside `par_iter`,
//! say), a plain blocking wait on that thread can leave no worker free to serve it, and both
//! sides wait forever. The helpers here keep a pool worker running queued jobs while it
//! waits; on any other thread they are the ordinary blocking calls.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
#[cfg(any(
    test,
    all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))
))]
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::thread::ScopedJoinHandle;
use std::time::Duration;

/// Whether the current thread belongs to a rayon pool.
fn on_pool_thread() -> bool {
    rayon::current_thread_index().is_some()
}

/// Keep blocking channel receives on an OS thread. If the caller is a Rayon worker,
/// give that thread a way to submit individual compute jobs to the caller's pool.
/// Spawning the entire consumer on Rayon would deadlock if the only worker ran
/// it while the producer was still filling the channel.
pub(crate) fn pipeline_scope<'env, R>(
    f: impl for<'s, 'e> FnOnce(&'s std::thread::Scope<'s, 'e>, Option<&'s rayon::Scope<'env>>) -> R,
) -> R {
    if on_pool_thread() {
        rayon::in_place_scope(|pool| std::thread::scope(|s| f(s, Some(pool))))
    } else {
        std::thread::scope(|s| f(s, None))
    }
}

/// Called only from the pipeline's OS thread. The caller cooperatively serves
/// the pool during sends and joins, including on an early return or panic.
pub(crate) fn compute<'env, T: Send + 'env>(
    pool: Option<&rayon::Scope<'env>>,
    f: impl FnOnce() -> T + Send + 'env,
) -> T {
    let Some(pool) = pool else { return f() };
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    pool.spawn(move |_| {
        let _ = tx.send(catch_unwind(AssertUnwindSafe(f)));
    });
    rx.recv()
        .expect("compute job dropped")
        .unwrap_or_else(|panic| resume_unwind(panic))
}

/// Polls `done` on a pool worker, running queued jobs between polls.
fn wait(mut done: impl FnMut() -> bool) {
    while !done() {
        if !matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

/// `SyncSender::send`; hands the value back when the receiver is gone.
pub(crate) fn send<T>(tx: &SyncSender<T>, value: T) -> Result<(), T> {
    if !on_pool_thread() {
        return tx.send(value).map_err(|e| e.0);
    }
    let mut slot = Some(value);
    let mut gone = false;
    wait(
        || match tx.try_send(slot.take().expect("value present until sent")) {
            Ok(()) => true,
            Err(TrySendError::Full(v)) => {
                slot = Some(v);
                false
            }
            Err(TrySendError::Disconnected(v)) => {
                slot = Some(v);
                gone = true;
                true
            }
        },
    );
    match slot {
        Some(v) if gone => Err(v),
        _ => Ok(()),
    }
}

/// `Receiver::recv`; `None` when the sender is gone.
#[cfg(any(
    test,
    all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))
))]
pub(crate) fn recv<T>(rx: &Receiver<T>) -> Option<T> {
    if !on_pool_thread() {
        return rx.recv().ok();
    }
    let mut out = None;
    wait(|| match rx.try_recv() {
        Ok(v) => {
            out = Some(v);
            true
        }
        Err(TryRecvError::Empty) => false,
        Err(TryRecvError::Disconnected) => true,
    });
    out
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
    use std::sync::mpsc::sync_channel;

    #[test]
    fn pipeline_compute_stays_in_the_callers_pool() {
        for workers in [1, 2] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                pipeline_scope(|s, caller| {
                    let pool = &pool;
                    let side = s.spawn(move || {
                        compute(caller, move || {
                            assert!(pool.current_thread_index().is_some());
                            (0..100_u64).into_par_iter().sum::<u64>()
                        })
                    });
                    assert_eq!(join(side).unwrap(), 4950);
                });
            });
        }
    }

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

    /// A side thread that needs the pool, fed and then joined by the pool's only worker.
    #[test]
    fn waits_serve_the_pool_from_its_only_worker() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool_sum = |n: u64| pool.install(|| (0..n).into_par_iter().sum::<u64>());
        let total = pool.install(|| {
            std::thread::scope(|s| {
                let (tx, rx) = sync_channel::<u64>(1);
                // Needs the pool whose only worker is sending to, then joining, this thread.
                let side = s.spawn(move || rx.into_iter().map(pool_sum).sum::<u64>());
                for n in [10u64, 1_000, 100_000, 7] {
                    assert!(send(&tx, n).is_ok());
                }
                drop(tx);
                join(side).unwrap()
            })
        });
        assert_eq!(total, 45 + 499_500 + 4_999_950_000 + 21);
    }

    #[test]
    fn send_returns_the_value_when_the_receiver_is_gone() {
        let (tx, rx) = sync_channel::<u32>(1);
        drop(rx);
        assert_eq!(send(&tx, 7), Err(7));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        assert_eq!(pool.install(|| send(&tx, 8)), Err(8));
    }

    /// A reply awaited by the pool's only worker from a side thread that needs the pool.
    #[test]
    fn recv_serves_the_pool_from_its_only_worker() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool_sum = |n: u64| pool.install(|| (0..n).into_par_iter().sum::<u64>());
        pool.install(|| {
            std::thread::scope(|s| {
                let (tx, rx) = sync_channel::<u64>(1);
                let (back_tx, back_rx) = sync_channel::<u64>(1);
                s.spawn(move || {
                    for n in rx {
                        back_tx.send(pool_sum(n)).unwrap();
                    }
                });
                for (n, want) in [(10u64, 45u64), (1_000, 499_500)] {
                    assert!(send(&tx, n).is_ok());
                    assert_eq!(recv(&back_rx), Some(want));
                }
                drop(tx);
                assert_eq!(recv(&back_rx), None);
            })
        });
    }
}
