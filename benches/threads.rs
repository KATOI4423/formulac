//! benches/threads.rs
//!
//! Multi-threaded evaluation benchmarks.
//!
//! Measures the evaluation throughput of compiled formulas with
//! 1 / 4 / 8 threads using `num_complex::Complex<f64>`.
//!
//! Each thread owns its arguments and Scratch buffer.
//! Formula compilation and thread initialization are excluded
//! from the measured time.
//!
//! Groups:
//! - `mt/eval/<formula>/<threads>`: compiled formula evaluation
//!
//! How to read the numbers:
//! - Each thread runs `iters` evaluations.
//! - The reported time is wall time divided by `iters`.
//! - A perfectly scalable workload has similar latency across
//!   different thread counts.
//!
//! Run:
//!   cargo bench --bench threads
//!   cargo bench --bench threads -- mt/eval
//!   cargo bench --bench threads -- --save-baseline before
//!
//! Record `nproc`, toolchain and CPU governor next to the results.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use formulac::builder::{Builder, Scratch};
use num_complex::Complex;
use std::hint::black_box;
use std::sync::Barrier;
use std::time::{Duration, Instant};

type C = Complex<f64>;

const THREADS: [usize; 3] = [1, 4, 8];

/// (name, formula). All formulas use the same two arguments `x`, `y`.
const FORMULAS: &[(&str, &str)] = &[
    ("id", "x"),
    ("add", "x + y"),
    ("poly", "a0 + a1*x + a2*x^2 + a3*x^3"),
    ("poly5", "a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4 + a5*x^5"),
    ("poly10", "a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4 + a5*x^5 + a6*x^6 + a7*x^7 + a8*x^8 + a9*x^9 + a10*x^10"),
    ("wave", "A*sin(w*x + phy) + B*cos(w*x + phy)"),
    ("pow2", "x^2"),
    ("pow3", "x^3"),
    ("pow10", "x^10"),
    ("sub", "x - y"),
    ("sub_mul", "x - y * x"),
    ("sub_chain", "x - y - x * y"),
];

/// Extra coefficients used by the polynomial formulas.
const EXTRA_COEFFS: [&str; 7] = ["a4", "a5", "a6", "a7", "a8", "a9", "a10"];

fn constants() -> Vec<(&'static str, C)> {
    let mut values = vec![
        ("a0", C::new(1.0, 2.0)),
        ("a1", C::new(-2.0, 3.5)),
        ("a2", C::new(5.25, -0.22)),
        ("a3", C::new(-0.03, 4.03)),
        ("A", C::new(5.25, -0.22)),
        ("B", C::new(-0.03, 4.03)),
        ("w", C::new(0.25, 0.333)),
        ("phy", C::new(-2.0, 3.5)),
    ];

    for (i, name) in EXTRA_COEFFS.iter().enumerate() {
        let k = (i + 4) as f64;
        values.push((*name, C::new(1.0 + 0.3 * k, 0.5 - 0.1 * k)));
    }

    values
}

/// Runs `run` on `threads` threads, `iters` iterations each.
///
/// Thread creation and setup are excluded from the measured duration.
fn run_threads<S, Setup, Run>(
    threads: usize,
    iters: u64,
    setup: Setup,
    run: Run,
) -> Duration
where
    Setup: Fn() -> S + Sync,
    Run: Fn(&mut S, u64) + Sync,
{
    let start = Barrier::new(threads + 1);
    let end = Barrier::new(threads + 1);

    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut state = setup();

                start.wait();
                run(&mut state, iters);
                end.wait();
            });
        }

        start.wait();
        let t0 = Instant::now();
        end.wait();
        t0.elapsed()
    })
}

fn bench_eval(c: &mut Criterion) {
    let mut group = c.benchmark_group("mt/eval");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(3));

    for (name, formula) in FORMULAS {
        // Compile once, outside the measured loop.
        let expr = Builder::<C, 2>::new(formula, ["x", "y"])
            .with_constants(constants())
            .compile()
            .expect("failed to compile formula");

        for &threads in &THREADS {
            group.bench_with_input(
                BenchmarkId::new(*name, threads),
                &threads,
                |b, &threads| {
                    b.iter_custom(|iters| {
                        run_threads(
                            threads,
                            iters,
                            // Each thread owns its arguments and Scratch.
                            || {
                                (
                                    [C::new(0.7, 0.1), C::new(1.3, -0.4)],
                                    expr.new_scratch(),
                                )
                            },
                            |state: &mut ([C; 2], Scratch<C>), n| {
                                for _ in 0..n {
                                    black_box(expr.eval_with_scratch(
                                        black_box(&state.0),
                                        &mut state.1,
                                    ));
                                }
                            },
                        )
                    })
                },
            );
        }
    }

    group.finish();
}

criterion_group!(benches, bench_eval);
criterion_main!(benches);
