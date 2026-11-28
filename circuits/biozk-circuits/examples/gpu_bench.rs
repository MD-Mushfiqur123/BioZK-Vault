//! GPU prover benchmark — paper Figure 2, device columns.
//!
//! Runs ICICLE MSM + NTT at the polynomial sizes the IPA provers hit for
//! k = 11..17, first on CUDA then on the ICICLE CPU backend, and prints a
//! combined CSV. Requires `--features icicle` and an installed ICICLE
//! backend (see notebooks/icicle_t4.ipynb):
//!
//!   cargo run --release -p biozk-circuits --example gpu_bench --features icicle

#[cfg(feature = "icicle")]
fn main() {
    use biozk_circuits::gpu;

    let mode = gpu::init();
    println!("# icicle acceleration mode: {mode}");
    let log_sizes: Vec<u32> = (11..=17).collect();

    if mode == "cuda" {
        let gpu_rows = gpu::bench_sweep(&log_sizes, 5, "cuda");
        gpu::print_csv(&gpu_rows);
        gpu::select_cpu();
        let cpu_rows = gpu::bench_sweep(&log_sizes, 2, "cpu");
        gpu::print_csv(&cpu_rows);
    } else {
        let cpu_rows = gpu::bench_sweep(&log_sizes, 2, "cpu");
        gpu::print_csv(&cpu_rows);
    }
}

#[cfg(not(feature = "icicle"))]
fn main() {
    eprintln!("{}", biozk_circuits::gpu::ICICLE_NOTE);
    std::process::exit(1);
}
