//! ICICLE GPU prover engine — Tensor-Core MSM and NTT benchmarks at exactly
//! the polynomial sizes the IPA provers hit for k = 11..17.
//!
//! Compiled only under `--features icicle` (git deps on the ICICLE v3 Rust
//! wrappers, bn254 field/curve). The ICICLE CUDA backend must be installed
//! beforehand (see `notebooks/icicle_t4.ipynb`); it is loaded from
//! `ICICLE_BACKEND_INSTALL_DIR` or the default install path. Every function
//! degrades gracefully to the ICICLE CPU backend when no CUDA device exists,
//! so this module doubles as the CPU-vs-GPU comparison harness for paper
//! Figure 2.
//!
//! Note: ICICLE v3 ships bn254/bls12-381/... but dropped the pasta field;
//! the halo2-prover-integrated fork (`ingonyama-zk/halo2`, feature
//! `icicle_gpu`) is likewise bn254. The end-to-end GPU prover therefore
//! rides on the planned BN254 field migration of the arena circuits; this
//! module already delivers the device-side primitive benchmarks at real
//! prover sizes.

#[cfg(feature = "icicle")]
pub use imp::*;

#[cfg(feature = "icicle")]
mod imp {
    use std::time::Instant;

    use icicle_bn254::curve::{G1Affine, G1Projective, ScalarField};
    use icicle_core::{
        msm::{msm, MSMConfig},
        ntt::{initialize_domain, ntt, get_root_of_unity, NTTConfig, NTTDir, NTTInitDomainConfig},
        traits::GenerateRandom,
        bignum::BigNum,
    };
    use icicle_core::ecntt::Projective as _;
    use icicle_runtime::memory::{IntoIcicleSlice, IntoIcicleSliceMut};
    use icicle_runtime::{self, Device};

    /// Tiny NTT roundtrip on the currently selected device; used to verify a
    /// CUDA backend actually works before committing the sweep to it.
    fn device_smoke_ok() -> bool {
        let n = 8usize;
        let root = match get_root_of_unity::<ScalarField>(n as u64) {
            Ok(r) => r,
            Err(_) => return false,
        };
        if initialize_domain(root, &NTTInitDomainConfig::default()).is_err() {
            return false;
        }
        let scalars = ScalarField::generate_random(n);
        let mut out = vec![ScalarField::zero(); n];
        ntt(
            scalars.into_slice(),
            NTTDir::kForward,
            &NTTConfig::<ScalarField>::default(),
            out.into_slice_mut(),
        )
        .is_ok()
    }

    /// Load the ICICLE backend and select CUDA when it actually works.
    /// Returns the acceleration mode in effect ("cuda" or "cpu"); a CUDA
    /// device that fails the smoke test (bad backend install, driver
    /// mismatch) degrades to the CPU backend instead of panicking.
    pub fn init() -> &'static str {
        let _ = icicle_runtime::load_backend_from_env_or_default();
        let gpu = Device::new("CUDA", 0);
        if icicle_runtime::is_device_available(&gpu)
            && icicle_runtime::set_device(&gpu).is_ok()
            && device_smoke_ok()
        {
            icicle_runtime::set_device(&gpu).expect("set CUDA device");
            "cuda"
        } else {
            icicle_runtime::set_device(&Device::new("CPU", 0)).expect("set CPU device");
            "cpu"
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct BenchRow {
        pub log_size: u32,
        pub n: u64,
        pub device: &'static str,
        pub msm_ms: f64,
        pub ntt_ms: f64,
    }

    fn bench_size(log_size: u32, iters: usize, device: &'static str) -> BenchRow {
        let n = 1u64 << log_size;
        let scalars = ScalarField::generate_random(n as usize);
        let points = G1Affine::generate_random(n as usize);

        let root =
            get_root_of_unity::<ScalarField>(n).expect("root of unity (n must be a power of two)");
        initialize_domain(root, &NTTInitDomainConfig::default()).expect("init NTT domain");
        let ntt_cfg = NTTConfig::<ScalarField>::default();
        let mut ntt_out = vec![ScalarField::zero(); n as usize];

        let mut msm_out = vec![G1Projective::zero(); 1];
        let msm_run = || {
            msm(
                scalars.into_slice(),
                points.into_slice(),
                &MSMConfig::default(),
                msm_out.into_slice_mut(),
            )
            .expect("MSM failed")
        };
        let ntt_run = || {
            ntt(
                scalars.into_slice(),
                NTTDir::kForward,
                &ntt_cfg,
                ntt_out.into_slice_mut(),
            )
            .expect("NTT failed")
        };

        msm_run();
        ntt_run();
        let t0 = Instant::now();
        for _ in 0..iters {
            msm_run();
        }
        let msm_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let t0 = Instant::now();
        for _ in 0..iters {
            ntt_run();
        }
        let ntt_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        BenchRow { log_size, n, device, msm_ms, ntt_ms }
    }

    /// Sweep MSM + NTT at prover-relevant sizes on the currently selected
    /// device. Call `select_cpu()` / `init()` between runs to compare.
    pub fn bench_sweep(log_sizes: &[u32], iters: usize, device: &'static str) -> Vec<BenchRow> {
        log_sizes.iter().map(|&l| bench_size(l, iters, device)).collect()
    }

    /// Switch to the ICICLE CPU backend for the baseline column.
    pub fn select_cpu() {
        icicle_runtime::set_device(&Device::new("CPU", 0)).expect("set CPU device");
    }

    /// Switch back to CUDA.
    pub fn select_gpu() {
        icicle_runtime::set_device(&Device::new("CUDA", 0)).expect("set CUDA device");
    }

    pub fn print_csv(rows: &[BenchRow]) {
        println!("log_size,n,device,msm_ms,ntt_ms");
        for r in rows {
            println!("{},{},{},{:.3},{:.3}", r.log_size, r.n, r.device, r.msm_ms, r.ntt_ms);
        }
    }
}

#[cfg(not(feature = "icicle"))]
pub const ICICLE_NOTE: &str =
    "built without --features icicle; see notebooks/icicle_t4.ipynb for the GPU prover run";
