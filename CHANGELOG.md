# Changelog

All notable changes to ALICE-SIMD will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `AlignedVec::reserve` and `AlignedVec::shrink_to_fit` (both keep the 32-byte boundary), and the `aligned::ALIGNED_VEC_BOUNDARY` constant (32)
- `libm` feature (optional `libm` dependency): the float routines a `no_std` build needs (`fmaf`, `sqrtf`). A build without `std` must enable it; with neither feature the crate stops with a `compile_error!` naming both
- Tests comparing `libm::sqrtf` / `libm::fmaf` with `f32::sqrt` / `f32::mul_add` bit for bit, and the crate's `fma` / `fast_inv_sqrt` with std in both builds
- CI: tests on aarch64 and x86_64 (Linux, macOS, Windows), `thumbv7em-none-eabihf` and `wasm32-unknown-unknown` builds, clippy pedantic + nursery, MSRV, rustdoc, benches; `security-audit.yml` (cargo audit, cargo-deny, cargo-machete, stub guard) and `deny.toml`
- `scripts/preflight.sh` (the CI commands, run locally) and `scripts/docs_lint.py`
- `rust-version = "1.87"`
- `README_JP.md`

### Changed

- **Breaking (2.0.0)**: growing an `AlignedVec` never panics. `push`, `reserve`, `with_capacity` and `extend_from_slice` return `Result<_, CapacityOverflow>` (a new `#[non_exhaustive]` error type, re-exported at the crate root), and `From<Vec<T>>` / `From<&[T]>` become `TryFrom` with the same error. The error comes back when the length would pass `usize::MAX` or the byte size would pass `isize::MAX` once rounded to the boundary; the vector is left unchanged. Growth clamps the doubled capacity to the largest one that can be laid out instead of failing early. Allocation failure still goes to `handle_alloc_error`, as with `Vec`. `Clone` allocates the source's length, which is always valid
- **Breaking (C ABI)**: `alice_aligned_vec_push` returns `int32_t`: `ALICE_ALIGNED_VEC_OK` (0), `ALICE_ALIGNED_VEC_NULL` (-1) or `ALICE_ALIGNED_VEC_CAPACITY_OVERFLOW` (-2). The UE5 header (`bindings/ue5/AliceSIMD.h`) and the Unity binding (`bindings/unity/AliceSIMD.cs`) return the status from `Push`
- `AlignedVec::into_vec`, `From<Vec<T>>` and the by-value `IntoIterator` now copy the elements, O(n) (a `Vec` frees with the element's own alignment, so it cannot take over or hand over the aligned buffer); signatures unchanged, and the three docs say so. `AlignedVec::pop` is a `const fn`
- clippy `pedantic` / `nursery` are enabled in `Cargo.toml` `[lints.clippy]`
- `alice_bitmask_new`, `alice_bitmask_count_ones`, `alice_bitmask_and` and `alice_aligned_vec_len` are `const fn` (C ABI and behaviour unchanged)

### Fixed

- `AlignedVec` did not keep the 32-byte boundary its documentation and README example promise: it wrapped a `Vec<T>`, which aligns only to `align_of::<T>()` (the example's `as_ptr() % 32 == 0` assertion failed on Linux and Windows). It now allocates with a `Layout` aligned to `max(32, align_of::<T>())` and reallocates with the same layout, so every capacity and every growth keeps the boundary; zero-sized elements never allocate. the `aligned::boundary` tests check the boundary over capacities 0..=300, after each push, reserve, extend and shrink, for an element aligned to 64, and checks that every element is dropped exactly once
- `--no-default-features` did not compile: `fast_math` called `f32::mul_add` and `f32::sqrt`, which need `std`. Without `std` they now use `libm::fmaf` / `libm::sqrtf`, which return the same bits
- README described `fast_inv_sqrt` as the Quake III approximation on every target; since 1.0.1 only `x86_64` with SSE approximates (`rsqrtss`)

## [1.0.1] - 2026-07-15

### Changed

- `fast_inv_sqrt` on targets other than `x86_64` + SSE computes `1.0 / x.sqrt()` (full precision) instead of the Quake III magic-number approximation with one Newton step, which measured 47% slower on an aarch64 core

### Added

- `benches/fast_math.rs` (criterion): `fast_rcp` / `fast_inv_sqrt` against direct division / square root and explicit NEON estimates

## [1.0.0] - 2026-02-23

### Added
- `aligned` — `AlignedVec<T>` 32-byte aligned vector for SIMD loads
- `bitmask` — `BitMask64`, `ComparisonMask`, `SetBitIterator` 64-bit packed bitmask with branchless ops
- `branchless` — `select_f32`, `branchless_min`, `branchless_max`, `branchless_clamp`, `branchless_abs`
- `fast_math` — `fast_rcp`, `fast_inv_sqrt`, `fast_sqrt`, `fma`, `fma_chain`, `lerp`, `normalize`, `batch_fma`, `batch_mul_scalar`, `deg_to_rad`, `distance_squared`, `length_squared`, `Reciprocals`
- `hash` — `fnv1a` deterministic hash for content deduplication
- `SIMD_WIDTH` compile-time platform detection (AVX2=8, NEON/SSE=4)
- `align_up` SIMD-width alignment helper
- `no_std` + `alloc` core, optional `std` feature
- 110 unit tests
