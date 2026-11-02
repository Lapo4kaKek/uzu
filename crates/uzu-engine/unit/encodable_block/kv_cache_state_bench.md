# Full KV cache acceptance: allocation experiment

## Change

For strictly increasing accepted indices, `index[i] >= i`. If the final index
is `len - 1`, the whole input is the identity prefix `0..len`, and no cache rows
need moving. Return an empty plan without reserving storage in this case.

Otherwise find the first gap. Every remaining index needs compaction; build that
tail with an exact-size `map(...).collect()` instead of conditional pushes.
The ring-cache path is unchanged.

## Recorded measurements

Apple M1 Pro, 16 GiB; rustc 1.101.0-nightly (7df81381d 2026-10-14).
Optimized CPU-only library benchmark. Original implementation is the eager
`Vec::with_capacity(accepted_indices.len())` loop at starting commit
`86334b4c055880fa3447c72e0cbfbb56deafebc8`.

Each case had two measurements, 100 Criterion samples, 300 ms warmup and a
requested 1 s measurement time. Inputs were prepared outside the timed closure;
each invocation started with cache length 4096 and included dropping its result.
The table averages the two Criterion mean estimates, in nanoseconds.

The experiment was interrupted and resumed. The final original-implementation
repeat reached a time limit after its first three cases; the remaining seven
were completed from the same compiled executable in a separate invocation.
These are recorded experiment results, not CI performance thresholds.

| Input | Original | First-gap + collect | Change |
|---|---:|---:|---:|
| `[0]` | 16.507 | 4.269 | -74.14% |
| `0..1024` | 726.806 | 345.286 | -52.49% |
| `[1]` | 16.701 | 15.948 | -4.51% |
| `1..=128` | 171.338 | 106.504 | -37.84% |
| `[0, 2, 3, ..., 128]` | 170.373 | 109.380 | -35.80% |
| `[0, 1, ..., 126, 128]` | 133.572 | 121.394 | -9.12% |
| `[0, 2, 3, 4]` | 18.204 | 18.556 | +1.93% |
| `[0, 1, 2, 4]` | 17.299 | 17.430 | +0.76% |
| `[0, 2, 3, ..., 16]` | 34.706 | 28.757 | -17.14% |
| `[0, 1, ..., 14, 16]` | 26.353 | 25.402 | -3.61% |

The late-gap-16 original baseline had noticeable high outliers; small changes
there should not be overinterpreted. The single-copy and shifted-prefix cases
are synthetic stress inputs, not the root-based speculative path found in the
stream. Runtime frequencies were not measured.

Returned-plan element storage was 0 instead of 8192 bytes for `0..1024`, and
8 instead of 1024 bytes for the late-gap-128 case. This measures Vec capacity,
not allocator overhead, RSS, or cumulative allocation/reallocation volume.

No end-to-end inference speedup or GPU-kernel improvement is claimed. Assembly
was not inspected, so the result is not attributed definitively to vectorization.

## Reproduction

From the repository root, use the same absolute `CRITERION_HOME` for both runs:

```sh
export CRITERION_HOME="$PWD/target/criterion/accept-allocations"
```

On the original implementation, save a reference:

```sh
cargo bench -p uzu-engine --no-default-features --features cpu \
  --lib -- "FullAccept" --save-baseline original
```

On the optimized implementation, compare against it:

```sh
cargo bench -p uzu-engine --no-default-features --features cpu \
  --lib -- "FullAccept" --baseline original
```

Run correctness tests separately; `cargo bench` does not run `#[uzu_test]` cases:

```sh
cargo test --release -p uzu-engine --no-default-features --features cpu \
  --lib -- encodable_block::mixer::attention::state::tests
```

Correctness coverage includes empty and contiguous inputs, a 1024-position
prefix, late-gap compaction, positions near the u32 limit, duplicate/unsorted
input rejection, and all 4096 subsets of `0..12` at four starting lengths
(16,384 reference comparisons). Existing ring tests remain in place.
