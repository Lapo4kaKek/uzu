use std::{hint::black_box, time::Duration};

use criterion::Criterion;
use uzu_engine_macros::{uzu_bench, uzu_test};

use super::KVCacheState;

fn accept(
    state: &mut KVCacheState,
    indices: &[u32],
) -> Vec<(u32, u32)> {
    state.accept(indices).into_iter().map(|copy| (copy.source, copy.destination)).collect()
}

#[uzu_test]
fn ring_accepts_append_then_wrap() {
    let mut state = KVCacheState::ring(2);

    assert_eq!(accept(&mut state, &[1]), [(1, 0)]);
    assert_eq!(state.view().prefix_len(), 1);

    assert!(accept(&mut state, &[0]).is_empty());
    assert_eq!(state.view().prefix_len(), 2);

    assert_eq!(accept(&mut state, &[0]), [(2, 0)]);
    assert_eq!(state.view().ring_params().unwrap().ring_offset, 1);
    assert_eq!(state.required_prefix_len(99), 2);
}

#[uzu_test]
fn ring_accept_over_capacity_keeps_last() {
    let mut state = KVCacheState::ring(2);

    // Only the last `capacity` tokens survive; earlier copies are dead.
    assert_eq!(accept(&mut state, &[0, 1, 2]), [(2, 0)]);
    assert_eq!(state.view().prefix_len(), 2);
    assert_eq!(state.view().ring_params().unwrap().ring_offset, 1);

    // Same with a wrapped ring: destinations keep rotating.
    assert_eq!(accept(&mut state, &[0, 1, 2]), [(3, 0), (4, 1)]);
    assert_eq!(state.view().ring_params().unwrap().ring_offset, 0);
}

#[uzu_test]
fn full_accepts_contiguous_without_copies() {
    let mut state = KVCacheState::full();

    assert!(accept(&mut state, &[0]).is_empty());
    assert_eq!(state.view().prefix_len(), 1);

    assert!(accept(&mut state, &[0, 1, 2]).is_empty());
    assert_eq!(state.view().prefix_len(), 4);
}

#[uzu_test]
fn full_accept_compacts_selected_positions() {
    let mut state = KVCacheState::full();

    assert!(accept(&mut state, &[0, 1, 2]).is_empty());

    assert_eq!(accept(&mut state, &[0, 2, 4]), [(5, 4), (7, 5)]);
    assert_eq!(state.view().prefix_len(), 6);
}

#[uzu_test]
fn full_accept_without_copies_keeps_zero_capacity() {
    let mut state = KVCacheState::full();
    let copies = state.accept(&[0]);

    assert!(copies.is_empty());
    assert_eq!(copies.capacity(), 0);
}

#[uzu_test]
fn full_accepts_empty_input_without_changes() {
    let mut state = KVCacheState::Full {
        length: 7,
    };
    let copies = state.accept(&[]);

    assert!(copies.is_empty());
    assert_eq!(copies.capacity(), 0);
    assert_eq!(state.view().prefix_len(), 7);
}

#[uzu_test]
fn full_accepts_large_contiguous_without_copies() {
    let mut state = KVCacheState::Full {
        length: 4096,
    };
    let indices: Vec<_> = (0..1024).collect();
    let copies = state.accept(&indices);

    assert!(copies.is_empty());
    assert_eq!(copies.capacity(), 0);
    assert_eq!(state.view().prefix_len(), 5120);
}

#[uzu_test]
fn full_accept_compacts_late_gap() {
    let mut state = KVCacheState::Full {
        length: 100,
    };

    assert_eq!(accept(&mut state, &[0, 1, 2, 4]), [(104, 103)]);
    assert_eq!(state.view().prefix_len(), 104);
}

#[uzu_test]
fn full_accept_matches_reference_for_ordered_subsets() {
    for base in [0u32, 1, 7, 4096] {
        for mask in 0..(1u32 << 12) {
            let indices: Vec<u32> = (0..12u32).filter(|&index| mask & (1u32 << index) != 0).collect();
            let expected: Vec<_> = indices
                .iter()
                .enumerate()
                .filter_map(|(destination, &source)| {
                    (source != destination as u32).then_some((base + source, base + destination as u32))
                })
                .collect();
            let mut state = KVCacheState::Full {
                length: base,
            };

            assert_eq!(accept(&mut state, &indices), expected, "base={base}, indices={indices:?}");
            assert_eq!(state.view().prefix_len(), base + indices.len() as u32);
        }
    }
}

#[uzu_test]
fn full_accept_rejects_duplicate_or_unsorted_indices() {
    for indices in [&[1u32, 1][..], &[1, 0, 2][..], &[1, 0][..]] {
        let mut state = KVCacheState::Full {
            length: 7,
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| state.accept(indices)));

        assert!(result.is_err());
        assert_eq!(state.view().prefix_len(), 7);
    }
}

#[uzu_test]
fn full_accepts_contiguous_near_position_limit() {
    let mut state = KVCacheState::Full {
        length: u32::MAX - 1024,
    };
    let indices: Vec<_> = (0..1024).collect();

    assert!(state.accept(&indices).is_empty());
    assert_eq!(state.view().prefix_len(), u32::MAX);
}

#[uzu_bench]
fn bench_full_accept(c: &mut Criterion) {
    let cases: [(&str, Vec<u32>); 10] = [
        ("no_copies_1", vec![0]),
        ("no_copies_1024", (0..1024).collect()),
        ("one_copy", vec![1]),
        ("all_copies_128", (1..=128).collect()),
        ("early_gap_128", std::iter::once(0).chain(2..=128).collect()),
        ("late_gap_128", (0..127).chain(std::iter::once(128)).collect()),
        ("early_gap_4", vec![0, 2, 3, 4]),
        ("late_gap_4", vec![0, 1, 2, 4]),
        ("early_gap_16", std::iter::once(0).chain(2..=16).collect()),
        ("late_gap_16", (0..15).chain(std::iter::once(16)).collect()),
    ];

    let mut group = c.benchmark_group("FullAccept");
    group.warm_up_time(Duration::from_millis(300));
    group.measurement_time(Duration::from_secs(1));

    for (name, indices) in cases {
        {
            let mut state = KVCacheState::Full {
                length: 4096,
            };
            let copies = state.accept(&indices);
            eprintln!("{name}: len={}, capacity={}", copies.len(), copies.capacity());
        }

        group.bench_function(name, |b| {
            b.iter(|| {
                let mut state = KVCacheState::Full {
                    length: black_box(4096),
                };
                let copies = state.accept(black_box(indices.as_slice()));

                black_box(state.view().prefix_len());
                drop(black_box(copies));
            });
        });
    }
    group.finish();
}

#[uzu_test]
fn full_accept_all_advances_length_without_copies() {
    let mut state = KVCacheState::Full {
        length: 100,
    };

    let copies = state.accept_all(4);

    assert_eq!(state.view().prefix_len(), 104);
    assert!(copies.is_empty());
    assert_eq!(copies.capacity(), 0);
}

#[uzu_test]
fn ring_accept_all_still_copies_when_wrapping() {
    let mut state = KVCacheState::ring(3);

    assert!(state.accept_all(3).is_empty());

    let copies = state.accept_all(1);

    assert_eq!(copies.len(), 1);
    assert_eq!((copies[0].source, copies[0].destination), (3, 0));
    assert_eq!(state.view().prefix_len(), 3);
    assert_eq!(state.view().ring_params().unwrap().ring_offset, 1);
}
