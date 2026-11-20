use std::{hint::black_box, time::Duration};

use criterion::Criterion;
use uzu_engine_macros::{uzu_bench, uzu_test};

use super::{AttentionState, KVCacheState};
use crate::{
    backends::{
        common::{Backend, Context, Kernels, kernel::KVCacheUpdateKernel},
        cpu::Cpu,
    },
    data_type::DataType,
    encodable_block::mixer::{Acceptance, MixerState},
    tests::helpers::{buffer_readback, buffer_to_vec, create_buffer_with_data, create_context, submit_command_buffer},
};

fn accept(
    state: &mut KVCacheState,
    indices: &[u32],
) -> Vec<(u32, u32)> {
    state.accept(indices).into_iter().map(|copy| (copy.source, copy.destination)).collect()
}

fn accept_all(
    state: &mut KVCacheState,
    count: u32,
) -> Vec<(u32, u32)> {
    state.accept_all(count).into_iter().map(|copy| (copy.source, copy.destination)).collect()
}

fn view_params(state: &KVCacheState) -> (u32, Option<(u32, u32)>) {
    let view = state.view();
    (view.prefix_len(), view.ring_params().map(|params| (params.ring_offset, params.ring_length)))
}

fn cpu_attention_state(
    context: &<Cpu as Backend>::Context,
    cache: KVCacheState,
    rows: u32,
    element_dim: u32,
) -> AttentionState<Cpu> {
    let keys: Vec<_> = (0..rows * element_dim).map(|index| index as f32 + 0.25).collect();
    let values: Vec<_> = (0..rows * element_dim).map(|index| -1000.0 - 2.0 * index as f32).collect();
    AttentionState {
        element_dim,
        data_type: DataType::F32,
        cache,
        is_sparse: false,
        keys: Box::new(create_buffer_with_data::<Cpu, f32>(context, &keys)),
        values: Box::new(create_buffer_with_data::<Cpu, f32>(context, &values)),
        kv_cache_update: <<Cpu as Backend>::Kernels as Kernels>::KVCacheUpdateKernel::new(context, DataType::F32)
            .unwrap(),
    }
}

fn attention_bytes(
    context: &<Cpu as Backend>::Context,
    state: &AttentionState<Cpu>,
) -> (Vec<u8>, Vec<u8>) {
    (
        buffer_to_vec::<Cpu, u8>(&buffer_readback::<Cpu>(context, state.keys.as_ref())),
        buffer_to_vec::<Cpu, u8>(&buffer_readback::<Cpu>(context, state.values.as_ref())),
    )
}

fn encode_cpu_acceptance_pair(
    context: &<Cpu as Backend>::Context,
    state: &mut dyn MixerState<Cpu>,
    legacy: &mut dyn MixerState<Cpu>,
    acceptance: Acceptance<'_>,
) {
    let indices: Vec<_> = match acceptance {
        Acceptance::All(count) => (0..count).collect(),
        Acceptance::Selected(indices) => indices.to_vec(),
    };
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    state.encode_acceptance(acceptance, &mut command_buffer).unwrap();
    legacy.encode_accept(&indices, &mut command_buffer).unwrap();
    submit_command_buffer(command_buffer);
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

#[uzu_test]
fn full_encode_acceptance_preserves_then_compacts_cpu() {
    let context = create_context::<Cpu>();
    let element_dim = 3;
    let row_bytes = element_dim as usize * std::mem::size_of::<f32>();
    for count in [0, 1, 4] {
        let mut all = cpu_attention_state(
            &context,
            KVCacheState::Full {
                length: 2,
            },
            12,
            element_dim,
        );
        let mut legacy = cpu_attention_state(
            &context,
            KVCacheState::Full {
                length: 2,
            },
            12,
            element_dim,
        );
        let initial = attention_bytes(&context, &all);

        encode_cpu_acceptance_pair(&context, &mut all, &mut legacy, Acceptance::All(count));

        assert_eq!(attention_bytes(&context, &all), initial, "all: count={count}");
        assert_eq!(attention_bytes(&context, &legacy), initial, "legacy: count={count}");
        assert_eq!(view_params(&all.cache), view_params(&legacy.cache), "all: count={count}");
        assert_eq!(view_params(&all.cache), (2 + count, None));

        let suffix_base = (2 + count) as usize;
        let mut expected = initial.clone();
        for (destination, source) in [0usize, 2, 4].into_iter().enumerate() {
            let source = (suffix_base + source) * row_bytes;
            let destination = (suffix_base + destination) * row_bytes;
            expected.0[destination..destination + row_bytes].copy_from_slice(&initial.0[source..source + row_bytes]);
            expected.1[destination..destination + row_bytes].copy_from_slice(&initial.1[source..source + row_bytes]);
        }

        encode_cpu_acceptance_pair(&context, &mut all, &mut legacy, Acceptance::Selected(&[0, 2, 4]));

        assert_eq!(attention_bytes(&context, &all), expected, "selected: count={count}");
        assert_eq!(attention_bytes(&context, &legacy), expected, "legacy selected: count={count}");
        assert_eq!(view_params(&all.cache), view_params(&legacy.cache), "selected: count={count}");
        assert_eq!(view_params(&all.cache), (2 + count + 3, None));
    }
}

#[uzu_test]
fn ring_encode_acceptance_matches_legacy_across_wrap_cpu() {
    let context = create_context::<Cpu>();
    let capacity = 3;
    let element_dim = 5;
    let row_bytes = element_dim as usize * std::mem::size_of::<f32>();
    for (length, offset, count) in
        [(0, 0, 0), (0, 0, 3), (0, 0, 7), (2, 0, 0), (2, 0, 2), (2, 0, 7), (3, 0, 1), (3, 2, 0), (3, 2, 2), (3, 2, 7)]
    {
        let mut all = cpu_attention_state(
            &context,
            KVCacheState::Ring {
                offset,
                length,
                capacity,
            },
            12,
            element_dim,
        );
        let mut legacy = cpu_attention_state(
            &context,
            KVCacheState::Ring {
                offset,
                length,
                capacity,
            },
            12,
            element_dim,
        );
        let initial = attention_bytes(&context, &all);
        let mut expected = initial.clone();
        for index in 0..count {
            let source = (length + index) as usize * row_bytes;
            let destination = ((offset + length + index) % capacity) as usize * row_bytes;
            expected.0[destination..destination + row_bytes].copy_from_slice(&initial.0[source..source + row_bytes]);
            expected.1[destination..destination + row_bytes].copy_from_slice(&initial.1[source..source + row_bytes]);
        }

        encode_cpu_acceptance_pair(&context, &mut all, &mut legacy, Acceptance::All(count));

        let actual = attention_bytes(&context, &all);
        assert_eq!(actual, attention_bytes(&context, &legacy), "length={length}, offset={offset}, count={count}");
        assert_eq!(actual, expected, "length={length}, offset={offset}, count={count}");
        assert_eq!(
            view_params(&all.cache),
            view_params(&legacy.cache),
            "length={length}, offset={offset}, count={count}"
        );
        let expected_length = (length + count).min(capacity);
        let expected_offset = (offset + count.saturating_sub(capacity - length)) % capacity;
        assert_eq!(
            view_params(&all.cache),
            (expected_length, Some((expected_offset, expected_length))),
            "length={length}, offset={offset}, count={count}"
        );
    }
}

#[uzu_test]
fn full_accept_all_matches_contiguous_accept() {
    for count in [0u32, 1, 1024] {
        let indices: Vec<_> = (0..count).collect();
        for length in [0, 1, 7, 4096, u32::MAX - 1024, u32::MAX - count] {
            let mut all = KVCacheState::Full {
                length,
            };
            let mut selected = KVCacheState::Full {
                length,
            };

            let copies = accept_all(&mut all, count);
            assert_eq!(copies, accept(&mut selected, &indices), "length={length}, count={count}");
            assert!(copies.is_empty(), "length={length}, count={count}");
            assert_eq!(view_params(&all), view_params(&selected), "length={length}, count={count}");
            assert_eq!(view_params(&all), (length + count, None), "length={length}, count={count}");
        }
    }
}

#[uzu_test]
fn ring_accept_all_matches_contiguous_accept() {
    for capacity in (1u32..=8).chain([16]) {
        for count in (0..=2 * capacity + 1).chain([1024]) {
            let indices: Vec<_> = (0..count).collect();
            for length in 0..=capacity {
                for offset in 0..capacity {
                    let mut all = KVCacheState::Ring {
                        offset,
                        length,
                        capacity,
                    };
                    let mut selected = KVCacheState::Ring {
                        offset,
                        length,
                        capacity,
                    };

                    assert_eq!(
                        accept_all(&mut all, count),
                        accept(&mut selected, &indices),
                        "capacity={capacity}, length={length}, offset={offset}, count={count}"
                    );
                    assert_eq!(
                        view_params(&all),
                        view_params(&selected),
                        "capacity={capacity}, length={length}, offset={offset}, count={count}"
                    );
                    let expected_length = (length + count).min(capacity);
                    let expected_offset = (offset + count.saturating_sub(capacity - length)) % capacity;
                    assert_eq!(
                        view_params(&all),
                        (expected_length, Some((expected_offset, expected_length))),
                        "capacity={capacity}, length={length}, offset={offset}, count={count}"
                    );
                }
            }
        }
    }
}

#[uzu_test]
fn ring_accept_all_matches_contiguous_accept_between_selected_accepts() {
    for capacity in (1u32..=8).chain([16]) {
        let initial_indices: Vec<_> = (0..=capacity).map(|index| 2 * index + 1).collect();
        for count in [0, 1, capacity - 1, capacity, capacity + 1, 2 * capacity + 1, 1024] {
            let mut all = KVCacheState::ring(capacity);
            let mut selected = KVCacheState::ring(capacity);

            assert_eq!(
                accept(&mut all, &initial_indices),
                accept(&mut selected, &initial_indices),
                "before all: capacity={capacity}, count={count}"
            );
            assert_eq!(view_params(&all), view_params(&selected), "before all: capacity={capacity}, count={count}");
            assert_eq!(view_params(&all), (capacity, Some((1 % capacity, capacity))));

            let indices: Vec<_> = (0..count).collect();
            assert_eq!(
                accept_all(&mut all, count),
                accept(&mut selected, &indices),
                "all: capacity={capacity}, count={count}"
            );
            assert_eq!(view_params(&all), view_params(&selected), "all: capacity={capacity}, count={count}");
            assert_eq!(view_params(&all), (capacity, Some(((1 + count) % capacity, capacity))));

            assert_eq!(
                accept(&mut all, &[0, 2, 5]),
                accept(&mut selected, &[0, 2, 5]),
                "after all: capacity={capacity}, count={count}"
            );
            assert_eq!(view_params(&all), view_params(&selected), "after all: capacity={capacity}, count={count}");
            assert_eq!(view_params(&all), (capacity, Some(((1 + count + 3) % capacity, capacity))));
        }
    }
}
