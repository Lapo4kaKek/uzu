use std::panic::{AssertUnwindSafe, catch_unwind};

use uzu_engine_macros::uzu_test;

use super::{ShortConvState, ShortConvStateSuffixStatus};
use crate::{
    backends::{
        common::{Backend, BufferMut, CommandBuffer, CommandBufferEncoding, Context},
        cpu::Cpu,
    },
    data_type::DataType,
    encodable_block::mixer::{Acceptance, MixerState},
    tests::helpers::{buffer_to_vec, create_buffer_with_data, create_context, submit_command_buffer},
};

const CONV_STATE: [f32; 6] = [0.25, -1.5, 2.0, 3.5, -4.0, 5.25];
const TRIE_ROWS: u32 = 5;

fn flat_state(
    context: &<Cpu as Backend>::Context,
    suffix_length: u32,
) -> ShortConvState<Cpu> {
    ShortConvState {
        conv_state: create_buffer_with_data::<Cpu, f32>(context, &CONV_STATE),
        suffix_state: Some(ShortConvStateSuffixStatus::Flat {
            suffix_length,
        }),
    }
}

#[uzu_test]
fn flat_accept_all_matches_explicit_indices() {
    let context = create_context::<Cpu>();
    for count in [1u32, 4] {
        let mut native = flat_state(&context, count);
        let mut reference = flat_state(&context, count);
        let indices: Vec<u32> = (0..count).collect();
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();

        let mixer_state: &mut dyn MixerState<Cpu> = &mut native;
        mixer_state.encode_acceptance(Acceptance::All(count), &mut command_buffer).unwrap();
        reference.encode_accept(&indices, &mut command_buffer).unwrap();
        submit_command_buffer(command_buffer);

        assert!(native.suffix_state.is_none());
        assert!(reference.suffix_state.is_none());
        assert_eq!(buffer_to_vec::<Cpu, f32>(&native.conv_state), CONV_STATE, "count={count}");
        assert_eq!(buffer_to_vec::<Cpu, f32>(&reference.conv_state), CONV_STATE, "count={count}");
    }
}

#[uzu_test]
fn flat_accept_all_rejects_partial_count() {
    let context = create_context::<Cpu>();
    for count in [1u32, 3] {
        for use_native in [false, true] {
            let mut state = flat_state(&context, 4);
            let indices: Vec<u32> = (0..count).collect();
            let mut command_buffer = context.create_command_buffer(None, None).unwrap();

            let result = catch_unwind(AssertUnwindSafe(|| {
                let mixer_state: &mut dyn MixerState<Cpu> = &mut state;
                if use_native {
                    mixer_state.encode_acceptance(Acceptance::All(count), &mut command_buffer).unwrap();
                } else {
                    mixer_state.encode_accept(&indices, &mut command_buffer).unwrap();
                }
            }));

            assert!(result.is_err(), "count={count}, use_native={use_native}");
        }
    }
}

#[uzu_test]
fn accept_all_rejects_zero_count() {
    let context = create_context::<Cpu>();
    for suffix_length in [1u32, 4] {
        for use_native in [false, true] {
            let mut state = flat_state(&context, suffix_length);
            let mut command_buffer = context.create_command_buffer(None, None).unwrap();

            let result = catch_unwind(AssertUnwindSafe(|| {
                let mixer_state: &mut dyn MixerState<Cpu> = &mut state;
                if use_native {
                    mixer_state.encode_acceptance(Acceptance::All(0), &mut command_buffer).unwrap();
                } else {
                    mixer_state.encode_accept(&[], &mut command_buffer).unwrap();
                }
            }));

            assert!(result.is_err(), "suffix_length={suffix_length}, use_native={use_native}");
        }
    }
}

#[uzu_test]
fn flat_accept_selected_matches_explicit_indices() {
    let context = create_context::<Cpu>();
    for indices in [&[0u32][..], &[0, 3], &[3]] {
        let suffix_length = indices.last().copied().unwrap() + 1;
        let mut native = flat_state(&context, suffix_length);
        let mut reference = flat_state(&context, suffix_length);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();

        let mixer_state: &mut dyn MixerState<Cpu> = &mut native;
        mixer_state.encode_acceptance(Acceptance::Selected(indices), &mut command_buffer).unwrap();
        reference.encode_accept(indices, &mut command_buffer).unwrap();
        submit_command_buffer(command_buffer);

        assert!(native.suffix_state.is_none());
        assert!(reference.suffix_state.is_none());
        assert_eq!(buffer_to_vec::<Cpu, f32>(&native.conv_state), CONV_STATE, "indices={indices:?}");
        assert_eq!(buffer_to_vec::<Cpu, f32>(&reference.conv_state), CONV_STATE, "indices={indices:?}");
    }
}

fn trie_state(
    command_buffer: &mut <<Cpu as Backend>::CommandBuffer as CommandBuffer>::Encoding
) -> ShortConvState<Cpu> {
    let mut state = flat_state(command_buffer.context(), TRIE_ROWS);
    let data: Vec<f32> = (0..TRIE_ROWS as usize * CONV_STATE.len()).map(|i| i as f32 + 10.0).collect();
    let mut conv_states = command_buffer.allocate_scratch_for_shape(&[TRIE_ROWS, 2, 3], DataType::F32).unwrap();
    conv_states.copyin(&data);
    state.suffix_state = Some(ShortConvStateSuffixStatus::Trie {
        conv_states,
    });
    state
}

#[uzu_test]
fn trie_accept_all_copies_last_accepted_row() {
    let context = create_context::<Cpu>();
    for count in [1u32, 4] {
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        let mut native = trie_state(&mut command_buffer);
        let mut reference = trie_state(&mut command_buffer);
        let indices: Vec<u32> = (0..count).collect();
        let row_start = (count as usize - 1) * CONV_STATE.len();
        let expected: Vec<f32> = (row_start..row_start + CONV_STATE.len()).map(|i| i as f32 + 10.0).collect();

        let mixer_state: &mut dyn MixerState<Cpu> = &mut native;
        mixer_state.encode_acceptance(Acceptance::All(count), &mut command_buffer).unwrap();
        reference.encode_accept(&indices, &mut command_buffer).unwrap();
        submit_command_buffer(command_buffer);

        assert!(native.suffix_state.is_none());
        assert!(reference.suffix_state.is_none());
        assert_eq!(buffer_to_vec::<Cpu, f32>(&native.conv_state), expected, "count={count}");
        assert_eq!(buffer_to_vec::<Cpu, f32>(&reference.conv_state), expected, "count={count}");
    }
}

#[uzu_test]
fn trie_accept_selected_matches_explicit_indices() {
    let context = create_context::<Cpu>();
    for indices in [&[0u32, 2, 4][..], &[0, 3], &[2]] {
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        let mut native = trie_state(&mut command_buffer);
        let mut reference = trie_state(&mut command_buffer);
        let row_start = *indices.last().unwrap() as usize * CONV_STATE.len();
        let expected: Vec<f32> = (row_start..row_start + CONV_STATE.len()).map(|i| i as f32 + 10.0).collect();

        let mixer_state: &mut dyn MixerState<Cpu> = &mut native;
        mixer_state.encode_acceptance(Acceptance::Selected(indices), &mut command_buffer).unwrap();
        reference.encode_accept(indices, &mut command_buffer).unwrap();
        submit_command_buffer(command_buffer);

        assert!(native.suffix_state.is_none());
        assert!(reference.suffix_state.is_none());
        assert_eq!(buffer_to_vec::<Cpu, f32>(&native.conv_state), expected, "indices={indices:?}");
        assert_eq!(buffer_to_vec::<Cpu, f32>(&reference.conv_state), expected, "indices={indices:?}");
    }
}
