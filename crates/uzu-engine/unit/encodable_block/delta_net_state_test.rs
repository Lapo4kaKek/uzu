use std::{
    mem::size_of_val,
    panic::{AssertUnwindSafe, catch_unwind},
};

use uzu_engine_macros::uzu_test;

use super::{DeltaNetState, DeltaNetSuffixStatus};
use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBuffer, CommandBufferEncoding, Context, Kernels, kernel::StateAdvanceKernel,
        },
        cpu::Cpu,
    },
    data_type::DataType,
    encodable_block::mixer::{Acceptance, MixerState},
    tests::helpers::{buffer_to_vec, create_buffer_with_data, create_context, submit_command_buffer},
};

const HEAD_DIM: usize = 128;
const CONV_STATE: [f32; 6] = [0.25, -1.5, 2.0, 3.5, -4.0, 5.25];

fn flat_state(
    context: &<Cpu as Backend>::Context,
    suffix_length: u32,
) -> DeltaNetState<Cpu> {
    let ssm_state: Vec<f32> = (0..HEAD_DIM * HEAD_DIM).map(|i| (i % 23) as f32 * 0.001 - 0.011).collect();
    DeltaNetState {
        conv_state: create_buffer_with_data::<Cpu, f32>(context, &CONV_STATE),
        ssm_state: create_buffer_with_data::<Cpu, f32>(context, &ssm_state),
        suffix_status: Some(DeltaNetSuffixStatus::Flat {
            suffix_length,
        }),
        state_advance: <<Cpu as Backend>::Kernels as Kernels>::StateAdvanceKernel::new(
            context,
            DataType::F32,
            HEAD_DIM as u32,
            1,
            1,
        )
        .expect("Failed to create StateAdvanceKernel"),
    }
}

fn buffers(state: &DeltaNetState<Cpu>) -> (Vec<f32>, Vec<f32>) {
    (buffer_to_vec(&state.conv_state), buffer_to_vec(&state.ssm_state))
}

#[uzu_test]
fn flat_accept_all_matches_explicit_indices() {
    let context = create_context::<Cpu>();
    for count in [1u32, 4] {
        let mut native = flat_state(&context, count);
        let mut reference = flat_state(&context, count);
        let before = buffers(&native);
        let indices: Vec<u32> = (0..count).collect();
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();

        let mixer_state: &mut dyn MixerState<Cpu> = &mut native;
        mixer_state.encode_acceptance(Acceptance::All(count), &mut command_buffer).unwrap();
        reference.encode_accept(&indices, &mut command_buffer).unwrap();
        submit_command_buffer(command_buffer);

        assert!(native.suffix_status.is_none());
        assert!(reference.suffix_status.is_none());
        assert_eq!(buffers(&native), before, "count={count}");
        assert_eq!(buffers(&reference), before, "count={count}");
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
        let before = buffers(&native);
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();

        let mixer_state: &mut dyn MixerState<Cpu> = &mut native;
        mixer_state.encode_acceptance(Acceptance::Selected(indices), &mut command_buffer).unwrap();
        reference.encode_accept(indices, &mut command_buffer).unwrap();
        submit_command_buffer(command_buffer);

        assert!(native.suffix_status.is_none());
        assert!(reference.suffix_status.is_none());
        assert_eq!(buffers(&native), before, "indices={indices:?}");
        assert_eq!(buffers(&reference), before, "indices={indices:?}");
    }
}

fn scratch_with_data(
    command_buffer: &mut <<Cpu as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    data: &[f32],
) -> <Cpu as Backend>::ScratchBuffer {
    let mut buffer = command_buffer.allocate_scratch(size_of_val(data)).unwrap();
    buffer.copyin(data);
    buffer
}

fn tree_state(
    command_buffer: &mut <<Cpu as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    parents: &[i32],
) -> DeltaNetState<Cpu> {
    let mut state = flat_state(command_buffer.context(), parents.len() as u32);
    let conv_states: Vec<f32> = (0..parents.len() * CONV_STATE.len()).map(|i| i as f32 + 10.0).collect();
    let k: Vec<f32> = (0..parents.len() * HEAD_DIM).map(|i| (i % HEAD_DIM) as f32 * 0.0001 + 0.01).collect();
    let v: Vec<f32> = (0..parents.len() * HEAD_DIM).map(|i| i as f32 * 0.001 + 0.1).collect();
    state.suffix_status = Some(DeltaNetSuffixStatus::Tree {
        conv_states: scratch_with_data(command_buffer, &conv_states),
        k: scratch_with_data(command_buffer, &k),
        v: scratch_with_data(command_buffer, &v),
        log_decay: scratch_with_data(command_buffer, &vec![-0.02; parents.len()]),
        beta: scratch_with_data(command_buffer, &vec![0.25; parents.len()]),
        parents: parents.into(),
    });
    state
}

#[uzu_test]
fn tree_accept_all_matches_explicit_indices() {
    let context = create_context::<Cpu>();
    for count in [1u32, 4] {
        let mut command_buffer = context.create_command_buffer(None, None).unwrap();
        let parents = [-1, 0, 1, 2, 3];
        let mut native = tree_state(&mut command_buffer, &parents);
        let mut reference = tree_state(&mut command_buffer, &parents);
        let before = buffers(&native);
        let indices: Vec<u32> = (0..count).collect();
        let row_start = (count as usize - 1) * CONV_STATE.len();
        let expected_conv: Vec<f32> = (row_start..row_start + CONV_STATE.len()).map(|i| i as f32 + 10.0).collect();

        let mixer_state: &mut dyn MixerState<Cpu> = &mut native;
        mixer_state.encode_acceptance(Acceptance::All(count), &mut command_buffer).unwrap();
        reference.encode_accept(&indices, &mut command_buffer).unwrap();
        submit_command_buffer(command_buffer);

        assert!(native.suffix_status.is_none());
        assert!(reference.suffix_status.is_none());
        let actual = buffers(&native);
        assert_eq!(actual.0, expected_conv, "count={count}");
        assert_ne!(actual.1, before.1, "count={count}");
        assert_eq!(actual, buffers(&reference), "count={count}");
    }
}

#[uzu_test]
fn tree_accept_selected_matches_explicit_indices() {
    let context = create_context::<Cpu>();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let parents = [-1, 0, 0, 1, 2];
    let indices = [0, 2, 4];
    let mut native = tree_state(&mut command_buffer, &parents);
    let mut reference = tree_state(&mut command_buffer, &parents);
    let before = buffers(&native);
    let row_start = 4 * CONV_STATE.len();
    let expected_conv: Vec<f32> = (row_start..row_start + CONV_STATE.len()).map(|i| i as f32 + 10.0).collect();

    let mixer_state: &mut dyn MixerState<Cpu> = &mut native;
    mixer_state.encode_acceptance(Acceptance::Selected(&indices), &mut command_buffer).unwrap();
    reference.encode_accept(&indices, &mut command_buffer).unwrap();
    submit_command_buffer(command_buffer);

    assert!(native.suffix_status.is_none());
    assert!(reference.suffix_status.is_none());
    let actual = buffers(&native);
    assert_eq!(actual.0, expected_conv);
    assert_ne!(actual.1, before.1);
    assert_eq!(actual, buffers(&reference));
}
