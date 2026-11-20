use std::sync::{Arc, Mutex};

use uzu_engine_macros::uzu_test;

use super::{TransformerLayerStateType, TransformerState};
use crate::{
    backends::{
        common::{Backend, CommandBuffer, Context},
        cpu::Cpu,
    },
    encodable_block::mixer::{Acceptance, MixerState},
};

#[derive(Debug, PartialEq)]
enum RecordedAcceptance {
    All(u32),
    Selected(Vec<u32>),
}

type Records = Arc<Mutex<Vec<(u32, RecordedAcceptance)>>>;

struct RecordingState {
    id: u32,
    records: Records,
}

impl MixerState<Cpu> for RecordingState {
    fn prepare(
        &mut self,
        _context_length: u32,
        _suffix_length: u32,
    ) -> Result<(), <Cpu as Backend>::Error> {
        Ok(())
    }

    fn encode_accept(
        &mut self,
        indices: &[u32],
        command_buffer: &mut <<Cpu as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Cpu as Backend>::Error> {
        self.encode_acceptance(Acceptance::Selected(indices), command_buffer)
    }

    fn encode_acceptance(
        &mut self,
        acceptance: Acceptance<'_>,
        _command_buffer: &mut <<Cpu as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Cpu as Backend>::Error> {
        let recorded = match acceptance {
            Acceptance::All(count) => RecordedAcceptance::All(count),
            Acceptance::Selected(indices) => RecordedAcceptance::Selected(indices.to_vec()),
        };
        self.records.lock().unwrap().push((self.id, recorded));
        Ok(())
    }
}

fn make_state(records: &Records) -> TransformerState<Cpu> {
    TransformerState {
        layer_states: Box::new([
            TransformerLayerStateType::Owned(Box::new(RecordingState {
                id: 0,
                records: records.clone(),
            })),
            TransformerLayerStateType::Shared(0),
            TransformerLayerStateType::Owned(Box::new(RecordingState {
                id: 2,
                records: records.clone(),
            })),
        ]),
        context_length: 100,
    }
}

#[uzu_test]
fn all_acceptance_reaches_owned_layers_without_materializing_indices() {
    let context = <Cpu as Backend>::Context::new().unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let records = Records::default();
    let mut state = make_state(&records);

    state.encode_acceptance(Acceptance::All(4), &mut command_buffer).unwrap();

    assert_eq!(state.context_length(), 104);
    assert_eq!(*records.lock().unwrap(), [(0, RecordedAcceptance::All(4)), (2, RecordedAcceptance::All(4))],);

    state.encode_acceptance(Acceptance::All(0), &mut command_buffer).unwrap();
    assert_eq!(state.context_length(), 104);
}

#[uzu_test]
fn legacy_and_selected_acceptance_preserve_indices_and_context_length() {
    let context = <Cpu as Backend>::Context::new().unwrap();
    let mut command_buffer = context.create_command_buffer(None, None).unwrap();
    let records = Records::default();
    let mut state = make_state(&records);

    state.encode_accept(&[0, 2], &mut command_buffer).unwrap();
    assert_eq!(state.context_length(), 102);
    state.encode_acceptance(Acceptance::Selected(&[1, 3]), &mut command_buffer).unwrap();
    assert_eq!(state.context_length(), 104);

    assert_eq!(
        *records.lock().unwrap(),
        [
            (0, RecordedAcceptance::Selected(vec![0, 2])),
            (2, RecordedAcceptance::Selected(vec![0, 2])),
            (0, RecordedAcceptance::Selected(vec![1, 3])),
            (2, RecordedAcceptance::Selected(vec![1, 3])),
        ],
    );
}
