//! The texture and sampler indices the shim hands out, which the runtime leaves to its consumer
//! (the runtime's README, "Set 1 and index grants"): each device grants the shim both classes'
//! whole ranges, and an object's index comes back for another object only once every command
//! buffer made before its release has completed (or gone uncommitted): the runtime asks that of
//! those committed before it, and one made before it may still be committed with the object.
//!
//! SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later

use metal2vulkan_runtime::{Device, IndexClass, NumberedSampler};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// One device's indices, and the command buffers in flight that hold released ones back.
pub(crate) struct Indices(Mutex<State>);

struct State {
    texture: Class,
    sampler: Class,
    /// The index each constexpr sampler took, by its state words: kept for the device's life, as
    /// pipeline states share them.
    constexprs: HashMap<[u64; 2], u32>,
    /// The number the next command buffer takes.
    next_commit: u64,
    /// The command buffers made and neither completed nor gone uncommitted.
    in_flight: BTreeSet<u64>,
}

/// One class's indices: those never handed out, from `next`, and those released, each with the
/// command buffer number that was next as it went.
struct Class {
    name: &'static str,
    next: u32,
    end: u32,
    released: VecDeque<(u32, u64)>,
}

impl Class {
    fn new(name: &'static str, range: Range<u32>) -> Class {
        Class { name, next: range.start, end: range.end, released: VecDeque::new() }
    }

    /// A fresh index, else the oldest released one whose earlier command buffers have all
    /// completed.
    fn take(&mut self, oldest_in_flight: Option<u64>) -> Result<u32, String> {
        if self.next < self.end {
            self.next += 1;
            return Ok(self.next - 1);
        }
        match self.released.front() {
            Some(&(index, released)) if oldest_in_flight.is_none_or(|oldest| oldest >= released) => {
                self.released.pop_front();
                Ok(index)
            }
            _ => Err(format!("every {} index is in use", self.name)),
        }
    }
}

impl Indices {
    /// The indices of `device`, every one of both classes granted to the shim.
    pub(crate) fn grant(device: &Device) -> Result<Arc<Indices>, String> {
        for class in [IndexClass::Texture, IndexClass::Sampler] {
            let range = class.range();
            device.grant_indices(class, range.start, range.end - range.start).map_err(|e| e.to_string())?;
        }
        Ok(Arc::new(Indices(Mutex::new(State {
            texture: Class::new("texture", IndexClass::Texture.range()),
            sampler: Class::new("sampler", IndexClass::Sampler.range()),
            constexprs: HashMap::new(),
            next_commit: 0,
            in_flight: BTreeSet::new(),
        }))))
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// An index of `class`, which `Held` gives back as it drops.
    pub(crate) fn take(self: &Arc<Self>, class: IndexClass) -> Result<Held, String> {
        let mut state = self.state();
        let oldest = state.in_flight.first().copied();
        let index = match class {
            IndexClass::Sampler => state.sampler.take(oldest)?,
            _ => state.texture.take(oldest)?,
        };
        Ok(Held { indices: Arc::clone(self), class, index })
    }

    /// The sampler indices of a pipeline state's numbered samplers: a constexpr sampler takes the
    /// index an equal one took first; a read's or a write's sampler takes none.
    pub(crate) fn sampler_ids(&self, samplers: &[NumberedSampler]) -> Result<Vec<u32>, String> {
        let mut state = self.state();
        let mut ids = Vec::with_capacity(samplers.len());
        for sampler in samplers {
            let id = match sampler {
                NumberedSampler::Constexpr(words) => match state.constexprs.get(words) {
                    Some(&index) => index,
                    None => {
                        let oldest = state.in_flight.first().copied();
                        let index = state.sampler.take(oldest)?;
                        state.constexprs.insert(*words, index);
                        index
                    }
                },
                _ => 0,
            };
            ids.push(id);
        }
        Ok(ids)
    }

    /// A new command buffer's number, in flight until `completed`.
    pub(crate) fn opened(&self) -> u64 {
        let mut state = self.state();
        let commit = state.next_commit;
        state.next_commit += 1;
        state.in_flight.insert(commit);
        commit
    }

    /// The command buffer completed, or went uncommitted.
    pub(crate) fn completed(&self, commit: u64) {
        self.state().in_flight.remove(&commit);
    }
}

/// An index an object holds, given back as the object goes.
pub(crate) struct Held {
    indices: Arc<Indices>,
    class: IndexClass,
    index: u32,
}

impl Held {
    pub(crate) fn index(&self) -> u32 {
        self.index
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut state = self.indices.state();
        let released = state.next_commit;
        let class = match self.class {
            IndexClass::Sampler => &mut state.sampler,
            _ => &mut state.texture,
        };
        class.released.push_back((self.index, released));
    }
}
