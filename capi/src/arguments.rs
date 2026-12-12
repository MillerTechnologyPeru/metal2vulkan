//! Argument buffers in the C ABI: argument encoders (`MTLArgumentEncoder`), the addresses and
//! resource IDs a program writes into an argument buffer itself, and the `useResource` calls that
//! make what a function reaches through one resident.
//!
//! The runtime has no argument encoder: an encoder here is the translator's layout of the
//! argument buffer, whose words it writes through the host's mapping of the buffer it was given.
//!
//! SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later

use super::render::{M2vRenderEncoder, M2vSamplerState, M2vTexture};
use super::*;
use metal2vulkan::bind::{ArgumentBufferLayout, ArgumentDescriptor, ArgumentType, ARGUMENT_HANDLE_BYTES};
use metal2vulkan::metal::{BindingAccess, RenderStages, ResourceUsage, TextureType};
use metal2vulkan_runtime::Resource;

/// An argument encoder: its layout, and the argument buffer and offset it writes at.
pub struct M2vArgumentEncoder {
    layout: Arc<ArgumentBufferLayout>,
    target: Option<(Buffer, u64)>,
}

/// Where an argument lies in an argument buffer of a layout: its type, offset and the layout of
/// the argument buffer a pointer to one points to.
struct Place {
    ty: ArgumentType,
    offset: u64,
    nested: Option<Arc<ArgumentBufferLayout>>,
}

/// The argument at `index`, the last member that holds it, into a struct's members.
fn place(layout: &ArgumentBufferLayout, index: u32, base: u64) -> Option<Place> {
    layout.members.iter().rev().find_map(|m| {
        let at = index.checked_sub(m.id)?;
        let per = m.ids_per_element.max(1);
        let element = at / per;
        if element >= m.count {
            return None;
        }
        let offset = base.checked_add(m.offset)?.checked_add(m.stride.checked_mul(u64::from(element))?)?;
        match m.ty {
            ArgumentType::Struct => place(m.layout.as_ref()?, at % per, offset),
            ty => Some(Place { ty, offset, nested: m.layout.clone() }),
        }
    })
}

impl M2vArgumentEncoder {
    fn new(layout: ArgumentBufferLayout) -> M2vArgumentEncoder {
        M2vArgumentEncoder { layout: Arc::new(layout), target: None }
    }

    /// `setArgumentBuffer:startOffset:arrayElement:`: a buffer the host reaches, with room for
    /// the element; none clears it.
    fn set_target(&mut self, buffer: Option<&Buffer>, start_offset: u64, element: u64) -> Result<(), String> {
        let Some(buffer) = buffer else {
            self.target = None;
            return Ok(());
        };
        if buffer.contents().is_none() {
            return Err("an argument buffer the host does not reach (Private storage)".into());
        }
        let size = self.layout.encoded_length;
        let offset = element.checked_mul(size).and_then(|bytes| bytes.checked_add(start_offset));
        match offset.and_then(|offset| Some((offset, offset.checked_add(size)?))) {
            Some((offset, end)) if end <= buffer.length() => {
                self.target = Some((buffer.clone(), offset));
                Ok(())
            }
            _ => Err(format!("an argument buffer of {size} bytes past the buffer's {}", buffer.length())),
        }
    }

    /// The offset of the argument at `index`, of type `ty`, in the encoded bytes; an index the
    /// layout lacks writes at the start where the buffer has room, as Metal's encoder does.
    fn offset(&self, index: u32, ty: ArgumentType) -> Result<u64, String> {
        let Some(place) = place(&self.layout, index, 0) else {
            let room = self.target.as_ref().is_some_and(|(buffer, at)| {
                at.checked_add(ARGUMENT_HANDLE_BYTES).is_some_and(|end| end <= buffer.length())
            });
            return match room {
                true => Ok(0),
                false => Err(format!("no argument at index {index}")),
            };
        };
        if place.ty != ty {
            return Err(format!("the argument at index {index} is a {:?}, not a {ty:?}", place.ty));
        }
        Ok(place.offset)
    }

    /// Writes `word` at the argument at `index`, little endian, through the host's mapping.
    fn write(&self, ty: ArgumentType, index: u32, word: u64) -> Result<(), String> {
        let (buffer, at) = self.target.as_ref().ok_or("no argument buffer is set")?;
        let offset = at + self.offset(index, ty)?;
        let contents = buffer.contents().ok_or("the argument buffer lost its mapping")?;
        let bytes = word.to_le_bytes();
        // SAFETY: the target holds `encoded_length` bytes from `at`, past every argument's.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr().add(offset as usize), bytes.len()) };
        // A Managed buffer's device copy takes the bytes; any other ignores it.
        buffer.did_modify_range(offset, ARGUMENT_HANDLE_BYTES).map_err(|e| e.to_string())
    }
}

/// A Metal enum or option set from its raw value, or why not.
fn raw<T: TryFrom<u32>>(value: u32, what: &str) -> Result<T, String> {
    T::try_from(value).map_err(|_| format!("{value} is not a valid {what}"))
}

/// `MTLArgumentDescriptor`, enums as Metal's raw values.
#[repr(C)]
pub struct M2vArgumentDescriptor {
    pub data_type: u32,
    pub index: u32,
    pub array_length: u32,
    pub access: u32,
    pub texture_type: u32,
    pub constant_block_alignment: u32,
}

/// `newArgumentEncoderWithArguments:`.
#[no_mangle]
pub unsafe extern "C" fn m2v_device_new_argument_encoder_with_arguments(
    device: *const M2vDevice,
    arguments: *const M2vArgumentDescriptor,
    count: usize,
    error: *mut *mut c_char,
) -> *mut M2vArgumentEncoder {
    let device = handle!(device, error, ptr::null_mut());
    if arguments.is_null() && count > 0 {
        return fail(error, "arguments is NULL", ptr::null_mut());
    }
    let entries = if count == 0 { &[][..] } else { std::slice::from_raw_parts(arguments, count) };
    let mut descriptors = Vec::with_capacity(entries.len());
    for entry in entries {
        let data_type = check!(DataType::try_from(entry.data_type), error, ptr::null_mut());
        let mut descriptor = ArgumentDescriptor::new(data_type, entry.index);
        descriptor.array_length = entry.array_length;
        descriptor.access =
            check!(raw::<BindingAccess>(entry.access, "MTLBindingAccess"), error, ptr::null_mut());
        descriptor.texture_type =
            check!(raw::<TextureType>(entry.texture_type, "MTLTextureType"), error, ptr::null_mut());
        descriptor.constant_block_alignment = entry.constant_block_alignment;
        descriptors.push(descriptor);
    }
    let _ = device;
    let layout = check!(
        ArgumentBufferLayout::from_descriptors(&descriptors).map_err(|why| format!("{why:?}")),
        error,
        ptr::null_mut()
    );
    boxed(M2vArgumentEncoder::new(layout))
}

/// `newArgumentEncoderWithBufferIndex:`.
#[no_mangle]
pub unsafe extern "C" fn m2v_function_new_argument_encoder_with_buffer_index(
    function: *const M2vFunction,
    index: u32,
    error: *mut *mut c_char,
) -> *mut M2vArgumentEncoder {
    let function = handle!(function, error, ptr::null_mut());
    let layout = function
        .function
        .argument_buffer_layout(index, function.constants(), &Budget::standard())
        .map_err(|why| format!("{why:?}"));
    boxed(M2vArgumentEncoder::new(check!(layout, error, ptr::null_mut())))
}

/// `newArgumentEncoderForBufferAtIndex:`.
#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_new_for_buffer_at_index(
    encoder: *const M2vArgumentEncoder,
    index: u32,
    error: *mut *mut c_char,
) -> *mut M2vArgumentEncoder {
    let encoder = handle!(encoder, error, ptr::null_mut());
    let nested = place(&encoder.layout, index, 0)
        .filter(|place| place.ty == ArgumentType::Buffer)
        .and_then(|place| place.nested)
        .ok_or_else(|| format!("no argument buffer is at index {index}"));
    let nested = check!(nested, error, ptr::null_mut());
    boxed(M2vArgumentEncoder { layout: nested, target: None })
}

#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_release(encoder: *mut M2vArgumentEncoder) {
    release(encoder)
}

/// `encodedLength`; 0 for a NULL encoder.
#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_encoded_length(encoder: *const M2vArgumentEncoder) -> u64 {
    encoder.as_ref().map_or(0, |encoder| encoder.layout.encoded_length)
}

/// `alignment`; 0 for a NULL encoder.
#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_alignment(encoder: *const M2vArgumentEncoder) -> u64 {
    encoder.as_ref().map_or(0, |encoder| encoder.layout.alignment)
}

/// `setArgumentBuffer:offset:`; a NULL buffer sets none.
#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_set_argument_buffer(
    encoder: *mut M2vArgumentEncoder,
    buffer: *const M2vBuffer,
    offset: u64,
    error: *mut *mut c_char,
) -> bool {
    let Some(encoder) = encoder.as_mut() else { return fail(error, "the encoder is NULL", false) };
    check!(encoder.set_target(buffer.as_ref().map(|b| &b.0), offset, 0), error, false);
    true
}

/// `setArgumentBuffer:startOffset:arrayElement:`.
#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_set_argument_buffer_array_element(
    encoder: *mut M2vArgumentEncoder,
    buffer: *const M2vBuffer,
    start_offset: u64,
    array_element: u64,
    error: *mut *mut c_char,
) -> bool {
    let Some(encoder) = encoder.as_mut() else { return fail(error, "the encoder is NULL", false) };
    check!(encoder.set_target(buffer.as_ref().map(|b| &b.0), start_offset, array_element), error, false);
    true
}

/// `setBuffer:offset:atIndex:`; a NULL buffer writes 0.
#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_set_buffer(
    encoder: *const M2vArgumentEncoder,
    buffer: *const M2vBuffer,
    offset: u64,
    index: u32,
    error: *mut *mut c_char,
) -> bool {
    let encoder = handle!(encoder, error, false);
    let word = match buffer.as_ref() {
        None => 0,
        Some(buffer) if offset >= buffer.0.length() => {
            return fail(error, format!("offset {offset} past the buffer's {} bytes", buffer.0.length()), false)
        }
        Some(buffer) => buffer.0.gpu_address().wrapping_add(offset),
    };
    check!(encoder.write(ArgumentType::Buffer, index, word), error, false);
    true
}

/// `setTexture:atIndex:`; a NULL texture writes 0.
#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_set_texture(
    encoder: *const M2vArgumentEncoder,
    texture: *const M2vTexture,
    index: u32,
    error: *mut *mut c_char,
) -> bool {
    let encoder = handle!(encoder, error, false);
    let word = texture.as_ref().map_or(0, |texture| texture.0.gpu_resource_id().to_bits());
    check!(encoder.write(ArgumentType::Texture, index, word), error, false);
    true
}

/// `setSamplerState:atIndex:`; a NULL sampler state writes 0.
#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_set_sampler_state(
    encoder: *const M2vArgumentEncoder,
    sampler: *const M2vSamplerState,
    index: u32,
    error: *mut *mut c_char,
) -> bool {
    let encoder = handle!(encoder, error, false);
    let word = sampler.as_ref().map_or(0, |sampler| sampler.0.gpu_resource_id().to_bits());
    check!(encoder.write(ArgumentType::Sampler, index, word), error, false);
    true
}

/// `constantDataAtIndex:`: where the program writes the constant, in the argument buffer.
#[no_mangle]
pub unsafe extern "C" fn m2v_argument_encoder_constant_data(
    encoder: *const M2vArgumentEncoder,
    index: u32,
    error: *mut *mut c_char,
) -> *mut c_void {
    let encoder = handle!(encoder, error, ptr::null_mut());
    let Some((buffer, at)) = encoder.target.as_ref() else {
        return fail(error, "no argument buffer is set", ptr::null_mut());
    };
    let Some(contents) = buffer.contents() else {
        return fail(error, "the argument buffer lost its mapping", ptr::null_mut());
    };
    // An index the layout lacks is the start, as Metal's encoder answers.
    let offset = place(&encoder.layout, index, 0).map_or(0, |place| place.offset);
    contents.as_ptr().wrapping_add((at + offset) as usize).cast()
}

// MARK: Addresses and resource IDs

/// `gpuAddress`: what a program writes for the buffer in an argument buffer; 0 for NULL.
#[no_mangle]
pub unsafe extern "C" fn m2v_buffer_gpu_address(buffer: *const M2vBuffer) -> u64 {
    buffer.as_ref().map_or(0, |buffer| buffer.0.gpu_address())
}

/// `gpuResourceID`; 0 for NULL.
#[no_mangle]
pub unsafe extern "C" fn m2v_texture_gpu_resource_id(texture: *const M2vTexture) -> u64 {
    texture.as_ref().map_or(0, |texture| texture.0.gpu_resource_id().to_bits())
}

/// `gpuResourceID`; 0 for NULL.
#[no_mangle]
pub unsafe extern "C" fn m2v_sampler_state_gpu_resource_id(sampler: *const M2vSamplerState) -> u64 {
    sampler.as_ref().map_or(0, |sampler| sampler.0.gpu_resource_id().to_bits())
}

// MARK: Residency

/// The one resource of a `useResource` call: a buffer or a texture.
unsafe fn resource<'a>(
    buffer: *const M2vBuffer,
    texture: *const M2vTexture,
) -> Result<Resource<'a>, &'static str> {
    match (buffer.as_ref(), texture.as_ref()) {
        (Some(buffer), None) => Ok(Resource::Buffer(&buffer.0)),
        (None, Some(texture)) => Ok(Resource::Texture(&texture.0)),
        _ => Err("exactly one of buffer and texture must be given"),
    }
}

/// `MTLResourceUsage` as the runtime takes it: read, write and sample.
fn usage(usage: ResourceUsage) -> metal2vulkan_runtime::ResourceUsage {
    use metal2vulkan_runtime::ResourceUsage as Usage;
    [(ResourceUsage::READ, Usage::READ), (ResourceUsage::WRITE, Usage::WRITE), (ResourceUsage::SAMPLE, Usage::SAMPLE)]
        .into_iter()
        .filter(|(metal, _)| usage.contains(*metal))
        .map(|(_, runtime)| runtime)
        .reduce(|all, one| all | one)
        // No usage at all is a read, as the least a resource is resident for.
        .unwrap_or(Usage::READ)
}

/// `useResource:usage:stages:` of a render encoder, for a buffer or a texture (the other NULL).
#[no_mangle]
pub unsafe extern "C" fn m2v_render_encoder_use_resource(
    encoder: *mut M2vRenderEncoder,
    buffer: *const M2vBuffer,
    texture: *const M2vTexture,
    usage: u32,
    stages: u32,
    error: *mut *mut c_char,
) -> bool {
    let Some(encoder) = encoder.as_mut().and_then(|e| e.0.as_mut()) else {
        return fail(error, "the encoder is NULL or ended", false);
    };
    let resource = check!(resource(buffer, texture), error, false);
    let usage = check!(raw::<ResourceUsage>(usage, "MTLResourceUsage"), error, false);
    // The runtime makes the resource resident for every stage.
    check!(raw::<RenderStages>(stages, "MTLRenderStages"), error, false);
    check!(encoder.use_resource(resource, self::usage(usage)), error, false);
    true
}

/// `useResource:usage:` of a compute encoder, for a buffer or a texture (the other NULL).
#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_use_resource(
    encoder: *mut M2vComputeEncoder,
    buffer: *const M2vBuffer,
    texture: *const M2vTexture,
    usage: u32,
    error: *mut *mut c_char,
) -> bool {
    let Some(encoder) = encoder.as_mut().and_then(|e| e.0.as_mut()) else {
        return fail(error, "the encoder is NULL or ended", false);
    };
    let resource = check!(resource(buffer, texture), error, false);
    let usage = check!(raw::<ResourceUsage>(usage, "MTLResourceUsage"), error, false);
    check!(encoder.use_resource(resource, self::usage(usage)), error, false);
    true
}
