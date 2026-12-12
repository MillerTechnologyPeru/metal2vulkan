//! metal2vulkan's C ABI (`include/metal2vulkan.h`): each Metal object of the runtime behind an
//! opaque handle, a boxed clone of it (a retain), freed by its `_release`.
//!
//! SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later

#![allow(clippy::missing_safety_doc)]

use metal2vulkan::library::{
    Function, FunctionConstantValue, FunctionConstantValues, FunctionStage, Library, LibraryType,
};
use metal2vulkan::metal::DataType;
use metal2vulkan::pipeline::FunctionDescriptor;
use metal2vulkan::reflection::FunctionProperties;
use metal2vulkan::Budget;
use metal2vulkan_runtime::{
    Block, Buffer, CommandBuffer, CommandBufferStatus, CommandQueue, ComputeCommandEncoder,
    ComputePipelineDescriptor, ComputePipelineState, Device, DeviceOptions, DispatchType, Instance,
    MemoryClass, StageSource, MAX_BUFFER_LENGTH,
};
use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt::Display;
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

pub const ABI_VERSION: u32 = 11;

/// What every handle of one device shares: the device, what Metal's queries answer of it, and the
/// indices its textures and samplers take (`indices.rs`).
pub(crate) struct Shared {
    pub(crate) device: Device,
    name: CString,
    registry_id: u64,
    properties: M2vDeviceProperties,
    pub(crate) indices: Arc<indices::Indices>,
    /// The shim's own queue, for the copy into a new Private buffer.
    uploads: OnceLock<CommandQueue>,
}

pub struct M2vDevice {
    pub(crate) device: Device,
    pub(crate) shared: Arc<Shared>,
}

/// A buffer, and the blocks under it, which the runtime leaves its consumer to take.
pub struct M2vBuffer(pub(crate) Buffer, #[allow(dead_code)] Vec<Block>);
pub struct M2vLibrary(Library);

/// A function: the translator's, with the constant values it was made with, as the runtime
/// leaves a library and its functions to the translator.
pub struct M2vFunction {
    pub(crate) function: Function,
    constants: FunctionConstantValues,
    /// Made with constant values (`newFunctionWithName:constantValues:error:`).
    specialized: bool,
    name: CString,
}

/// A compute pipeline state, and the descriptor it was made of, which its reflection is built
/// from: the runtime builds none.
pub struct M2vComputePipeline(pub(crate) ComputePipelineState, pub(crate) ComputePipelineDescriptor);
pub struct M2vCommandQueue(CommandQueue, Arc<indices::Indices>);

/// A command buffer, and its number among the device's command buffers in flight (`indices.rs`).
pub struct M2vCommandBuffer {
    pub(crate) buffer: CommandBuffer,
    indices: Arc<indices::Indices>,
    number: u64,
}
pub struct M2vComputeEncoder(pub(crate) Option<ComputeCommandEncoder>);

impl Drop for M2vCommandBuffer {
    fn drop(&mut self) {
        // One never committed runs no handler.
        if self.buffer.status() == CommandBufferStatus::NotEnqueued {
            self.indices.completed(self.number);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2vSize {
    width: u64,
    height: u64,
    depth: u64,
}

impl M2vSize {
    /// The size as the runtime takes it, or why not.
    pub(crate) fn words(self, what: &str) -> Result<[u32; 3], String> {
        let word = |value: u64| {
            u32::try_from(value).map_err(|_| format!("{what} {value} is past 32 bits"))
        };
        Ok([word(self.width)?, word(self.height)?, word(self.depth)?])
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2vDeviceProperties {
    registry_id: u64,
    max_buffer_length: u64,
    max_threads_per_threadgroup: M2vSize,
    max_threadgroup_memory_length: u64,
    kind: u32,
    has_unified_memory: bool,
    argument_buffers_support: u32,
    read_write_texture_support: u32,
    vendor_id: u32,
    device_id: u32,
    device_uuid: [u8; 16],
}

/// A message for `*error`, which `m2v_string_free` frees.
fn c_string(text: impl Display) -> *mut c_char {
    let text = text.to_string().replace('\0', " ");
    CString::new(text).map(CString::into_raw).unwrap_or(ptr::null_mut())
}

unsafe fn fail<T>(error: *mut *mut c_char, message: impl Display, value: T) -> T {
    if !error.is_null() {
        *error = c_string(message);
    }
    value
}

/// The handle's value, or a failure for a NULL handle.
macro_rules! handle {
    ($pointer:expr, $error:expr, $failed:expr) => {
        match $pointer.as_ref() {
            Some(value) => value,
            None => return fail($error, concat!(stringify!($pointer), " is NULL"), $failed),
        }
    };
}

/// A handle's result, or its error.
macro_rules! check {
    ($result:expr, $error:expr, $failed:expr) => {
        match $result {
            Ok(value) => value,
            Err(why) => return fail($error, why, $failed),
        }
    };
}

fn boxed<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}

unsafe fn release<T>(pointer: *mut T) {
    if !pointer.is_null() {
        drop(Box::from_raw(pointer));
    }
}

fn device_handle(shared: &Arc<Shared>) -> *mut M2vDevice {
    boxed(M2vDevice { device: shared.device.clone(), shared: Arc::clone(shared) })
}

// MARK: The devices

/// The instance every device is made of, and each device made while a handle of it lives, by
/// registry ID: one device per physical device, as Metal's.
struct Registry {
    instance: Instance,
    devices: Vec<(u64, Weak<Shared>)>,
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

/// `registryID` of a device with `uuid`: its two halves, little-endian, exclusive-ored, and 1
/// when that is 0 (Metal never answers 0).
fn registry_id(uuid: &[u8; 16]) -> u64 {
    let half = |at: usize| u64::from_le_bytes(uuid[at..at + 8].try_into().expect("eight bytes"));
    match half(0) ^ half(8) {
        0 => 1,
        id => id,
    }
}

/// The directory the devices keep their lowered functions and pipeline cache in:
/// `$XDG_CACHE_HOME/metal2vulkan`, or `~/.cache/metal2vulkan`, each only as an absolute path.
fn cache_dir() -> Option<PathBuf> {
    let absolute = |name: &str| std::env::var_os(name).map(PathBuf::from).filter(|path| path.is_absolute());
    absolute("XDG_CACHE_HOME")
        .or_else(|| absolute("HOME").map(|home| home.join(".cache")))
        .map(|base| base.join("metal2vulkan"))
}

/// What Metal's queries answer of a physical device, read once its device is made: its name, its
/// kind, and the order `MTLCopyAllDevices` lists it in (discrete, integrated, virtual, CPU,
/// other).
struct Identity {
    name: String,
    kind: u32,
    vendor_id: u32,
    device_id: u32,
    uuid: [u8; 16],
    /// The size of its largest device-local heap.
    device_local_heap: Option<u64>,
}

/// # Safety
///
/// `physical` is `instance`'s.
unsafe fn identity(instance: &ash::Instance, physical: ash::vk::PhysicalDevice) -> Identity {
    use ash::vk;
    let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut v11);
    instance.get_physical_device_properties2(physical, &mut properties);
    let core = properties.properties;
    let memory = instance.get_physical_device_memory_properties(physical);
    let heaps = &memory.memory_heaps[..(memory.memory_heap_count as usize).min(vk::MAX_MEMORY_HEAPS)];
    Identity {
        name: core.device_name_as_c_str().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default(),
        kind: match core.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 0,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
            vk::PhysicalDeviceType::CPU => 3,
            _ => 4,
        },
        vendor_id: core.vendor_id,
        device_id: core.device_id,
        uuid: v11.device_uuid,
        device_local_heap: heaps
            .iter()
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .max(),
    }
}

/// A new device's shared state: Metal's answers of it, and every index granted.
fn shared(device: Device, identity: Identity) -> Result<Arc<Shared>, String> {
    let metal = device.translator().metal_properties();
    // Metal's rule: three quarters of the working set, to 16 KiB, within what the runtime binds.
    let max_buffer_length = identity
        .device_local_heap
        .map_or(metal.max_buffer_length, |heap| metal.max_buffer_length.min(heap / 4 * 3 / (16 << 10) * (16 << 10)))
        .min(MAX_BUFFER_LENGTH);
    let [width, height, depth] = metal.max_threads_per_threadgroup.map(u64::from);
    let registry_id = registry_id(&identity.uuid);
    let properties = M2vDeviceProperties {
        registry_id,
        max_buffer_length,
        max_threads_per_threadgroup: M2vSize { width, height, depth },
        max_threadgroup_memory_length: u64::from(device.max_threadgroup_memory_length()),
        kind: identity.kind,
        has_unified_memory: device.has_unified_memory(),
        argument_buffers_support: device.argument_buffers_support().as_raw(),
        read_write_texture_support: device.read_write_texture_support().as_raw(),
        vendor_id: identity.vendor_id,
        device_id: identity.device_id,
        device_uuid: identity.uuid,
    };
    let indices = indices::Indices::grant(&device)?;
    Ok(Arc::new(Shared {
        device,
        name: CString::new(identity.name.replace('\0', " ")).unwrap_or_default(),
        registry_id,
        properties,
        indices,
        uploads: OnceLock::new(),
    }))
}

/// `MTLCopyAllDevices`: a device of each physical device the runtime opens, preferred first. A
/// device that lives is answered again. A physical device the runtime does not open is left out;
/// where it opens none, the failure says why each was left.
fn all_devices() -> Result<Vec<Arc<Shared>>, String> {
    let mut registry = REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
    if registry.is_none() {
        let instance = Instance::new(&[]).map_err(|e| e.to_string())?;
        *registry = Some(Registry { instance, devices: Vec::new() });
    }
    let registry = registry.as_mut().expect("made above");
    registry.devices.retain(|(_, device)| device.strong_count() > 0);
    let (_, raw) = registry.instance.raw();
    let mut physical: Vec<_> = registry
        .instance
        .physical_devices()
        .map_err(|e| e.to_string())?
        .into_iter()
        // SAFETY: each physical device is the instance's.
        .map(|physical| (unsafe { identity(raw, physical.raw()) }, physical))
        .collect();
    physical.sort_by_key(|(identity, _)| identity.kind);
    let mut devices = Vec::new();
    let mut refused = Vec::new();
    for (identity, physical) in physical {
        let id = registry_id(&identity.uuid);
        if let Some(live) = registry.devices.iter().find(|(at, _)| *at == id).and_then(|(_, d)| d.upgrade()) {
            devices.push(live);
            continue;
        }
        let mut options = DeviceOptions::default();
        options.pipeline_cache_dir = cache_dir();
        let name = identity.name.clone();
        let made = Device::new(&physical, options).map_err(|e| e.to_string()).and_then(|device| shared(device, identity));
        match made {
            Ok(device) => {
                registry.devices.push((id, Arc::downgrade(&device)));
                devices.push(device);
            }
            Err(why) => refused.push(format!("{name}: {why}")),
        }
    }
    if devices.is_empty() && !refused.is_empty() {
        return Err(format!("no device opens: {}", refused.join("; ")));
    }
    Ok(devices)
}

impl Shared {
    /// The shim's own queue.
    fn uploads(&self) -> Result<&CommandQueue, String> {
        if let Some(queue) = self.uploads.get() {
            return Ok(queue);
        }
        let queue = self.device.new_command_queue(1).map_err(|e| e.to_string())?;
        Ok(self.uploads.get_or_init(|| queue))
    }
}

/// `MTLResourceOptions`' storage mode: 0 Shared, 1 Managed, 2 Private, 3 Memoryless. The CPU
/// cache and hazard tracking modes change nothing here, and only Metal's defined bits are taken.
pub(crate) fn storage_mode(options: u64) -> Result<u64, String> {
    const DEFINED: u64 = 0xf | (0xf << 4) | (0x3 << 8) | (1 << 20) | (1 << 24);
    let (cache, storage, hazard) = (options & 0xf, (options >> 4) & 0xf, (options >> 8) & 0x3);
    if options & !DEFINED != 0 || cache > 1 || storage > 3 || hazard > 2 {
        return Err(format!("{options:#x} is not a valid MTLResourceOptions"));
    }
    Ok(storage)
}

/// `newBufferWithLength:options:`, or with `bytes`, `newBufferWithBytes:length:options:`: the
/// buffer in a block of its own.
fn new_buffer(shared: &Shared, bytes: Option<&[u8]>, length: u64, options: u64) -> Result<M2vBuffer, String> {
    let device = &shared.device;
    let of_rt = |e: metal2vulkan_runtime::Error| e.to_string();
    let max = shared.properties.max_buffer_length;
    if length == 0 || length > max {
        return Err(format!("a buffer of {length} bytes, outside 1 to maxBufferLength {max}"));
    }
    let fill = |buffer: &Buffer| {
        let contents = buffer.contents().expect("a Shared block is mapped").as_ptr();
        // SAFETY: the buffer's `length` mapped bytes, which nothing else reaches yet.
        unsafe {
            match bytes {
                Some(bytes) => ptr::copy_nonoverlapping(bytes.as_ptr(), contents, bytes.len()),
                None => ptr::write_bytes(contents, 0, length as usize),
            }
        }
    };
    match storage_mode(options)? {
        0 => {
            let block = device.take_block(MemoryClass::Shared, length).map_err(of_rt)?;
            let buffer = device.new_buffer(block.id, 0, length, bytes.is_none().then_some(0)).map_err(of_rt)?;
            if bytes.is_some() {
                fill(&buffer);
            }
            Ok(M2vBuffer(buffer, vec![block]))
        }
        1 => {
            // The consumer's bytes, and a device copy where the device keeps one.
            let block = device.take_block(MemoryClass::Shared, length).map_err(of_rt)?;
            let copy = match device.has_unified_memory() {
                true => None,
                false => Some(device.take_block(MemoryClass::Private, length).map_err(of_rt)?),
            };
            // The device copy takes the bytes at the next commit, after the fill here; with none,
            // it is zeroed instead.
            let copied = if bytes.is_some() { length } else { 0 };
            let buffer = device
                .new_managed_buffer((block.id, 0), copy.as_ref().map(|copy| (copy.id, 0)), length, copied)
                .map_err(of_rt)?;
            fill(&buffer);
            Ok(M2vBuffer(buffer, std::iter::once(block).chain(copy).collect()))
        }
        2 => {
            let block = device.take_block(MemoryClass::Private, length).map_err(of_rt)?;
            if bytes.is_none() {
                let buffer = device.new_buffer(block.id, 0, length, Some(0)).map_err(of_rt)?;
                return Ok(M2vBuffer(buffer, vec![block]));
            }
            let buffer = device.new_buffer(block.id, 0, length, None).map_err(of_rt)?;
            // The bytes go through a Shared buffer and a copy the shim waits for.
            let staging = device.take_block(MemoryClass::Shared, length).map_err(of_rt)?;
            let source = device.new_buffer(staging.id, 0, length, None).map_err(of_rt)?;
            fill(&source);
            let commands = shared.uploads()?.command_buffer().map_err(of_rt)?;
            let mut blit = commands.blit_command_encoder().map_err(of_rt)?;
            blit.copy_from_buffer_to_buffer(&source, 0, &buffer, 0, length).map_err(of_rt)?;
            blit.end_encoding();
            commands.commit().map_err(of_rt)?;
            commands.wait_until_completed().map_err(of_rt)?;
            match commands.error() {
                Some(why) => Err(format!("the copy of the bytes failed: {why:?}")),
                None => Ok(M2vBuffer(buffer, vec![block])),
            }
        }
        _ => Err("a buffer of memoryless storage".into()),
    }
}

/// The sampler indices of a pipeline state's numbered samplers (`Indices::sampler_ids`), where
/// a refusal keeps its reason in `refused`: the runtime's call answers one of its own errors.
pub(crate) fn sampler_ids(
    indices: &indices::Indices,
    samplers: &[metal2vulkan_runtime::NumberedSampler],
    refused: &mut Option<String>,
) -> Result<Vec<u32>, metal2vulkan_runtime::Error> {
    indices.sampler_ids(samplers).map_err(|why| {
        *refused = Some(why);
        metal2vulkan_runtime::Error::Quiesced
    })
}

/// `supportsFamily:`. The runtime audits no family against Apple's feature set tables, as the old
/// one did row by row, so the shim claims only Common1 and Common2, whose rows every device above
/// the runtime's floor holds, and no other family.
fn supports_family(_shared: &Shared, family: i64) -> bool {
    matches!(family, 3001 | 3002)
}

/// `newFunctionWithName:`'s function, which a dynamic library has none of.
fn library_function(library: &Library, name: &str) -> Result<Function, String> {
    if library.library_type() == LibraryType::Dynamic {
        return Err("a dynamic library makes no function".into());
    }
    library.function(name).map_err(|e| e.to_string())
}

impl M2vFunction {
    /// The function as a pipeline stage takes it.
    pub(crate) fn function_descriptor(&self) -> FunctionDescriptor {
        let mut descriptor = FunctionDescriptor::new(self.function.clone()).with_specialized(self.specialized);
        descriptor.constants = self.constants.clone();
        descriptor
    }

    /// What `MTLFunction` states of the function, of its constants where it was made with them.
    pub(crate) fn properties(&self) -> Result<FunctionProperties, String> {
        let budget = Budget::standard();
        match self.specialized {
            true => self.function.specialized_properties(&self.constants, &budget),
            false => self.function.properties(&budget),
        }
        .map_err(|e| e.to_string())
    }

    /// The function's constant values.
    pub(crate) fn constants(&self) -> &FunctionConstantValues {
        &self.constants
    }
}

#[no_mangle]
pub extern "C" fn m2v_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub unsafe extern "C" fn m2v_string_free(string: *mut c_char) {
    if !string.is_null() {
        drop(CString::from_raw(string));
    }
}

// MARK: Devices

#[no_mangle]
pub unsafe extern "C" fn m2v_copy_all_devices(
    devices: *mut *mut M2vDevice,
    capacity: usize,
    error: *mut *mut c_char,
) -> i64 {
    let all = check!(all_devices(), error, -1);
    let count = all.len();
    for (i, device) in all.iter().enumerate().take(if devices.is_null() { 0 } else { capacity }) {
        *devices.add(i) = device_handle(device);
    }
    count as i64
}

#[no_mangle]
pub unsafe extern "C" fn m2v_device_retain(device: *mut M2vDevice) -> *mut M2vDevice {
    match device.as_ref() {
        Some(device) => device_handle(&device.shared),
        None => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn m2v_device_release(device: *mut M2vDevice) {
    release(device)
}

#[no_mangle]
pub unsafe extern "C" fn m2v_device_same(a: *const M2vDevice, b: *const M2vDevice) -> bool {
    match (a.as_ref(), b.as_ref()) {
        // One device per physical device while a handle lives.
        (Some(a), Some(b)) => a.shared.registry_id == b.shared.registry_id,
        _ => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn m2v_device_name(device: *const M2vDevice) -> *const c_char {
    device.as_ref().map_or(ptr::null(), |device| device.shared.name.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn m2v_device_properties_get(
    device: *const M2vDevice,
    properties: *mut M2vDeviceProperties,
) {
    let (Some(device), Some(out)) = (device.as_ref(), properties.as_mut()) else { return };
    *out = device.shared.properties;
}

#[no_mangle]
pub unsafe extern "C" fn m2v_device_supports_family(device: *const M2vDevice, family: i64) -> bool {
    device.as_ref().is_some_and(|device| supports_family(&device.shared, family))
}

#[no_mangle]
pub unsafe extern "C" fn m2v_device_supports_texture_sample_count(
    device: *const M2vDevice,
    count: u64,
) -> i32 {
    match device.as_ref() {
        Some(device) => {
            i32::from(u32::try_from(count).is_ok_and(|count| device.device.supports_texture_sample_count(count)))
        }
        None => -1,
    }
}

// MARK: Buffers

#[no_mangle]
pub unsafe extern "C" fn m2v_device_new_buffer(
    device: *const M2vDevice,
    bytes: *const c_void,
    length: u64,
    options: u64,
    error: *mut *mut c_char,
) -> *mut M2vBuffer {
    let device = handle!(device, error, ptr::null_mut());
    let bytes = (!bytes.is_null()).then(|| std::slice::from_raw_parts(bytes.cast::<u8>(), length as usize));
    boxed(check!(new_buffer(&device.shared, bytes, length, options), error, ptr::null_mut()))
}

#[no_mangle]
pub unsafe extern "C" fn m2v_buffer_release(buffer: *mut M2vBuffer) {
    release(buffer)
}

#[no_mangle]
pub unsafe extern "C" fn m2v_buffer_length(buffer: *const M2vBuffer) -> u64 {
    buffer.as_ref().map_or(0, |buffer| buffer.0.length())
}

#[no_mangle]
pub unsafe extern "C" fn m2v_buffer_contents(buffer: *const M2vBuffer) -> *mut c_void {
    buffer
        .as_ref()
        .and_then(|buffer| buffer.0.contents())
        .map_or(ptr::null_mut(), |contents| contents.as_ptr().cast())
}

#[no_mangle]
pub unsafe extern "C" fn m2v_buffer_did_modify_range(
    buffer: *const M2vBuffer,
    location: u64,
    length: u64,
    error: *mut *mut c_char,
) -> bool {
    let buffer = handle!(buffer, error, false);
    check!(buffer.0.did_modify_range(location, length), error, false);
    true
}

// MARK: Libraries and functions

#[no_mangle]
pub unsafe extern "C" fn m2v_device_new_library_with_data(
    device: *const M2vDevice,
    data: *const c_void,
    length: usize,
    error: *mut *mut c_char,
) -> *mut M2vLibrary {
    let device = handle!(device, error, ptr::null_mut());
    if data.is_null() {
        return fail(error, "data is NULL", ptr::null_mut());
    }
    let _ = device;
    let data = std::slice::from_raw_parts(data.cast::<u8>(), length);
    // `newLibraryWithData:error:` takes a metallib alone.
    boxed(M2vLibrary(check!(Library::from_metallib(data), error, ptr::null_mut())))
}

#[no_mangle]
pub unsafe extern "C" fn m2v_library_release(library: *mut M2vLibrary) {
    release(library)
}

#[no_mangle]
pub unsafe extern "C" fn m2v_library_function_names(
    library: *const M2vLibrary,
    names: *mut *mut *mut c_char,
) -> usize {
    let Some(library) = library.as_ref() else { return 0 };
    // `functionNames` omits a Core Image library's extern functions.
    let list: Vec<*mut c_char> = (library.0.functions())
        .filter(|info| info.stage != FunctionStage::Extern)
        .map(|info| c_string(info.name))
        .collect();
    let count = list.len();
    if names.is_null() {
        for name in list {
            m2v_string_free(name);
        }
    } else {
        *names = Box::into_raw(list.into_boxed_slice()).cast();
    }
    count
}

#[no_mangle]
pub unsafe extern "C" fn m2v_strings_free(strings: *mut *mut c_char, count: usize) {
    if strings.is_null() {
        return;
    }
    let list = Box::from_raw(ptr::slice_from_raw_parts_mut(strings, count));
    for &name in list.iter() {
        m2v_string_free(name);
    }
}

#[no_mangle]
pub unsafe extern "C" fn m2v_library_new_function_with_name(
    library: *const M2vLibrary,
    name: *const c_char,
    error: *mut *mut c_char,
) -> *mut M2vFunction {
    let library = handle!(library, error, ptr::null_mut());
    if name.is_null() {
        return fail(error, "name is NULL", ptr::null_mut());
    }
    let name = CStr::from_ptr(name);
    let text = check!(name.to_str(), error, ptr::null_mut());
    let function = check!(library_function(&library.0, text), error, ptr::null_mut());
    boxed(M2vFunction { function, constants: FunctionConstantValues::defaults(), specialized: false, name: name.to_owned() })
}

/// One `MTLFunctionConstantValues` entry: a value by `[[function_constant(index)]]` index, or by
/// name where `name` is not NULL, with its `MTLDataType` and its packed bytes.
#[repr(C)]
pub struct M2vFunctionConstantValue {
    pub name: *const c_char,
    pub index: u32,
    pub data_type: u32,
    pub bytes: *const u8,
    pub length: usize,
}

/// `newFunctionWithName:constantValues:error:`: the function specialized with `count` values.
#[no_mangle]
pub unsafe extern "C" fn m2v_library_new_function_with_constant_values(
    library: *const M2vLibrary,
    name: *const c_char,
    values: *const M2vFunctionConstantValue,
    count: usize,
    error: *mut *mut c_char,
) -> *mut M2vFunction {
    let library = handle!(library, error, ptr::null_mut());
    if name.is_null() {
        return fail(error, "name is NULL", ptr::null_mut());
    }
    if values.is_null() && count > 0 {
        return fail(error, "values is NULL", ptr::null_mut());
    }
    let name = CStr::from_ptr(name);
    let text = check!(name.to_str(), error, ptr::null_mut());
    let mut constants = FunctionConstantValues::defaults();
    let entries = if count == 0 { &[][..] } else { std::slice::from_raw_parts(values, count) };
    for entry in entries {
        let ty = check!(DataType::try_from(entry.data_type), error, ptr::null_mut());
        let bytes: Box<[u8]> = if entry.length == 0 || entry.bytes.is_null() {
            Box::new([])
        } else {
            std::slice::from_raw_parts(entry.bytes, entry.length).into()
        };
        let value = FunctionConstantValue::new(ty, bytes);
        constants = if entry.name.is_null() {
            constants.with_index(entry.index, value)
        } else {
            let constant = check!(CStr::from_ptr(entry.name).to_str(), error, ptr::null_mut());
            constants.with_name(constant, value)
        };
    }
    let function = check!(library_function(&library.0, text), error, ptr::null_mut());
    boxed(M2vFunction { function, constants, specialized: true, name: name.to_owned() })
}

#[no_mangle]
pub unsafe extern "C" fn m2v_function_release(function: *mut M2vFunction) {
    release(function)
}

#[no_mangle]
pub unsafe extern "C" fn m2v_function_name(function: *const M2vFunction) -> *const c_char {
    function.as_ref().map_or(ptr::null(), |function| function.name.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn m2v_function_type(function: *const M2vFunction) -> u32 {
    function
        .as_ref()
        .and_then(|function| function.properties().ok())
        .map_or(0, |properties| properties.function_type().as_raw())
}

// MARK: Compute pipelines

#[no_mangle]
pub unsafe extern "C" fn m2v_device_new_compute_pipeline_state_with_function(
    device: *const M2vDevice,
    function: *const M2vFunction,
    error: *mut *mut c_char,
) -> *mut M2vComputePipeline {
    let device = handle!(device, error, ptr::null_mut());
    let function = handle!(function, error, ptr::null_mut());
    let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function.function_descriptor()));
    let indices = &device.shared.indices;
    let mut refused = None;
    let state = (device.device)
        .new_compute_pipeline_state(&descriptor, |samplers| sampler_ids(indices, samplers, &mut refused))
        .map_err(|why| refused.take().unwrap_or_else(|| why.to_string()));
    boxed(M2vComputePipeline(check!(state, error, ptr::null_mut()), descriptor))
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_pipeline_release(pipeline: *mut M2vComputePipeline) {
    release(pipeline)
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_pipeline_max_total_threads_per_threadgroup(
    pipeline: *const M2vComputePipeline,
) -> u32 {
    pipeline.as_ref().map_or(0, |p| p.0.max_total_threads_per_threadgroup())
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_pipeline_thread_execution_width(
    pipeline: *const M2vComputePipeline,
) -> u32 {
    pipeline.as_ref().map_or(0, |p| p.0.thread_execution_width())
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_pipeline_static_threadgroup_memory_length(
    pipeline: *const M2vComputePipeline,
) -> u32 {
    pipeline.as_ref().map_or(0, |p| p.0.static_threadgroup_memory_length())
}

// MARK: Queues and command buffers

#[no_mangle]
pub unsafe extern "C" fn m2v_device_new_command_queue(
    device: *const M2vDevice,
    error: *mut *mut c_char,
) -> *mut M2vCommandQueue {
    let device = handle!(device, error, ptr::null_mut());
    // `newCommandQueue`'s 64 command buffers.
    let queue = check!(device.device.new_command_queue(64), error, ptr::null_mut());
    boxed(M2vCommandQueue(queue, Arc::clone(&device.shared.indices)))
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_queue_release(queue: *mut M2vCommandQueue) {
    release(queue)
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_queue_command_buffer(
    queue: *const M2vCommandQueue,
    error: *mut *mut c_char,
) -> *mut M2vCommandBuffer {
    let queue = handle!(queue, error, ptr::null_mut());
    let buffer = check!(queue.0.command_buffer(), error, ptr::null_mut());
    // In flight from now until it completes, holding released indices back (`indices.rs`).
    let number = queue.1.opened();
    let indices = Arc::clone(&queue.1);
    if let Err(why) = buffer.add_completed_handler(move |_| indices.completed(number)) {
        queue.1.completed(number);
        return fail(error, why, ptr::null_mut());
    }
    boxed(M2vCommandBuffer { buffer, indices: Arc::clone(&queue.1), number })
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_buffer_release(buffer: *mut M2vCommandBuffer) {
    release(buffer)
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_buffer_commit(
    buffer: *const M2vCommandBuffer,
    error: *mut *mut c_char,
) -> bool {
    let buffer = handle!(buffer, error, false);
    if let Err(why) = buffer.buffer.commit() {
        // Its completed handler may never run.
        buffer.indices.completed(buffer.number);
        return fail(error, why, false);
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_buffer_wait_until_scheduled(
    buffer: *const M2vCommandBuffer,
    error: *mut *mut c_char,
) -> bool {
    let buffer = handle!(buffer, error, false);
    check!(buffer.buffer.wait_until_scheduled(), error, false);
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_buffer_wait_until_completed(
    buffer: *const M2vCommandBuffer,
    error: *mut *mut c_char,
) -> bool {
    let buffer = handle!(buffer, error, false);
    check!(buffer.buffer.wait_until_completed(), error, false);
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_buffer_status(buffer: *const M2vCommandBuffer) -> u32 {
    match buffer.as_ref().map(|buffer| buffer.buffer.status()) {
        Some(CommandBufferStatus::NotEnqueued) | None => 0,
        Some(CommandBufferStatus::Enqueued) => 1,
        Some(CommandBufferStatus::Committed) => 2,
        Some(CommandBufferStatus::Scheduled) => 3,
        Some(CommandBufferStatus::Completed) => 4,
        Some(CommandBufferStatus::Error) => 5,
        #[allow(unreachable_patterns)]
        Some(_) => 5,
    }
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_buffer_error(buffer: *const M2vCommandBuffer) -> *mut c_char {
    buffer
        .as_ref()
        .and_then(|buffer| buffer.buffer.error())
        .map_or(ptr::null_mut(), |why| c_string(format!("{why:?}")))
}

/// A C callback and its context, called once on a thread of the runtime's.
struct Callback(extern "C" fn(*mut c_void), *mut c_void);
// SAFETY: the C caller hands the context over to the runtime's thread (the header's contract).
unsafe impl Send for Callback {}

impl Callback {
    fn handler(self) -> impl FnOnce(&CommandBuffer) + Send + 'static {
        move |_| {
            let callback = self;
            (callback.0)(callback.1)
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_buffer_add_scheduled_handler(
    buffer: *const M2vCommandBuffer,
    handler: Option<extern "C" fn(*mut c_void)>,
    context: *mut c_void,
    error: *mut *mut c_char,
) -> bool {
    let buffer = handle!(buffer, error, false);
    let Some(handler) = handler else { return fail(error, "handler is NULL", false) };
    check!(buffer.buffer.add_scheduled_handler(Callback(handler, context).handler()), error, false);
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_command_buffer_add_completed_handler(
    buffer: *const M2vCommandBuffer,
    handler: Option<extern "C" fn(*mut c_void)>,
    context: *mut c_void,
    error: *mut *mut c_char,
) -> bool {
    let buffer = handle!(buffer, error, false);
    let Some(handler) = handler else { return fail(error, "handler is NULL", false) };
    check!(buffer.buffer.add_completed_handler(Callback(handler, context).handler()), error, false);
    true
}

// MARK: Compute encoders

#[no_mangle]
pub unsafe extern "C" fn m2v_command_buffer_compute_command_encoder(
    buffer: *const M2vCommandBuffer,
    error: *mut *mut c_char,
) -> *mut M2vComputeEncoder {
    let buffer = handle!(buffer, error, ptr::null_mut());
    // Metal's `computeCommandEncoder` is serial.
    let encoder = check!(buffer.buffer.compute_command_encoder(DispatchType::Serial), error, ptr::null_mut());
    boxed(M2vComputeEncoder(Some(encoder)))
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_release(encoder: *mut M2vComputeEncoder) {
    release(encoder)
}

/// The encoder, or a failure for a NULL or ended one.
macro_rules! encoder {
    ($encoder:expr, $error:expr) => {
        match $encoder.as_mut().and_then(|encoder| encoder.0.as_mut()) {
            Some(encoder) => encoder,
            None => return fail($error, "the encoder is NULL or ended", false),
        }
    };
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_set_compute_pipeline_state(
    encoder: *mut M2vComputeEncoder,
    pipeline: *const M2vComputePipeline,
    error: *mut *mut c_char,
) -> bool {
    let encoder = encoder!(encoder, error);
    let pipeline = handle!(pipeline, error, false);
    check!(encoder.set_compute_pipeline_state(&pipeline.0), error, false);
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_set_buffer(
    encoder: *mut M2vComputeEncoder,
    buffer: *const M2vBuffer,
    offset: u64,
    index: u32,
    error: *mut *mut c_char,
) -> bool {
    let encoder = encoder!(encoder, error);
    check!(encoder.set_buffer(buffer.as_ref().map(|buffer| &buffer.0), offset, index), error, false);
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_set_buffer_offset(
    encoder: *mut M2vComputeEncoder,
    offset: u64,
    index: u32,
    error: *mut *mut c_char,
) -> bool {
    let encoder = encoder!(encoder, error);
    check!(encoder.set_buffer_offset(offset, index), error, false);
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_set_bytes(
    encoder: *mut M2vComputeEncoder,
    bytes: *const c_void,
    length: usize,
    index: u32,
    error: *mut *mut c_char,
) -> bool {
    let encoder = encoder!(encoder, error);
    if bytes.is_null() {
        return fail(error, "bytes is NULL", false);
    }
    let bytes = std::slice::from_raw_parts(bytes.cast::<u8>(), length);
    check!(encoder.set_bytes(bytes, index), error, false);
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_set_threadgroup_memory_length(
    encoder: *mut M2vComputeEncoder,
    length: u32,
    index: u32,
    error: *mut *mut c_char,
) -> bool {
    let encoder = encoder!(encoder, error);
    check!(encoder.set_threadgroup_memory_length(length, index), error, false);
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_dispatch_threads(
    encoder: *mut M2vComputeEncoder,
    threads: M2vSize,
    per_group: M2vSize,
    error: *mut *mut c_char,
) -> bool {
    let encoder = encoder!(encoder, error);
    let threads = check!(threads.words("threads"), error, false);
    let per_group = check!(per_group.words("threads per threadgroup"), error, false);
    check!(encoder.dispatch_threads(threads, per_group), error, false);
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_dispatch_threadgroups(
    encoder: *mut M2vComputeEncoder,
    groups: M2vSize,
    per_group: M2vSize,
    error: *mut *mut c_char,
) -> bool {
    let encoder = encoder!(encoder, error);
    let groups = check!(groups.words("threadgroups"), error, false);
    let per_group = check!(per_group.words("threads per threadgroup"), error, false);
    check!(encoder.dispatch_threadgroups(groups, per_group), error, false);
    true
}

/// dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:
#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_dispatch_threadgroups_indirect(
    encoder: *mut M2vComputeEncoder,
    indirect_buffer: *const M2vBuffer,
    indirect_buffer_offset: u64,
    per_group: M2vSize,
    error: *mut *mut c_char,
) -> bool {
    let encoder = encoder!(encoder, error);
    let indirect = handle!(indirect_buffer, error, false);
    let per_group = check!(per_group.words("threads per threadgroup"), error, false);
    check!(
        encoder.dispatch_threadgroups_with_indirect_buffer(&indirect.0, indirect_buffer_offset, per_group),
        error,
        false
    );
    true
}

#[no_mangle]
pub unsafe extern "C" fn m2v_compute_encoder_end(
    encoder: *mut M2vComputeEncoder,
    error: *mut *mut c_char,
) -> bool {
    if encoder.is_null() {
        return fail(error, "the encoder is NULL", false);
    }
    let encoder = Box::from_raw(encoder);
    let Some(encoder) = encoder.0 else { return fail(error, "the encoder already ended", false) };
    encoder.end_encoding();
    true
}

mod arguments;
mod dma_buf;
mod indices;
mod reflection;
mod render;
