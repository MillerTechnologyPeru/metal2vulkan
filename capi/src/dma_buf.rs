//! Textures over dma-bufs (ABI 11): a texture whose memory another API or process imports, such
//! as a drawable's that a compositor shows without the frame being read back. No Metal
//! counterpart: Core Animation shares a drawable's IOSurface instead.
//!
//! The texture is the one plane of a surface the runtime exports as a dma-buf
//! (`Device::new_exported_surface`): in place, a `DRM_FORMAT_MOD_LINEAR` image on the dma-buf's
//! own memory, which the runtime moves and tracks as every image of its own; where the device
//! cannot, a texture over an exported block the runtime copies the image into. Either way the
//! memory is laid linearly. Each submission that uses the texture takes it from the other API and
//! hands it back at its end; the surface is the handle's, freed after its texture.
//!
//! SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later

use super::indices::Held;
use super::render::{texture_descriptor, texture_index, M2vTexture, M2vTextureDescriptor};
use super::*;
use metal2vulkan_runtime::{ExportHandle, PlaneSpec, StorageMode, SurfaceSpec};
use std::os::fd::IntoRawFd;

/// The DRM fourcc of the pixel formats a dma-buf texture takes.
fn fourcc(pixel_format: u32) -> Option<u32> {
    const AB24: u32 = u32::from_le_bytes(*b"AB24"); // DRM_FORMAT_ABGR8888: R, G, B, A in memory
    const AR24: u32 = u32::from_le_bytes(*b"AR24"); // DRM_FORMAT_ARGB8888: B, G, R, A in memory
    const AB30: u32 = u32::from_le_bytes(*b"AB30"); // DRM_FORMAT_ABGR2101010: R in the low 10 bits
    const AR30: u32 = u32::from_le_bytes(*b"AR30"); // DRM_FORMAT_ARGB2101010: B in the low 10 bits
    match pixel_format {
        70 | 71 => Some(AB24), // RGBA8Unorm, RGBA8Unorm_sRGB
        80 | 81 => Some(AR24), // BGRA8Unorm, BGRA8Unorm_sRGB
        90 => Some(AB30),      // RGB10A2Unorm
        94 => Some(AR30),      // BGR10A2Unorm
        _ => None,
    }
}

/// `DRM_FORMAT_MOD_LINEAR`: the layout of the surface's memory in either form.
const MOD_LINEAR: i64 = 0;

/// A 2D texture of `descriptor` (BGRA8 or RGBA8, unorm or sRGB, or RGB10A2 or BGR10A2 unorm; one
/// level and sample, private storage) over memory exported as a dma-buf, described in `dma_buf`:
/// its fd, which the caller owns and closes, then width, height, row stride, offset, DRM fourcc
/// and DRM format modifier.
/// NULL, with `error` set, where the device doesn't export dma-bufs.
///
/// The memory is ready for the other API once the call returns. The caller releases the texture
/// only once every command buffer that used it has completed.
fn dma_buf_texture(
    shared: &Shared,
    descriptor: &M2vTextureDescriptor,
    dma_buf: &mut [i64; 7],
) -> Result<M2vTexture, String> {
    let mut metal = texture_descriptor(descriptor)?;
    let fourcc = fourcc(descriptor.pixel_format)
        .ok_or_else(|| format!("pixel format {} has no dma-buf format", descriptor.pixel_format))?;
    if descriptor.texture_type != 2 || descriptor.mipmap_level_count != 1 || descriptor.sample_count != 1 {
        return Err("a dma-buf texture is 2D, of one level and one sample".into());
    }
    if metal.storage_mode != StorageMode::Private {
        return Err("a dma-buf texture has private storage".into());
    }
    // A plane takes the storage of the memory under it.
    metal.storage_mode = StorageMode::Shared;
    let index = texture_index(&shared.indices, metal.pixel_format, metal.usage)?;
    let planes = [PlaneSpec { descriptor: metal, index: index.as_ref().map(Held::index), rows_below: 0 }];
    // Any pitch and start: the importer takes the driver's.
    let spec = SurfaceSpec { handle: ExportHandle::DmaBuf, pitch_multiple: 1, start_multiple: 1, planes: &planes };
    let (surface, export) = shared.device.new_exported_surface(&spec).map_err(|e| e.to_string())?;
    // The other API's first access waits for the surface's making, which this has go now.
    surface.wait_until_ready().map_err(|e| e.to_string())?;
    let texture = surface.planes()[0].clone();
    let plane = export.planes[0];
    *dma_buf = [
        export.export.handle.into_raw_fd() as i64,
        descriptor.width as i64,
        descriptor.height as i64,
        plane.row_pitch as i64,
        plane.offset as i64,
        fourcc as i64,
        MOD_LINEAR,
    ];
    let indices = Arc::clone(&shared.indices);
    Ok(M2vTexture(texture, index, descriptor.resource_options, indices, Some(surface)))
}

/// `m2v_device_new_dma_buf_texture`: see `dma_buf_texture`. `dma_buf` is seven 64-bit values.
#[no_mangle]
pub unsafe extern "C" fn m2v_device_new_dma_buf_texture(
    device: *const M2vDevice,
    descriptor: *const M2vTextureDescriptor,
    dma_buf: *mut [i64; 7],
    error: *mut *mut c_char,
) -> *mut M2vTexture {
    let device = handle!(device, error, ptr::null_mut());
    let descriptor = handle!(descriptor, error, ptr::null_mut());
    let Some(dma_buf) = dma_buf.as_mut() else {
        return fail(error, "dma_buf is NULL", ptr::null_mut());
    };
    boxed(check!(dma_buf_texture(&device.shared, descriptor, dma_buf), error, ptr::null_mut()))
}
