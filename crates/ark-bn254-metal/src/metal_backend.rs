use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::OnceLock;

use bytemuck::Pod;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLResourceOptions, MTLSize,
};

use super::fq_mont::{
    GpuFq2, GpuG1Affine, GpuG1Proj, GpuG2Affine, GpuG2Proj, GpuKangarooDp, GpuKangarooJump,
    GpuKangarooParams, GpuKangarooWalker, GpuU256, GpuXtrCoeffs, GpuXtrHit, GpuXtrParams,
    GpuXtrSeed,
};
use crate::booth::{
    g1_fixed_table_16_points, g1_fixed_table_points, g2_fixed_table_14_points,
    g2_fixed_table_points,
};

const SHADER_SOURCE: &str = include_str!("shaders/bn254.metal");

pub(crate) type SharedMetalBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;

struct SharedReadOnlyBuffer(SharedMetalBuffer);

// SAFETY: The wrapped `MTLBuffer` holds immutable precomputed `G1`/`G2` Booth tables in
// `StorageModeShared` memory; it is never mutated after creation and Metal command encoders
// read from it concurrently across threads safely.
unsafe impl Send for SharedReadOnlyBuffer {}
// SAFETY: See `Send` invariant above; concurrent read-only access to an immutable `MTLBuffer` is thread-safe.
unsafe impl Sync for SharedReadOnlyBuffer {}

pub(crate) struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    device_name: String,
    fq_add_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    fq_sub_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    fq_mul_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    fq_sqr_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    fq2_add_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    fq2_sub_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    fq2_mul_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    fq2_sqr_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    enc1_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    enc1_16_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    enc2_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    enc2_14_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_norm_comp_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g2_norm_comp_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_decomp_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g2_decomp_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_koshelev_prep_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    fq_batch_inv_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_koshelev_decomp_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g2_koshelev_prep_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g2_koshelev_decomp_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_proj_to_aff_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_koshelev_comp_prep_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_koshelev_comp_encode_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g2_proj_to_aff_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g2_koshelev_comp_prep_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g2_koshelev_comp_encode_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_enc16_aff_init_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_enc16_aff_prep_dx_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_enc16_aff_add_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_msm_buckets_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    kangaroo_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    xtr_baby_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    xtr_giant_pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    g1_table_buf: OnceLock<Option<SharedReadOnlyBuffer>>,
    g1_table16_buf: OnceLock<Option<SharedReadOnlyBuffer>>,
    g2_table_buf: OnceLock<Option<SharedReadOnlyBuffer>>,
    g2_table14_buf: OnceLock<Option<SharedReadOnlyBuffer>>,
}

impl std::fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalContext")
            .field("device_name", &self.device_name)
            .finish()
    }
}

pub(crate) struct KangarooGpuSession {
    walkers_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    jumps_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    dps_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    dp_count_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    params_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    n_walkers: usize,
    max_dps: usize,
}

fn compile_pso(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    let fn_name = NSString::from_str(name);
    let func = library.newFunctionWithName(&fn_name)?;
    device.newComputePipelineStateWithFunction_error(&func).ok()
}

fn new_shared_buffer_from_slice<T: Pod>(
    device: &ProtocolObject<dyn MTLDevice>,
    slice: &[T],
) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
    let bytes: &[u8] = bytemuck::cast_slice(slice);
    if bytes.is_empty() {
        return None;
    }
    let ptr = NonNull::new(bytes.as_ptr().cast_mut().cast::<c_void>())?;
    // SAFETY: `ptr` points to `bytes.len()` valid readable bytes for the duration of
    // `newBufferWithBytes:length:options:`, which synchronously copies into shared Metal memory.
    unsafe {
        device.newBufferWithBytes_length_options(
            ptr,
            bytes.len(),
            MTLResourceOptions::StorageModeShared,
        )
    }
}

fn new_shared_buffer_len(
    device: &ProtocolObject<dyn MTLDevice>,
    byte_len: usize,
) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
    if byte_len == 0 {
        return None;
    }
    device.newBufferWithLength_options(byte_len, MTLResourceOptions::StorageModeShared)
}

fn read_buffer_slice<T: Pod>(buf: &ProtocolObject<dyn MTLBuffer>, count: usize) -> Option<Vec<T>> {
    let byte_len = count.checked_mul(std::mem::size_of::<T>())?;
    if byte_len == 0 {
        return Some(Vec::new());
    }
    if buf.length() < byte_len {
        return None;
    }
    let mut out = vec![T::zeroed(); count];
    let dst = bytemuck::cast_slice_mut::<T, u8>(&mut out);
    let src_ptr = buf.contents().as_ptr().cast::<u8>();
    // SAFETY: Caller guarantees the GPU command buffer has completed (`waitUntilCompleted`),
    // `buf` uses `StorageModeShared`, and `buf.length() >= byte_len`.
    let src = unsafe { std::slice::from_raw_parts(src_ptr, byte_len) };
    dst.copy_from_slice(src);
    Some(out)
}

fn write_buffer_slice<T: Pod>(buf: &ProtocolObject<dyn MTLBuffer>, slice: &[T]) -> bool {
    let src: &[u8] = bytemuck::cast_slice(slice);
    if src.is_empty() {
        return true;
    }
    if buf.length() < src.len() {
        return false;
    }
    let dst_ptr = buf.contents().as_ptr().cast::<u8>();
    // SAFETY: Caller guarantees no GPU command buffer is currently executing on `buf`,
    // `buf` uses `StorageModeShared`, and `buf.length() >= src.len()`.
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, src.len()) };
    dst.copy_from_slice(src);
    true
}

fn encode_pass_1d(
    cmd: &ProtocolObject<dyn MTLCommandBuffer>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    count: usize,
    buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
) -> bool {
    if count == 0 {
        return true;
    }
    let Some(enc) = cmd.computeCommandEncoder() else {
        return false;
    };
    enc.setComputePipelineState(pso);
    for &(buf, idx) in buffers {
        // SAFETY: `buf` remains retained by caller across `waitUntilCompleted`, `offset == 0`,
        // and `idx` matches the kernel's `[[buffer(idx)]]` binding.
        unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, idx) };
    }
    let max_tg = pso.maxTotalThreadsPerThreadgroup().clamp(1, 256);
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: count,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: count.clamp(1, max_tg),
            height: 1,
            depth: 1,
        },
    );
    enc.endEncoding();
    true
}

fn dispatch_1d(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    count: usize,
    buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
) -> bool {
    let Some(cmd) = queue.commandBuffer() else {
        return false;
    };
    let Some(enc) = cmd.computeCommandEncoder() else {
        return false;
    };
    enc.setComputePipelineState(pso);
    for &(buf, idx) in buffers {
        // SAFETY: `buf` remains retained by caller across `waitUntilCompleted`, `offset == 0`,
        // and `idx` matches the kernel's `[[buffer(idx)]]` binding.
        unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, idx) };
    }
    let max_tg = pso.maxTotalThreadsPerThreadgroup().clamp(1, 256);
    let tg_width = count.clamp(1, max_tg);
    let grid = MTLSize {
        width: count,
        height: 1,
        depth: 1,
    };
    let tg = MTLSize {
        width: tg_width,
        height: 1,
        depth: 1,
    };
    enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
    enc.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    cmd.status() == MTLCommandBufferStatus::Completed && cmd.error().is_none()
}

impl MetalContext {
    pub(crate) fn try_init() -> Option<Self> {
        let device = MTLCreateSystemDefaultDevice()?;
        let queue = device.newCommandQueue()?;
        let device_name = device.name().to_string();

        let source = NSString::from_str(SHADER_SOURCE);
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .ok()?;

        let fq_add_pso = compile_pso(&device, &library, "fq_add_batch")?;
        let fq_sub_pso = compile_pso(&device, &library, "fq_sub_batch")?;
        let fq_mul_pso = compile_pso(&device, &library, "fq_mul_batch")?;
        let fq_sqr_pso = compile_pso(&device, &library, "fq_sqr_batch")?;
        let fq2_add_pso = compile_pso(&device, &library, "fq2_add_batch")?;
        let fq2_sub_pso = compile_pso(&device, &library, "fq2_sub_batch")?;
        let fq2_mul_pso = compile_pso(&device, &library, "fq2_mul_batch")?;
        let fq2_sqr_pso = compile_pso(&device, &library, "fq2_sqr_batch")?;
        let enc1_pso = compile_pso(&device, &library, "batch_enc1_proj")?;
        let enc1_16_pso = compile_pso(&device, &library, "batch_enc1_proj_16")?;
        let enc2_pso = compile_pso(&device, &library, "batch_enc2_proj")?;
        let enc2_14_pso = compile_pso(&device, &library, "batch_enc2_proj_14")?;
        let g1_norm_comp_pso = compile_pso(&device, &library, "g1_proj_normalize_compress_batch")?;
        let g2_norm_comp_pso = compile_pso(&device, &library, "g2_proj_normalize_compress_batch")?;
        let g1_decomp_pso = compile_pso(&device, &library, "g1_decompress_batch")?;
        let g2_decomp_pso = compile_pso(&device, &library, "g2_decompress_batch")?;
        let g1_koshelev_prep_pso = compile_pso(&device, &library, "g1_koshelev_prep_dm")?;
        let fq_batch_inv_pso = compile_pso(&device, &library, "fq_batch_inv_32")?;
        let g1_koshelev_decomp_pso =
            compile_pso(&device, &library, "g1_koshelev_decompress_batch")?;
        let g2_koshelev_prep_pso = compile_pso(&device, &library, "g2_koshelev_prep_d")?;
        let g2_koshelev_decomp_pso =
            compile_pso(&device, &library, "g2_koshelev_decompress_batch")?;
        let g1_proj_to_aff_pso = compile_pso(&device, &library, "g1_proj_to_affine_chunk")?;
        let g1_koshelev_comp_prep_pso = compile_pso(&device, &library, "g1_koshelev_comp_prep")?;
        let g1_koshelev_comp_encode_pso =
            compile_pso(&device, &library, "g1_koshelev_comp_encode")?;
        let g2_proj_to_aff_pso = compile_pso(&device, &library, "g2_proj_to_affine_chunk")?;
        let g2_koshelev_comp_prep_pso = compile_pso(&device, &library, "g2_koshelev_comp_prep")?;
        let g2_koshelev_comp_encode_pso =
            compile_pso(&device, &library, "g2_koshelev_comp_encode")?;
        let g1_enc16_aff_init_pso = compile_pso(&device, &library, "g1_enc16_aff_init")?;
        let g1_enc16_aff_prep_dx_pso = compile_pso(&device, &library, "g1_enc16_aff_prep_dx")?;
        let g1_enc16_aff_add_pso = compile_pso(&device, &library, "g1_enc16_aff_add")?;
        let g1_msm_buckets_pso = compile_pso(&device, &library, "g1_msm_buckets")?;
        let kangaroo_pso = compile_pso(&device, &library, "kangaroo_step")?;
        let xtr_baby_pso = compile_pso(&device, &library, "xtr_trace_baby_steps")?;
        let xtr_giant_pso = compile_pso(&device, &library, "xtr_trace_giant_steps")?;

        Some(Self {
            device,
            queue,
            device_name,
            fq_add_pso,
            fq_sub_pso,
            fq_mul_pso,
            fq_sqr_pso,
            fq2_add_pso,
            fq2_sub_pso,
            fq2_mul_pso,
            fq2_sqr_pso,
            enc1_pso,
            enc1_16_pso,
            enc2_pso,
            enc2_14_pso,
            g1_norm_comp_pso,
            g2_norm_comp_pso,
            g1_decomp_pso,
            g2_decomp_pso,
            g1_koshelev_prep_pso,
            fq_batch_inv_pso,
            g1_koshelev_decomp_pso,
            g2_koshelev_prep_pso,
            g2_koshelev_decomp_pso,
            g1_proj_to_aff_pso,
            g1_koshelev_comp_prep_pso,
            g1_koshelev_comp_encode_pso,
            g2_proj_to_aff_pso,
            g2_koshelev_comp_prep_pso,
            g2_koshelev_comp_encode_pso,
            g1_enc16_aff_init_pso,
            g1_enc16_aff_prep_dx_pso,
            g1_enc16_aff_add_pso,
            g1_msm_buckets_pso,
            kangaroo_pso,
            xtr_baby_pso,
            xtr_giant_pso,
            g1_table_buf: OnceLock::new(),
            g1_table16_buf: OnceLock::new(),
            g2_table_buf: OnceLock::new(),
            g2_table14_buf: OnceLock::new(),
        })
    }

    pub(crate) fn device_name(&self) -> &str {
        &self.device_name
    }

    fn g1_table_buffer(&self) -> Option<&ProtocolObject<dyn MTLBuffer>> {
        self.g1_table_buf
            .get_or_init(|| {
                let pts: Vec<GpuG1Affine> = g1_fixed_table_points()
                    .iter()
                    .copied()
                    .map(GpuG1Affine::from_affine)
                    .collect();
                new_shared_buffer_from_slice(&self.device, &pts).map(SharedReadOnlyBuffer)
            })
            .as_ref()
            .map(|b| b.0.as_ref())
    }

    fn g1_table16_buffer(&self) -> Option<&ProtocolObject<dyn MTLBuffer>> {
        self.g1_table16_buf
            .get_or_init(|| {
                let pts: Vec<GpuG1Affine> = g1_fixed_table_16_points()
                    .iter()
                    .copied()
                    .map(GpuG1Affine::from_affine)
                    .collect();
                new_shared_buffer_from_slice(&self.device, &pts).map(SharedReadOnlyBuffer)
            })
            .as_ref()
            .map(|b| b.0.as_ref())
    }

    fn g2_table_buffer(&self) -> Option<&ProtocolObject<dyn MTLBuffer>> {
        self.g2_table_buf
            .get_or_init(|| {
                let pts: Vec<GpuG2Affine> = g2_fixed_table_points()
                    .iter()
                    .copied()
                    .map(GpuG2Affine::from_affine)
                    .collect();
                new_shared_buffer_from_slice(&self.device, &pts).map(SharedReadOnlyBuffer)
            })
            .as_ref()
            .map(|b| b.0.as_ref())
    }

    fn g2_table14_buffer(&self) -> Option<&ProtocolObject<dyn MTLBuffer>> {
        self.g2_table14_buf
            .get_or_init(|| {
                let pts: Vec<GpuG2Affine> = g2_fixed_table_14_points()
                    .iter()
                    .copied()
                    .map(GpuG2Affine::from_affine)
                    .collect();
                new_shared_buffer_from_slice(&self.device, &pts).map(SharedReadOnlyBuffer)
            })
            .as_ref()
            .map(|b| b.0.as_ref())
    }

    fn dispatch_binary<T: Pod>(
        &self,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        a: &[T],
        b: &[T],
    ) -> Option<Vec<T>> {
        if a.len() != b.len() {
            return None;
        }
        if a.is_empty() {
            return Some(Vec::new());
        }
        let count_u32 = u32::try_from(a.len()).ok()?;
        let buf_a = new_shared_buffer_from_slice(&self.device, a)?;
        let buf_b = new_shared_buffer_from_slice(&self.device, b)?;
        let out_bytes = a.len().checked_mul(std::mem::size_of::<T>())?;
        let buf_out = new_shared_buffer_len(&self.device, out_bytes)?;
        let buf_count = new_shared_buffer_from_slice(&self.device, &[count_u32])?;

        let ok = dispatch_1d(
            &self.queue,
            pso,
            a.len(),
            &[
                (buf_a.as_ref(), 0),
                (buf_b.as_ref(), 1),
                (buf_out.as_ref(), 2),
                (buf_count.as_ref(), 3),
            ],
        );
        if !ok {
            return None;
        }
        read_buffer_slice(&buf_out, a.len())
    }

    fn dispatch_unary<T: Pod>(
        &self,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        a: &[T],
    ) -> Option<Vec<T>> {
        if a.is_empty() {
            return Some(Vec::new());
        }
        let count_u32 = u32::try_from(a.len()).ok()?;
        let buf_a = new_shared_buffer_from_slice(&self.device, a)?;
        let out_bytes = a.len().checked_mul(std::mem::size_of::<T>())?;
        let buf_out = new_shared_buffer_len(&self.device, out_bytes)?;
        let buf_count = new_shared_buffer_from_slice(&self.device, &[count_u32])?;

        let ok = dispatch_1d(
            &self.queue,
            pso,
            a.len(),
            &[
                (buf_a.as_ref(), 0),
                (buf_out.as_ref(), 1),
                (buf_count.as_ref(), 2),
            ],
        );
        if !ok {
            return None;
        }
        read_buffer_slice(&buf_out, a.len())
    }

    pub(crate) fn fq_add_batch(&self, a: &[GpuU256], b: &[GpuU256]) -> Option<Vec<GpuU256>> {
        self.dispatch_binary(&self.fq_add_pso, a, b)
    }

    pub(crate) fn fq_sub_batch(&self, a: &[GpuU256], b: &[GpuU256]) -> Option<Vec<GpuU256>> {
        self.dispatch_binary(&self.fq_sub_pso, a, b)
    }

    pub(crate) fn fq_mul_batch(&self, a: &[GpuU256], b: &[GpuU256]) -> Option<Vec<GpuU256>> {
        self.dispatch_binary(&self.fq_mul_pso, a, b)
    }

    pub(crate) fn fq_sqr_batch(&self, a: &[GpuU256]) -> Option<Vec<GpuU256>> {
        self.dispatch_unary(&self.fq_sqr_pso, a)
    }

    pub(crate) fn fq2_add_batch(&self, a: &[GpuFq2], b: &[GpuFq2]) -> Option<Vec<GpuFq2>> {
        self.dispatch_binary(&self.fq2_add_pso, a, b)
    }

    pub(crate) fn fq2_sub_batch(&self, a: &[GpuFq2], b: &[GpuFq2]) -> Option<Vec<GpuFq2>> {
        self.dispatch_binary(&self.fq2_sub_pso, a, b)
    }

    pub(crate) fn fq2_mul_batch(&self, a: &[GpuFq2], b: &[GpuFq2]) -> Option<Vec<GpuFq2>> {
        self.dispatch_binary(&self.fq2_mul_pso, a, b)
    }

    pub(crate) fn fq2_sqr_batch(&self, a: &[GpuFq2]) -> Option<Vec<GpuFq2>> {
        self.dispatch_unary(&self.fq2_sqr_pso, a)
    }

    pub(crate) fn batch_enc1_proj(&self, scalars: &[GpuU256]) -> Option<Vec<GpuG1Proj>> {
        if scalars.is_empty() {
            return Some(Vec::new());
        }
        let count_u32 = u32::try_from(scalars.len()).ok()?;
        let tbl_buf = self.g1_table_buffer()?;
        let buf_scalars = new_shared_buffer_from_slice(&self.device, scalars)?;
        let out_bytes = scalars
            .len()
            .checked_mul(std::mem::size_of::<GpuG1Proj>())?;
        let buf_out = new_shared_buffer_len(&self.device, out_bytes)?;
        let buf_count = new_shared_buffer_from_slice(&self.device, &[count_u32])?;

        let ok = dispatch_1d(
            &self.queue,
            &self.enc1_pso,
            scalars.len(),
            &[
                (buf_scalars.as_ref(), 0),
                (tbl_buf, 1),
                (buf_out.as_ref(), 2),
                (buf_count.as_ref(), 3),
            ],
        );
        if !ok {
            return None;
        }
        read_buffer_slice(&buf_out, scalars.len())
    }

    pub(crate) fn batch_enc2_proj(&self, scalars: &[GpuU256]) -> Option<Vec<GpuG2Proj>> {
        if scalars.is_empty() {
            return Some(Vec::new());
        }
        let count_u32 = u32::try_from(scalars.len()).ok()?;
        let tbl_buf = self.g2_table_buffer()?;
        let buf_scalars = new_shared_buffer_from_slice(&self.device, scalars)?;
        let out_bytes = scalars
            .len()
            .checked_mul(std::mem::size_of::<GpuG2Proj>())?;
        let buf_out = new_shared_buffer_len(&self.device, out_bytes)?;
        let buf_count = new_shared_buffer_from_slice(&self.device, &[count_u32])?;

        let ok = dispatch_1d(
            &self.queue,
            &self.enc2_pso,
            scalars.len(),
            &[
                (buf_scalars.as_ref(), 0),
                (tbl_buf, 1),
                (buf_out.as_ref(), 2),
                (buf_count.as_ref(), 3),
            ],
        );
        if !ok {
            return None;
        }
        read_buffer_slice(&buf_out, scalars.len())
    }

    pub(crate) fn create_kangaroo_session(
        &self,
        walkers: &[GpuKangarooWalker],
        jumps: &[GpuKangarooJump],
        params: GpuKangarooParams,
    ) -> Option<KangarooGpuSession> {
        let max_dps = params.max_dps as usize;
        if walkers.is_empty() || jumps.len() != 32 || max_dps == 0 {
            return None;
        }
        let walkers_buf = new_shared_buffer_from_slice(&self.device, walkers)?;
        let jumps_buf = new_shared_buffer_from_slice(&self.device, jumps)?;
        let dps_bytes = max_dps.checked_mul(std::mem::size_of::<GpuKangarooDp>())?;
        let dps_buf = new_shared_buffer_len(&self.device, dps_bytes)?;
        let dp_count_buf = new_shared_buffer_from_slice(&self.device, &[0u32])?;
        let params_buf = new_shared_buffer_from_slice(&self.device, &[params])?;
        Some(KangarooGpuSession {
            walkers_buf,
            jumps_buf,
            dps_buf,
            dp_count_buf,
            params_buf,
            n_walkers: walkers.len(),
            max_dps,
        })
    }

    pub(crate) fn step_kangaroo_session(
        &self,
        session: &KangarooGpuSession,
    ) -> Option<Vec<GpuKangarooDp>> {
        if !write_buffer_slice(&session.dp_count_buf, &[0u32]) {
            return None;
        }
        let ok = dispatch_1d(
            &self.queue,
            &self.kangaroo_pso,
            session.n_walkers,
            &[
                (session.walkers_buf.as_ref(), 0),
                (session.jumps_buf.as_ref(), 1),
                (session.dps_buf.as_ref(), 2),
                (session.dp_count_buf.as_ref(), 3),
                (session.params_buf.as_ref(), 4),
            ],
        );
        if !ok {
            return None;
        }
        let counts: Vec<u32> = read_buffer_slice(&session.dp_count_buf, 1)?;
        let emitted = (counts[0] as usize).min(session.max_dps);
        read_buffer_slice(&session.dps_buf, emitted)
    }

    pub(crate) fn read_walkers(
        &self,
        session: &KangarooGpuSession,
    ) -> Option<Vec<GpuKangarooWalker>> {
        read_buffer_slice(&session.walkers_buf, session.n_walkers)
    }

    pub(crate) fn write_walkers(
        &self,
        session: &KangarooGpuSession,
        walkers: &[GpuKangarooWalker],
    ) -> bool {
        if walkers.len() != session.n_walkers {
            return false;
        }
        write_buffer_slice(&session.walkers_buf, walkers)
    }

    /// Generate XTR baby-step fingerprints and populate a shared GPU bitmap in one pass.
    pub(crate) fn xtr_generate_baby_steps(
        &self,
        seeds: &[GpuXtrSeed],
        coeffs: GpuXtrCoeffs,
        steps_per_lane: u32,
        bitmap_words: usize,
    ) -> Option<(Vec<u64>, SharedMetalBuffer)> {
        if seeds.is_empty() || steps_per_lane == 0 || bitmap_words == 0 {
            return None;
        }
        let total_fps = seeds.len().checked_mul(steps_per_lane as usize)?;
        let bitmap_bits = (bitmap_words as u64).checked_mul(32)?;
        debug_assert!(bitmap_bits.is_power_of_two());
        let bitmap_mask = bitmap_bits - 1;

        let seeds_buf = new_shared_buffer_from_slice(&self.device, seeds)?;
        let coeffs_buf = new_shared_buffer_from_slice(&self.device, &[coeffs])?;
        let out_fps_buf = new_shared_buffer_len(
            &self.device,
            total_fps.checked_mul(std::mem::size_of::<u64>())?,
        )?;
        let bitmap_bytes = bitmap_words.checked_mul(std::mem::size_of::<u32>())?;
        let bitmap_buf = new_shared_buffer_len(&self.device, bitmap_bytes)?;
        // Zero-initialize bitmap in shared memory before GPU atomic ORs.
        unsafe {
            std::ptr::write_bytes(bitmap_buf.contents().as_ptr().cast::<u8>(), 0, bitmap_bytes);
        }
        let params = GpuXtrParams {
            bitmap_mask,
            n_lanes: seeds.len() as u32,
            steps_per_lane,
            max_hits: 0,
            emit_initial: 1,
        };
        let params_buf = new_shared_buffer_from_slice(&self.device, &[params])?;

        let ok = dispatch_1d(
            &self.queue,
            &self.xtr_baby_pso,
            seeds.len(),
            &[
                (seeds_buf.as_ref(), 0),
                (coeffs_buf.as_ref(), 1),
                (out_fps_buf.as_ref(), 2),
                (bitmap_buf.as_ref(), 3),
                (params_buf.as_ref(), 4),
            ],
        );
        if !ok {
            return None;
        }
        let fps = read_buffer_slice::<u64>(&out_fps_buf, total_fps)?;
        Some((fps, bitmap_buf))
    }

    pub(crate) fn create_xtr_giant_session(
        &self,
        seeds: &[GpuXtrSeed],
        coeffs: GpuXtrCoeffs,
        bitmap_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        bitmap_mask: u64,
        steps_per_lane: u32,
        max_hits: usize,
    ) -> Option<XtrGiantGpuSession> {
        if seeds.is_empty() || steps_per_lane == 0 || max_hits == 0 {
            return None;
        }
        let seeds_buf = new_shared_buffer_from_slice(&self.device, seeds)?;
        let coeffs_buf = new_shared_buffer_from_slice(&self.device, &[coeffs])?;
        let hits_bytes = max_hits.checked_mul(std::mem::size_of::<GpuXtrHit>())?;
        let hits_buf = new_shared_buffer_len(&self.device, hits_bytes)?;
        let hit_count_buf = new_shared_buffer_from_slice(&self.device, &[0u32])?;
        let params = GpuXtrParams {
            bitmap_mask,
            n_lanes: seeds.len() as u32,
            steps_per_lane,
            max_hits: max_hits as u32,
            emit_initial: 1,
        };
        let params_buf = new_shared_buffer_from_slice(&self.device, &[params])?;
        Some(XtrGiantGpuSession {
            seeds_buf,
            coeffs_buf,
            bitmap_buf,
            hits_buf,
            hit_count_buf,
            params_buf,
            n_lanes: seeds.len(),
            bitmap_mask,
            steps_per_lane,
            max_hits,
        })
    }

    pub(crate) fn step_xtr_giant_session(
        &self,
        session: &XtrGiantGpuSession,
        emit_initial: bool,
    ) -> Option<(Vec<GpuXtrHit>, bool)> {
        if !write_buffer_slice(&session.hit_count_buf, &[0u32]) {
            return None;
        }
        let params = GpuXtrParams {
            bitmap_mask: session.bitmap_mask,
            n_lanes: session.n_lanes as u32,
            steps_per_lane: session.steps_per_lane,
            max_hits: session.max_hits as u32,
            emit_initial: u32::from(emit_initial),
        };
        if !write_buffer_slice(&session.params_buf, &[params]) {
            return None;
        }
        let ok = dispatch_1d(
            &self.queue,
            &self.xtr_giant_pso,
            session.n_lanes,
            &[
                (session.seeds_buf.as_ref(), 0),
                (session.coeffs_buf.as_ref(), 1),
                (session.bitmap_buf.as_ref(), 2),
                (session.hits_buf.as_ref(), 3),
                (session.hit_count_buf.as_ref(), 4),
                (session.params_buf.as_ref(), 5),
            ],
        );
        if !ok {
            return None;
        }
        let counts: Vec<u32> = read_buffer_slice(&session.hit_count_buf, 1)?;
        let total = counts[0] as usize;
        let overflowed = total > session.max_hits;
        let emitted = total.min(session.max_hits);
        let hits = read_buffer_slice::<GpuXtrHit>(&session.hits_buf, emitted)?;
        Some((hits, overflowed))
    }

    /// Encode `G1` scalars, normalize via on-GPU Montgomery batch inversion, and write
    /// 32-byte arkworks compressed points directly into `out_bytes` in a single Metal
    /// command buffer (zero CPU field ops).
    pub(crate) fn batch_enc1_compressed(&self, scalars: &[GpuU256], out_bytes: &mut [u8]) -> bool {
        let count = scalars.len();
        if count == 0 {
            return true;
        }
        if out_bytes.len() != count * 32 {
            return false;
        }
        let Some(table_buf) = (if count >= 2048 {
            self.g1_table16_buffer()
        } else {
            self.g1_table_buffer()
        }) else {
            return false;
        };
        let enc_pso = if count >= 2048 {
            &self.enc1_16_pso
        } else {
            &self.enc1_pso
        };
        let Some(scalars_buf) = new_shared_buffer_from_slice(&self.device, scalars) else {
            return false;
        };
        let Some(proj_bytes) = count.checked_mul(std::mem::size_of::<GpuG1Proj>()) else {
            return false;
        };
        let Some(proj_buf) = new_shared_buffer_len(&self.device, proj_bytes) else {
            return false;
        };
        let Some(out_buf) = new_shared_buffer_len(&self.device, out_bytes.len()) else {
            return false;
        };
        let count_u32 = count as u32;
        let Some(count_buf) = new_shared_buffer_from_slice(&self.device, &[count_u32]) else {
            return false;
        };
        let Some(cmd) = self.queue.commandBuffer() else {
            return false;
        };

        // Pass 1: Signed Booth projective scalar multiplication (16-bit for large batches, 10-bit small).
        {
            let Some(enc) = cmd.computeCommandEncoder() else {
                return false;
            };
            enc.setComputePipelineState(enc_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(scalars_buf.as_ref()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(table_buf), 0, 1);
                enc.setBuffer_offset_atIndex(Some(proj_buf.as_ref()), 0, 2);
                enc.setBuffer_offset_atIndex(Some(count_buf.as_ref()), 0, 3);
            }
            let max_tg = enc_pso.maxTotalThreadsPerThreadgroup().clamp(1, 256);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: count,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: count.clamp(1, max_tg),
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
        }

        // Pass 2: On-GPU batched affine normalization + compressed serialization (64 pts/thread).
        {
            let chunks = count.div_ceil(64);
            let Some(enc) = cmd.computeCommandEncoder() else {
                return false;
            };
            enc.setComputePipelineState(&self.g1_norm_comp_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(proj_buf.as_ref()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(out_buf.as_ref()), 0, 1);
                enc.setBuffer_offset_atIndex(Some(count_buf.as_ref()), 0, 2);
            }
            let max_tg = self
                .g1_norm_comp_pso
                .maxTotalThreadsPerThreadgroup()
                .clamp(1, 256);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: chunks,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: chunks.clamp(1, max_tg),
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
        }

        cmd.commit();
        cmd.waitUntilCompleted();
        if cmd.status() != MTLCommandBufferStatus::Completed || cmd.error().is_some() {
            return false;
        }
        let src_ptr = out_buf.contents().as_ptr().cast::<u8>();
        let src = unsafe { std::slice::from_raw_parts(src_ptr, out_bytes.len()) };
        out_bytes.copy_from_slice(src);
        true
    }

    /// Encode `G2` scalars, normalize via on-GPU `Fq2` Montgomery batch inversion, and write
    /// 64-byte arkworks compressed points directly into `out_bytes` in a single Metal
    /// command buffer (zero CPU field ops).
    pub(crate) fn batch_enc2_compressed(&self, scalars: &[GpuU256], out_bytes: &mut [u8]) -> bool {
        let count = scalars.len();
        if count == 0 {
            return true;
        }
        if out_bytes.len() != count * 64 {
            return false;
        }
        let Some(table_buf) = (if count >= 2048 {
            self.g2_table14_buffer()
        } else {
            self.g2_table_buffer()
        }) else {
            return false;
        };
        let enc_pso = if count >= 2048 {
            &self.enc2_14_pso
        } else {
            &self.enc2_pso
        };
        let Some(scalars_buf) = new_shared_buffer_from_slice(&self.device, scalars) else {
            return false;
        };
        let Some(proj_bytes) = count.checked_mul(std::mem::size_of::<GpuG2Proj>()) else {
            return false;
        };
        let Some(proj_buf) = new_shared_buffer_len(&self.device, proj_bytes) else {
            return false;
        };
        let Some(out_buf) = new_shared_buffer_len(&self.device, out_bytes.len()) else {
            return false;
        };
        let count_u32 = count as u32;
        let Some(count_buf) = new_shared_buffer_from_slice(&self.device, &[count_u32]) else {
            return false;
        };
        let Some(cmd) = self.queue.commandBuffer() else {
            return false;
        };

        // Pass 1: Signed Booth projective scalar multiplication (14-bit for large batches, 10-bit small).
        {
            let Some(enc) = cmd.computeCommandEncoder() else {
                return false;
            };
            enc.setComputePipelineState(enc_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(scalars_buf.as_ref()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(table_buf), 0, 1);
                enc.setBuffer_offset_atIndex(Some(proj_buf.as_ref()), 0, 2);
                enc.setBuffer_offset_atIndex(Some(count_buf.as_ref()), 0, 3);
            }
            let max_tg = enc_pso.maxTotalThreadsPerThreadgroup().clamp(1, 256);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: count,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: count.clamp(1, max_tg),
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
        }

        // Pass 2: On-GPU batched affine normalization + compressed serialization (32 pts/thread).
        {
            let chunks = count.div_ceil(32);
            let Some(enc) = cmd.computeCommandEncoder() else {
                return false;
            };
            enc.setComputePipelineState(&self.g2_norm_comp_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(proj_buf.as_ref()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(out_buf.as_ref()), 0, 1);
                enc.setBuffer_offset_atIndex(Some(count_buf.as_ref()), 0, 2);
            }
            let max_tg = self
                .g2_norm_comp_pso
                .maxTotalThreadsPerThreadgroup()
                .clamp(1, 256);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: chunks,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: chunks.clamp(1, max_tg),
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
        }

        cmd.commit();
        cmd.waitUntilCompleted();
        if cmd.status() != MTLCommandBufferStatus::Completed || cmd.error().is_some() {
            return false;
        }
        let src_ptr = out_buf.contents().as_ptr().cast::<u8>();
        let src = unsafe { std::slice::from_raw_parts(src_ptr, out_bytes.len()) };
        out_bytes.copy_from_slice(src);
        true
    }

    /// Batch-decompress 32-byte arkworks compressed BN254 `G1` points on Metal GPU.
    pub(crate) fn g1_decompress_batch(&self, in_bytes: &[u8]) -> Option<Vec<GpuG1Affine>> {
        if in_bytes.is_empty() {
            return Some(Vec::new());
        }
        if !in_bytes.len().is_multiple_of(32) {
            return None;
        }
        let count = in_bytes.len() / 32;
        let in_buf = new_shared_buffer_from_slice(&self.device, in_bytes)?;
        let out_bytes = count.checked_mul(std::mem::size_of::<GpuG1Affine>())?;
        let out_buf = new_shared_buffer_len(&self.device, out_bytes)?;
        let count_buf = new_shared_buffer_from_slice(&self.device, &[count as u32])?;
        let ok = dispatch_1d(
            &self.queue,
            &self.g1_decomp_pso,
            count,
            &[
                (in_buf.as_ref(), 0),
                (out_buf.as_ref(), 1),
                (count_buf.as_ref(), 2),
            ],
        );
        if !ok {
            return None;
        }
        read_buffer_slice::<GpuG1Affine>(&out_buf, count)
    }

    /// Batch-decompress 64-byte arkworks compressed BN254 `G2` points on Metal GPU.
    pub(crate) fn g2_decompress_batch(&self, in_bytes: &[u8]) -> Option<Vec<GpuG2Affine>> {
        if in_bytes.is_empty() {
            return Some(Vec::new());
        }
        if !in_bytes.len().is_multiple_of(64) {
            return None;
        }
        let count = in_bytes.len() / 64;
        let in_buf = new_shared_buffer_from_slice(&self.device, in_bytes)?;
        let out_bytes = count.checked_mul(std::mem::size_of::<GpuG2Affine>())?;
        let out_buf = new_shared_buffer_len(&self.device, out_bytes)?;
        let count_buf = new_shared_buffer_from_slice(&self.device, &[count as u32])?;
        let ok = dispatch_1d(
            &self.queue,
            &self.g2_decomp_pso,
            count,
            &[
                (in_buf.as_ref(), 0),
                (out_buf.as_ref(), 1),
                (count_buf.as_ref(), 2),
            ],
        );
        if !ok {
            return None;
        }
        read_buffer_slice::<GpuG2Affine>(&out_buf, count)
    }

    /// Accumulate Pippenger `G1` MSM buckets on Metal GPU (1 thread per bucket, zero atomics).
    pub(crate) fn g1_msm_buckets(
        &self,
        pts: &[GpuG1Affine],
        entries: &[u32],
        offsets: &[u32],
        num_buckets: usize,
    ) -> Option<Vec<GpuG1Proj>> {
        if pts.is_empty()
            || entries.is_empty()
            || num_buckets == 0
            || offsets.len() != num_buckets + 1
        {
            return None;
        }
        let pts_buf = new_shared_buffer_from_slice(&self.device, pts)?;
        let entries_buf = new_shared_buffer_from_slice(&self.device, entries)?;
        let offsets_buf = new_shared_buffer_from_slice(&self.device, offsets)?;
        let out_bytes = num_buckets.checked_mul(std::mem::size_of::<GpuG1Proj>())?;
        let out_buf = new_shared_buffer_len(&self.device, out_bytes)?;
        let nb_buf = new_shared_buffer_from_slice(&self.device, &[num_buckets as u32])?;
        let ok = dispatch_1d(
            &self.queue,
            &self.g1_msm_buckets_pso,
            num_buckets,
            &[
                (pts_buf.as_ref(), 0),
                (entries_buf.as_ref(), 1),
                (offsets_buf.as_ref(), 2),
                (out_buf.as_ref(), 3),
                (nb_buf.as_ref(), 4),
            ],
        );
        if !ok {
            return None;
        }
        read_buffer_slice::<GpuG1Proj>(&out_buf, num_buckets)
    }

    /// Batch-decompress 96-byte Koshelev BN254 `G1` triple records on Metal GPU in a single
    /// 3-pass command buffer (prep DM -> batch invert -> 1-thread-per-record sixth root).
    pub(crate) fn g1_koshelev_decompress_batch(
        &self,
        in_records: &[u8],
    ) -> Option<Vec<GpuG1Affine>> {
        if in_records.is_empty() {
            return Some(Vec::new());
        }
        if !in_records.len().is_multiple_of(96) {
            return None;
        }
        let num_records = in_records.len() / 96;
        let num_pts = num_records.checked_mul(3)?;
        let in_buf = new_shared_buffer_from_slice(&self.device, in_records)?;
        let dm_bytes = num_records.checked_mul(std::mem::size_of::<GpuU256>())?;
        let dm_buf = new_shared_buffer_len(&self.device, dm_bytes)?;
        let out_bytes = num_pts.checked_mul(std::mem::size_of::<GpuG1Affine>())?;
        let out_buf = new_shared_buffer_len(&self.device, out_bytes)?;
        let nr_buf = new_shared_buffer_from_slice(&self.device, &[num_records as u32])?;
        let cmd = self.queue.commandBuffer()?;

        // Pass 1: Compute DM = D * M (1 thread per record)
        {
            let enc = cmd.computeCommandEncoder()?;
            enc.setComputePipelineState(&self.g1_koshelev_prep_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(in_buf.as_ref()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(dm_buf.as_ref()), 0, 1);
                enc.setBuffer_offset_atIndex(Some(nr_buf.as_ref()), 0, 2);
            }
            let max_tg = self
                .g1_koshelev_prep_pso
                .maxTotalThreadsPerThreadgroup()
                .clamp(1, 256);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: num_records,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: num_records.clamp(1, max_tg),
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
        }

        // Pass 2: In-place Montgomery batch inversion (32 elements per thread)
        {
            let chunks = num_records.div_ceil(32);
            let enc = cmd.computeCommandEncoder()?;
            enc.setComputePipelineState(&self.fq_batch_inv_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(dm_buf.as_ref()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(nr_buf.as_ref()), 0, 1);
            }
            let max_tg = self
                .fq_batch_inv_pso
                .maxTotalThreadsPerThreadgroup()
                .clamp(1, 256);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: chunks,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: chunks.clamp(1, max_tg),
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
        }

        // Pass 3: Full-occupancy 1-thread-per-record sixth-root decompression
        {
            let enc = cmd.computeCommandEncoder()?;
            enc.setComputePipelineState(&self.g1_koshelev_decomp_pso);
            unsafe {
                enc.setBuffer_offset_atIndex(Some(in_buf.as_ref()), 0, 0);
                enc.setBuffer_offset_atIndex(Some(dm_buf.as_ref()), 0, 1);
                enc.setBuffer_offset_atIndex(Some(out_buf.as_ref()), 0, 2);
                enc.setBuffer_offset_atIndex(Some(nr_buf.as_ref()), 0, 3);
            }
            let max_tg = self
                .g1_koshelev_decomp_pso
                .maxTotalThreadsPerThreadgroup()
                .clamp(1, 256);
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: num_records,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: num_records.clamp(1, max_tg),
                    height: 1,
                    depth: 1,
                },
            );
            enc.endEncoding();
        }

        cmd.commit();
        cmd.waitUntilCompleted();
        if cmd.status() != MTLCommandBufferStatus::Completed || cmd.error().is_some() {
            return None;
        }
        read_buffer_slice::<GpuG1Affine>(&out_buf, num_pts)
    }

    /// Batch-decompress 64-byte Koshelev BN254 `G2` records on Metal GPU in a single
    /// 3-pass command buffer (prep D -> batch invert -> 1-thread-per-point sixth root).
    pub(crate) fn g2_koshelev_decompress_batch(
        &self,
        in_records: &[u8],
    ) -> Option<Vec<GpuG2Affine>> {
        if in_records.is_empty() {
            return Some(Vec::new());
        }
        if !in_records.len().is_multiple_of(64) {
            return None;
        }
        let count = in_records.len() / 64;
        let in_buf = new_shared_buffer_from_slice(&self.device, in_records)?;
        let d_bytes = count.checked_mul(std::mem::size_of::<GpuU256>())?;
        let d_buf = new_shared_buffer_len(&self.device, d_bytes)?;
        let out_bytes = count.checked_mul(std::mem::size_of::<GpuG2Affine>())?;
        let out_buf = new_shared_buffer_len(&self.device, out_bytes)?;
        let cnt_buf = new_shared_buffer_from_slice(&self.device, &[count as u32])?;
        let cmd = self.queue.commandBuffer()?;

        if !encode_pass_1d(
            &cmd,
            &self.g2_koshelev_prep_pso,
            count,
            &[
                (in_buf.as_ref(), 0),
                (d_buf.as_ref(), 1),
                (cnt_buf.as_ref(), 2),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.fq_batch_inv_pso,
            count.div_ceil(32),
            &[(d_buf.as_ref(), 0), (cnt_buf.as_ref(), 1)],
        ) || !encode_pass_1d(
            &cmd,
            &self.g2_koshelev_decomp_pso,
            count,
            &[
                (in_buf.as_ref(), 0),
                (d_buf.as_ref(), 1),
                (out_buf.as_ref(), 2),
                (cnt_buf.as_ref(), 3),
            ],
        ) {
            return None;
        }

        cmd.commit();
        cmd.waitUntilCompleted();
        if cmd.status() != MTLCommandBufferStatus::Completed || cmd.error().is_some() {
            return None;
        }
        read_buffer_slice::<GpuG2Affine>(&out_buf, count)
    }

    /// Encode `3 * num_records` `G1` scalars directly into `96 * num_records` bytes of
    /// Koshelev 3-point records in a single Metal command buffer (zero CPU round-trip).
    pub(crate) fn batch_enc1_koshelev(&self, scalars: &[GpuU256], out_records: &mut [u8]) -> bool {
        let count = scalars.len();
        if count == 0 {
            return true;
        }
        if !count.is_multiple_of(3) || out_records.len() != count * 32 {
            return false;
        }
        let num_records = count / 3;
        let Some(table_buf) = (if count >= 2048 {
            self.g1_table16_buffer()
        } else {
            self.g1_table_buffer()
        }) else {
            return false;
        };
        let enc_pso = if count >= 2048 {
            &self.enc1_16_pso
        } else {
            &self.enc1_pso
        };
        let Some(scalars_buf) = new_shared_buffer_from_slice(&self.device, scalars) else {
            return false;
        };
        let Some(proj_buf) =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG1Proj>())
        else {
            return false;
        };
        let Some(aff_buf) =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG1Affine>())
        else {
            return false;
        };
        let inv_count = num_records * 2;
        let Some(inv_buf) =
            new_shared_buffer_len(&self.device, inv_count * std::mem::size_of::<GpuU256>())
        else {
            return false;
        };
        let Some(out_buf) = new_shared_buffer_len(&self.device, out_records.len()) else {
            return false;
        };
        let Some(cnt_buf) = new_shared_buffer_from_slice(&self.device, &[count as u32]) else {
            return false;
        };
        let Some(nr_buf) = new_shared_buffer_from_slice(&self.device, &[num_records as u32]) else {
            return false;
        };
        let Some(inv_cnt_buf) = new_shared_buffer_from_slice(&self.device, &[inv_count as u32])
        else {
            return false;
        };
        let Some(cmd) = self.queue.commandBuffer() else {
            return false;
        };

        if !encode_pass_1d(
            &cmd,
            enc_pso,
            count,
            &[
                (scalars_buf.as_ref(), 0),
                (table_buf, 1),
                (proj_buf.as_ref(), 2),
                (cnt_buf.as_ref(), 3),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g1_proj_to_aff_pso,
            count.div_ceil(64),
            &[
                (proj_buf.as_ref(), 0),
                (aff_buf.as_ref(), 1),
                (cnt_buf.as_ref(), 2),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g1_koshelev_comp_prep_pso,
            num_records,
            &[
                (aff_buf.as_ref(), 0),
                (inv_buf.as_ref(), 1),
                (nr_buf.as_ref(), 2),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.fq_batch_inv_pso,
            inv_count.div_ceil(32),
            &[(inv_buf.as_ref(), 0), (inv_cnt_buf.as_ref(), 1)],
        ) || !encode_pass_1d(
            &cmd,
            &self.g1_koshelev_comp_encode_pso,
            num_records,
            &[
                (aff_buf.as_ref(), 0),
                (inv_buf.as_ref(), 1),
                (out_buf.as_ref(), 2),
                (nr_buf.as_ref(), 3),
            ],
        ) {
            return false;
        }

        cmd.commit();
        cmd.waitUntilCompleted();
        if cmd.status() != MTLCommandBufferStatus::Completed || cmd.error().is_some() {
            return false;
        }
        let src_ptr = out_buf.contents().as_ptr().cast::<u8>();
        let src = unsafe { std::slice::from_raw_parts(src_ptr, out_records.len()) };
        out_records.copy_from_slice(src);
        true
    }

    /// Encode `count` `G2` scalars directly into `64 * count` bytes of Koshelev `G2`
    /// sixth-root records in a single Metal command buffer (zero CPU round-trip).
    pub(crate) fn batch_enc2_koshelev(&self, scalars: &[GpuU256], out_records: &mut [u8]) -> bool {
        let count = scalars.len();
        if count == 0 {
            return true;
        }
        if out_records.len() != count * 64 {
            return false;
        }
        let Some(table_buf) = (if count >= 2048 {
            self.g2_table14_buffer()
        } else {
            self.g2_table_buffer()
        }) else {
            return false;
        };
        let enc_pso = if count >= 2048 {
            &self.enc2_14_pso
        } else {
            &self.enc2_pso
        };
        let Some(scalars_buf) = new_shared_buffer_from_slice(&self.device, scalars) else {
            return false;
        };
        let Some(proj_buf) =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG2Proj>())
        else {
            return false;
        };
        let Some(aff_buf) =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG2Affine>())
        else {
            return false;
        };
        let inv_count = count * 2;
        let Some(inv_buf) =
            new_shared_buffer_len(&self.device, inv_count * std::mem::size_of::<GpuU256>())
        else {
            return false;
        };
        let Some(out_buf) = new_shared_buffer_len(&self.device, out_records.len()) else {
            return false;
        };
        let Some(cnt_buf) = new_shared_buffer_from_slice(&self.device, &[count as u32]) else {
            return false;
        };
        let Some(inv_cnt_buf) = new_shared_buffer_from_slice(&self.device, &[inv_count as u32])
        else {
            return false;
        };
        let Some(cmd) = self.queue.commandBuffer() else {
            return false;
        };

        if !encode_pass_1d(
            &cmd,
            enc_pso,
            count,
            &[
                (scalars_buf.as_ref(), 0),
                (table_buf, 1),
                (proj_buf.as_ref(), 2),
                (cnt_buf.as_ref(), 3),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g2_proj_to_aff_pso,
            count.div_ceil(32),
            &[
                (proj_buf.as_ref(), 0),
                (aff_buf.as_ref(), 1),
                (cnt_buf.as_ref(), 2),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g2_koshelev_comp_prep_pso,
            count,
            &[
                (aff_buf.as_ref(), 0),
                (inv_buf.as_ref(), 1),
                (cnt_buf.as_ref(), 2),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.fq_batch_inv_pso,
            inv_count.div_ceil(32),
            &[(inv_buf.as_ref(), 0), (inv_cnt_buf.as_ref(), 1)],
        ) || !encode_pass_1d(
            &cmd,
            &self.g2_koshelev_comp_encode_pso,
            count,
            &[
                (aff_buf.as_ref(), 0),
                (inv_buf.as_ref(), 1),
                (out_buf.as_ref(), 2),
                (cnt_buf.as_ref(), 3),
            ],
        ) {
            return false;
        }

        cmd.commit();
        cmd.waitUntilCompleted();
        if cmd.status() != MTLCommandBufferStatus::Completed || cmd.error().is_some() {
            return false;
        }
        let src_ptr = out_buf.contents().as_ptr().cast::<u8>();
        let src = unsafe { std::slice::from_raw_parts(src_ptr, out_records.len()) };
        out_records.copy_from_slice(src);
        true
    }

    /// True batched-affine 16-bit signed Booth `G1` fixed-base encoding on Metal GPU.
    /// Runs 16 windows of affine additions (2 muls + 1 sqr + 32-way shared `fq_batch_inv_32`)
    /// inside a single Metal command buffer, producing affine points directly without Z-normalization.
    pub(crate) fn batch_enc1_affine_gpu(&self, scalars: &[GpuU256]) -> Option<Vec<GpuG1Affine>> {
        let count = scalars.len();
        if count == 0 {
            return Some(Vec::new());
        }
        let table_buf = self.g1_table16_buffer()?;
        let scalars_buf = new_shared_buffer_from_slice(&self.device, scalars)?;
        let acc_buf =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG1Affine>())?;
        let carries_buf = new_shared_buffer_len(&self.device, count)?;
        let dx_buf = new_shared_buffer_len(&self.device, std::mem::size_of_val(scalars))?;
        let cnt_buf = new_shared_buffer_from_slice(&self.device, &[count as u32])?;
        let mut win_params = Vec::with_capacity(16);
        for w in 0..16u32 {
            win_params.push(new_shared_buffer_from_slice(
                &self.device,
                &[w, count as u32],
            )?);
        }
        let cmd = self.queue.commandBuffer()?;

        // Window 0: direct signed table load
        if !encode_pass_1d(
            &cmd,
            &self.g1_enc16_aff_init_pso,
            count,
            &[
                (scalars_buf.as_ref(), 0),
                (table_buf, 1),
                (acc_buf.as_ref(), 2),
                (carries_buf.as_ref(), 3),
                (cnt_buf.as_ref(), 4),
            ],
        ) {
            return None;
        }

        // Windows 1..16: prep_dx -> fq_batch_inv_32 -> affine add
        let inv_chunks = count.div_ceil(32);
        for wp_buf in win_params.iter().skip(1) {
            let wp = wp_buf.as_ref();
            if !encode_pass_1d(
                &cmd,
                &self.g1_enc16_aff_prep_dx_pso,
                count,
                &[
                    (scalars_buf.as_ref(), 0),
                    (table_buf, 1),
                    (acc_buf.as_ref(), 2),
                    (carries_buf.as_ref(), 3),
                    (dx_buf.as_ref(), 4),
                    (wp, 5),
                ],
            ) || !encode_pass_1d(
                &cmd,
                &self.fq_batch_inv_pso,
                inv_chunks,
                &[(dx_buf.as_ref(), 0), (cnt_buf.as_ref(), 1)],
            ) || !encode_pass_1d(
                &cmd,
                &self.g1_enc16_aff_add_pso,
                count,
                &[
                    (scalars_buf.as_ref(), 0),
                    (table_buf, 1),
                    (acc_buf.as_ref(), 2),
                    (carries_buf.as_ref(), 3),
                    (dx_buf.as_ref(), 4),
                    (wp, 5),
                ],
            ) {
                return None;
            }
        }

        cmd.commit();
        cmd.waitUntilCompleted();
        if cmd.status() != MTLCommandBufferStatus::Completed || cmd.error().is_some() {
            return None;
        }
        read_buffer_slice::<GpuG1Affine>(&acc_buf, count)
    }

    /// Submit an asynchronous GPU `G1` compressed-encoding command buffer (returns immediately
    /// after `cmd.commit()` so the caller can overlap CPU work before calling `wait_into`).
    pub(crate) fn submit_enc1_compressed_async(
        &self,
        scalars: &[GpuU256],
    ) -> Option<MetalAsyncBytesJob> {
        let count = scalars.len();
        if count == 0 {
            return None;
        }
        let table_buf = if count >= 2048 {
            self.g1_table16_buffer()?
        } else {
            self.g1_table_buffer()?
        };
        let enc_pso = if count >= 2048 {
            &self.enc1_16_pso
        } else {
            &self.enc1_pso
        };
        let scalars_buf = new_shared_buffer_from_slice(&self.device, scalars)?;
        let proj_buf =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG1Proj>())?;
        let byte_len = count * 32;
        let out_buf = new_shared_buffer_len(&self.device, byte_len)?;
        let cnt_buf = new_shared_buffer_from_slice(&self.device, &[count as u32])?;
        let cmd = self.queue.commandBuffer()?;
        if !encode_pass_1d(
            &cmd,
            enc_pso,
            count,
            &[
                (scalars_buf.as_ref(), 0),
                (table_buf, 1),
                (proj_buf.as_ref(), 2),
                (cnt_buf.as_ref(), 3),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g1_norm_comp_pso,
            count.div_ceil(64),
            &[
                (proj_buf.as_ref(), 0),
                (out_buf.as_ref(), 1),
                (cnt_buf.as_ref(), 2),
            ],
        ) {
            return None;
        }
        cmd.commit();
        Some(MetalAsyncBytesJob {
            cmd,
            out_buf,
            byte_len,
            _keepalive: vec![scalars_buf, proj_buf, cnt_buf],
        })
    }

    /// Submit an asynchronous GPU `G2` compressed-encoding command buffer (returns immediately
    /// after `cmd.commit()` so the caller can overlap CPU work before calling `wait_into`).
    pub(crate) fn submit_enc2_compressed_async(
        &self,
        scalars: &[GpuU256],
    ) -> Option<MetalAsyncBytesJob> {
        let count = scalars.len();
        if count == 0 {
            return None;
        }
        let table_buf = if count >= 2048 {
            self.g2_table14_buffer()?
        } else {
            self.g2_table_buffer()?
        };
        let enc_pso = if count >= 2048 {
            &self.enc2_14_pso
        } else {
            &self.enc2_pso
        };
        let scalars_buf = new_shared_buffer_from_slice(&self.device, scalars)?;
        let proj_buf =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG2Proj>())?;
        let byte_len = count * 64;
        let out_buf = new_shared_buffer_len(&self.device, byte_len)?;
        let cnt_buf = new_shared_buffer_from_slice(&self.device, &[count as u32])?;
        let cmd = self.queue.commandBuffer()?;
        if !encode_pass_1d(
            &cmd,
            enc_pso,
            count,
            &[
                (scalars_buf.as_ref(), 0),
                (table_buf, 1),
                (proj_buf.as_ref(), 2),
                (cnt_buf.as_ref(), 3),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g2_norm_comp_pso,
            count.div_ceil(32),
            &[
                (proj_buf.as_ref(), 0),
                (out_buf.as_ref(), 1),
                (cnt_buf.as_ref(), 2),
            ],
        ) {
            return None;
        }
        cmd.commit();
        Some(MetalAsyncBytesJob {
            cmd,
            out_buf,
            byte_len,
            _keepalive: vec![scalars_buf, proj_buf, cnt_buf],
        })
    }

    /// Submit an asynchronous GPU `G1` Koshelev 3-point encode+compress command buffer.
    pub(crate) fn submit_enc1_koshelev_async(
        &self,
        scalars: &[GpuU256],
    ) -> Option<MetalAsyncBytesJob> {
        let count = scalars.len();
        if count == 0 || !count.is_multiple_of(3) {
            return None;
        }
        let num_records = count / 3;
        let table_buf = if count >= 2048 {
            self.g1_table16_buffer()?
        } else {
            self.g1_table_buffer()?
        };
        let enc_pso = if count >= 2048 {
            &self.enc1_16_pso
        } else {
            &self.enc1_pso
        };
        let scalars_buf = new_shared_buffer_from_slice(&self.device, scalars)?;
        let proj_buf =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG1Proj>())?;
        let aff_buf =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG1Affine>())?;
        let inv_count = num_records * 2;
        let inv_buf =
            new_shared_buffer_len(&self.device, inv_count * std::mem::size_of::<GpuU256>())?;
        let byte_len = count * 32;
        let out_buf = new_shared_buffer_len(&self.device, byte_len)?;
        let cnt_buf = new_shared_buffer_from_slice(&self.device, &[count as u32])?;
        let nr_buf = new_shared_buffer_from_slice(&self.device, &[num_records as u32])?;
        let inv_cnt_buf = new_shared_buffer_from_slice(&self.device, &[inv_count as u32])?;
        let cmd = self.queue.commandBuffer()?;

        if !encode_pass_1d(
            &cmd,
            enc_pso,
            count,
            &[
                (scalars_buf.as_ref(), 0),
                (table_buf, 1),
                (proj_buf.as_ref(), 2),
                (cnt_buf.as_ref(), 3),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g1_proj_to_aff_pso,
            count.div_ceil(64),
            &[
                (proj_buf.as_ref(), 0),
                (aff_buf.as_ref(), 1),
                (cnt_buf.as_ref(), 2),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g1_koshelev_comp_prep_pso,
            num_records,
            &[
                (aff_buf.as_ref(), 0),
                (inv_buf.as_ref(), 1),
                (nr_buf.as_ref(), 2),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.fq_batch_inv_pso,
            inv_count.div_ceil(32),
            &[(inv_buf.as_ref(), 0), (inv_cnt_buf.as_ref(), 1)],
        ) || !encode_pass_1d(
            &cmd,
            &self.g1_koshelev_comp_encode_pso,
            num_records,
            &[
                (aff_buf.as_ref(), 0),
                (inv_buf.as_ref(), 1),
                (out_buf.as_ref(), 2),
                (nr_buf.as_ref(), 3),
            ],
        ) {
            return None;
        }
        cmd.commit();
        Some(MetalAsyncBytesJob {
            cmd,
            out_buf,
            byte_len,
            _keepalive: vec![
                scalars_buf,
                proj_buf,
                aff_buf,
                inv_buf,
                cnt_buf,
                nr_buf,
                inv_cnt_buf,
            ],
        })
    }

    /// Submit an asynchronous GPU `G2` Koshelev 64-byte encode+compress command buffer.
    pub(crate) fn submit_enc2_koshelev_async(
        &self,
        scalars: &[GpuU256],
    ) -> Option<MetalAsyncBytesJob> {
        let count = scalars.len();
        if count == 0 {
            return None;
        }
        let table_buf = if count >= 2048 {
            self.g2_table14_buffer()?
        } else {
            self.g2_table_buffer()?
        };
        let enc_pso = if count >= 2048 {
            &self.enc2_14_pso
        } else {
            &self.enc2_pso
        };
        let scalars_buf = new_shared_buffer_from_slice(&self.device, scalars)?;
        let proj_buf =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG2Proj>())?;
        let aff_buf =
            new_shared_buffer_len(&self.device, count * std::mem::size_of::<GpuG2Affine>())?;
        let inv_count = count * 2;
        let inv_buf =
            new_shared_buffer_len(&self.device, inv_count * std::mem::size_of::<GpuU256>())?;
        let byte_len = count * 64;
        let out_buf = new_shared_buffer_len(&self.device, byte_len)?;
        let cnt_buf = new_shared_buffer_from_slice(&self.device, &[count as u32])?;
        let inv_cnt_buf = new_shared_buffer_from_slice(&self.device, &[inv_count as u32])?;
        let cmd = self.queue.commandBuffer()?;

        if !encode_pass_1d(
            &cmd,
            enc_pso,
            count,
            &[
                (scalars_buf.as_ref(), 0),
                (table_buf, 1),
                (proj_buf.as_ref(), 2),
                (cnt_buf.as_ref(), 3),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g2_proj_to_aff_pso,
            count.div_ceil(32),
            &[
                (proj_buf.as_ref(), 0),
                (aff_buf.as_ref(), 1),
                (cnt_buf.as_ref(), 2),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.g2_koshelev_comp_prep_pso,
            count,
            &[
                (aff_buf.as_ref(), 0),
                (inv_buf.as_ref(), 1),
                (cnt_buf.as_ref(), 2),
            ],
        ) || !encode_pass_1d(
            &cmd,
            &self.fq_batch_inv_pso,
            inv_count.div_ceil(32),
            &[(inv_buf.as_ref(), 0), (inv_cnt_buf.as_ref(), 1)],
        ) || !encode_pass_1d(
            &cmd,
            &self.g2_koshelev_comp_encode_pso,
            count,
            &[
                (aff_buf.as_ref(), 0),
                (inv_buf.as_ref(), 1),
                (out_buf.as_ref(), 2),
                (cnt_buf.as_ref(), 3),
            ],
        ) {
            return None;
        }
        cmd.commit();
        Some(MetalAsyncBytesJob {
            cmd,
            out_buf,
            byte_len,
            _keepalive: vec![
                scalars_buf,
                proj_buf,
                aff_buf,
                inv_buf,
                cnt_buf,
                inv_cnt_buf,
            ],
        })
    }
}

/// Handle to an in-flight asynchronous Metal command buffer producing `byte_len` output bytes.
pub(crate) struct MetalAsyncBytesJob {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    out_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    byte_len: usize,
    _keepalive: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

impl MetalAsyncBytesJob {
    pub(crate) fn wait_into(self, dst: &mut [u8]) -> bool {
        if dst.len() != self.byte_len {
            return false;
        }
        self.cmd.waitUntilCompleted();
        if self.cmd.status() != MTLCommandBufferStatus::Completed || self.cmd.error().is_some() {
            return false;
        }
        let src_ptr = self.out_buf.contents().as_ptr().cast::<u8>();
        // SAFETY: `waitUntilCompleted` succeeded, `out_buf` uses `StorageModeShared`, and
        // `out_buf.length() >= self.byte_len == dst.len()`.
        let src = unsafe { std::slice::from_raw_parts(src_ptr, self.byte_len) };
        dst.copy_from_slice(src);
        true
    }
}

pub(crate) struct XtrGiantGpuSession {
    seeds_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    coeffs_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    bitmap_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    hits_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    hit_count_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    params_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    n_lanes: usize,
    bitmap_mask: u64,
    steps_per_lane: u32,
    max_hits: usize,
}
