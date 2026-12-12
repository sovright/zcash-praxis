//! Run-time bindings to AMD's HIP runtime and its run-time compiler (ROCm), shaped like the
//! part of `cudarc` that the device backend uses, so that the backend is one piece of code
//! for both vendors.
//!
//! `libamdhip64` and `libhiprtc` are opened at run time. Without them, or without a device,
//! [`HipContext::new`] fails and callers keep their CPU path.
//!
//! HIP has one context per device for the whole process, so the bindings keep to themselves:
//! everything runs on one stream of their own, which does not synchronize with the default
//! stream or with any other stream of the application, and every call leaves the calling
//! thread's current device as it found it. Copies are synchronous and wait for the kernels
//! queued before them. Freeing a buffer still waits for the device, as `hipFree` always does.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::ops::{Bound, RangeBounds};
use std::sync::{Arc, OnceLock};

use libloading::Library;

/// A failed HIP call: the runtime's error code, or what went wrong before one was returned.
#[derive(Debug, Clone)]
pub(crate) enum HipError {
    /// A shared library or one of its symbols is missing.
    Load(String),
    /// A HIP runtime call returned this non-zero `hipError_t`.
    Code(i32),
    /// A HIPRTC compiler call returned this non-zero `hiprtcResult`.
    Rtc(i32),
    /// The kernel source did not compile; the compiler's log.
    Compile(String),
    /// A request the bindings reject before calling the runtime.
    Invalid(&'static str),
}

impl std::fmt::Display for HipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(what) => write!(f, "HIP runtime not available: {what}"),
            Self::Code(code) => write!(f, "HIP error {code}"),
            Self::Rtc(code) => write!(f, "HIPRTC error {code}"),
            Self::Compile(log) => write!(f, "kernel compilation failed: {log}"),
            Self::Invalid(what) => write!(f, "invalid request: {what}"),
        }
    }
}

impl std::error::Error for HipError {}

pub(crate) type HipResult<T> = Result<T, HipError>;

const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
/// `hipStreamNonBlocking`: the stream does not synchronize with the default stream.
const HIP_STREAM_NON_BLOCKING: c_uint = 1;
/// `hipDeviceScheduleBlockingSync`: a thread waiting for the device sleeps instead of
/// spinning, and leaves its core to the host work beside it.
const HIP_DEVICE_SCHEDULE_BLOCKING_SYNC: c_uint = 4;

/// Words that hold a `hipDeviceProp_tR0600` (1,472 bytes) with room to spare.
const DEVICE_PROP_WORDS: usize = 512;
/// Where `gcnArchName` sits in `hipDeviceProp_tR0600`, and its length. The layout belongs to
/// the versioned entry point `hipGetDevicePropertiesR0600`, so it does not change under it.
const DEVICE_PROP_ARCH: std::ops::Range<usize> = 1160..1160 + 256;

type Ptr = *mut c_void;

/// The entry points used, resolved once. The libraries stay loaded while this lives.
struct Api {
    init: unsafe extern "C" fn(c_uint) -> c_int,
    get_device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    set_device: unsafe extern "C" fn(c_int) -> c_int,
    set_device_flags: unsafe extern "C" fn(c_uint) -> c_int,
    /// `hipGetDevicePropertiesR0600`, which ROCm 5 does not have.
    get_device_properties: Option<unsafe extern "C" fn(*mut c_void, c_int) -> c_int>,
    device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int,
    malloc: unsafe extern "C" fn(*mut Ptr, usize) -> c_int,
    free: unsafe extern "C" fn(Ptr) -> c_int,
    mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> c_int,
    memcpy: unsafe extern "C" fn(Ptr, *const c_void, usize, c_int, Ptr) -> c_int,
    memset: unsafe extern "C" fn(Ptr, c_int, usize, Ptr) -> c_int,
    stream_create: unsafe extern "C" fn(*mut Ptr, c_uint) -> c_int,
    stream_destroy: unsafe extern "C" fn(Ptr) -> c_int,
    stream_synchronize: unsafe extern "C" fn(Ptr) -> c_int,
    module_load_data: unsafe extern "C" fn(*mut Ptr, *const c_void) -> c_int,
    module_unload: unsafe extern "C" fn(Ptr) -> c_int,
    module_get_function: unsafe extern "C" fn(*mut Ptr, Ptr, *const c_char) -> c_int,
    #[allow(clippy::type_complexity)]
    module_launch_kernel: unsafe extern "C" fn(
        Ptr,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Ptr,
        *mut Ptr,
        *mut Ptr,
    ) -> c_int,
    rtc_create_program: unsafe extern "C" fn(
        *mut Ptr,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    rtc_compile_program: unsafe extern "C" fn(Ptr, c_int, *const *const c_char) -> c_int,
    rtc_get_program_log_size: unsafe extern "C" fn(Ptr, *mut usize) -> c_int,
    rtc_get_program_log: unsafe extern "C" fn(Ptr, *mut c_char) -> c_int,
    rtc_get_code_size: unsafe extern "C" fn(Ptr, *mut usize) -> c_int,
    rtc_get_code: unsafe extern "C" fn(Ptr, *mut c_char) -> c_int,
    rtc_destroy_program: unsafe extern "C" fn(*mut Ptr) -> c_int,
    _hip: &'static Library,
    _rtc: &'static Library,
}

/// Opens the first of `names` that loads, also looking in the default ROCm prefix.
fn open(names: &[&str]) -> HipResult<Library> {
    for name in names {
        for candidate in [name.to_string(), format!("/opt/rocm/lib/{name}")] {
            // SAFETY: loading a system library runs its initializers, as linking to it would.
            if let Ok(lib) = unsafe { Library::new(&candidate) } {
                return Ok(lib);
            }
        }
    }
    Err(HipError::Load(names.join(", ")))
}

macro_rules! sym {
    ($lib:expr, $name:literal) => {{
        // SAFETY: the symbol is declared with the signature of the HIP headers.
        let s = unsafe { $lib.get(concat!($name, "\0").as_bytes()) }
            .map_err(|_| HipError::Load($name.into()))?;
        *s
    }};
}

/// Leaks `loaded` for the process lifetime before running fallible initialization so an
/// initialization error never runs `Drop` (and `dlclose` on loaded ROCm libraries).
fn retain_and_init<T>(loaded: T, init: impl FnOnce(&T) -> HipResult<()>) -> HipResult<&'static T> {
    let retained: &'static T = Box::leak(Box::new(loaded));
    init(retained)?;
    Ok(retained)
}

impl Api {
    /// Loads `libamdhip64`/`libhiprtc` and calls `hipInit(0)` at most once per process.
    /// The loaded libraries are intentionally leaked for the process lifetime before
    /// `hipInit(0)` runs because unloading `libamdhip64` via `dlclose` is unsupported by ROCm
    /// and can crash or hang on exit, including on the CPU fallback path after a failed init.
    fn global() -> HipResult<&'static Self> {
        static API: OnceLock<HipResult<&'static Api>> = OnceLock::new();
        API.get_or_init(|| {
            let api = Self::load()?;
            // SAFETY: plain runtime initialization called once per process.
            retain_and_init(api, |api| check(unsafe { (api.init)(0) }))
        })
        .clone()
    }

    fn load() -> HipResult<Self> {
        // Leak each ROCm shared library as soon as it opens so a missing companion library
        // or symbol never runs `dlclose` on an already-loaded ROCm runtime.
        let hip: &'static Library = Box::leak(Box::new(open(&[
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
        ])?));
        let rtc: &'static Library = Box::leak(Box::new(open(&[
            "libhiprtc.so",
            "libhiprtc.so.7",
            "libhiprtc.so.6",
        ])?));
        Ok(Self {
            init: sym!(hip, "hipInit"),
            get_device_count: sym!(hip, "hipGetDeviceCount"),
            get_device: sym!(hip, "hipGetDevice"),
            set_device: sym!(hip, "hipSetDevice"),
            set_device_flags: sym!(hip, "hipSetDeviceFlags"),
            // SAFETY: declared with the signature of the HIP headers.
            get_device_properties: unsafe { hip.get(b"hipGetDevicePropertiesR0600\0") }
                .ok()
                .map(|s| *s),
            device_get_name: sym!(hip, "hipDeviceGetName"),
            malloc: sym!(hip, "hipMalloc"),
            free: sym!(hip, "hipFree"),
            mem_get_info: sym!(hip, "hipMemGetInfo"),
            memcpy: sym!(hip, "hipMemcpyWithStream"),
            memset: sym!(hip, "hipMemsetAsync"),
            stream_create: sym!(hip, "hipStreamCreateWithFlags"),
            stream_destroy: sym!(hip, "hipStreamDestroy"),
            stream_synchronize: sym!(hip, "hipStreamSynchronize"),
            module_load_data: sym!(hip, "hipModuleLoadData"),
            module_unload: sym!(hip, "hipModuleUnload"),
            module_get_function: sym!(hip, "hipModuleGetFunction"),
            module_launch_kernel: sym!(hip, "hipModuleLaunchKernel"),
            rtc_create_program: sym!(rtc, "hiprtcCreateProgram"),
            rtc_compile_program: sym!(rtc, "hiprtcCompileProgram"),
            rtc_get_program_log_size: sym!(rtc, "hiprtcGetProgramLogSize"),
            rtc_get_program_log: sym!(rtc, "hiprtcGetProgramLog"),
            rtc_get_code_size: sym!(rtc, "hiprtcGetCodeSize"),
            rtc_get_code: sym!(rtc, "hiprtcGetCode"),
            rtc_destroy_program: sym!(rtc, "hiprtcDestroyProgram"),
            _hip: hip,
            _rtc: rtc,
        })
    }
}

fn check(code: c_int) -> HipResult<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(HipError::Code(code))
    }
}

fn check_rtc(code: c_int) -> HipResult<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(HipError::Rtc(code))
    }
}

/// Selects device `ordinal` for the calling thread until the result is dropped. HIP keeps the
/// current device per host thread, and the application may have chosen another one.
fn bind_device(api: &Api, ordinal: c_int) -> HipResult<DeviceGuard<'_>> {
    let mut current: c_int = 0;
    // SAFETY: plain runtime calls with a valid out-pointer.
    unsafe {
        check((api.get_device)(&mut current))?;
        if current == ordinal {
            return Ok(DeviceGuard {
                api,
                previous: None,
            });
        }
        check((api.set_device)(ordinal))?;
    }
    Ok(DeviceGuard {
        api,
        previous: Some(current),
    })
}

/// Puts the calling thread's previous device back when dropped.
struct DeviceGuard<'a> {
    api: &'a Api,
    previous: Option<c_int>,
}

impl Drop for DeviceGuard<'_> {
    fn drop(&mut self) {
        if let Some(previous) = self.previous {
            // SAFETY: plain runtime call; `previous` is what the runtime reported.
            unsafe { (self.api.set_device)(previous) };
        }
    }
}

/// The architecture of device `ordinal` as the compiler names it (`gfx1201`, or with target
/// features `gfx90a:sramecc+:xnack-`), if the runtime reports one.
fn device_arch(api: &Api, ordinal: c_int) -> Option<String> {
    let mut prop = [0u64; DEVICE_PROP_WORDS];
    // SAFETY: the buffer is larger than the structure the runtime fills.
    let code = unsafe { (api.get_device_properties?)(prop.as_mut_ptr().cast(), ordinal) };
    if code != 0 {
        return None;
    }
    let bytes: &[u8] = bytemuck::cast_slice(&prop);
    let name = &bytes[DEVICE_PROP_ARCH];
    let name = &name[..name.iter().position(|&b| b == 0)?];
    let known = name.starts_with(b"gfx")
        && name
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b":+-".contains(b));
    known.then(|| String::from_utf8_lossy(name).into_owned())
}

/// One HIP device.
pub(crate) struct HipContext {
    api: &'static Api,
    ordinal: c_int,
    name: String,
    arch: Option<String>,
    /// The stream everything runs on.
    stream: Ptr,
}

// SAFETY: the stream handle is an opaque token the thread-safe HIP runtime accepts from any
// thread.
unsafe impl Send for HipContext {}
// SAFETY: as above.
unsafe impl Sync for HipContext {}

impl Drop for HipContext {
    fn drop(&mut self) {
        // SAFETY: every buffer and module holds this context alive, so nothing is left to
        // run on the stream, which was created in `new` and is destroyed once.
        unsafe { (self.api.stream_destroy)(self.stream) };
    }
}

impl std::fmt::Debug for HipContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipContext")
            .field("name", &self.name)
            .finish()
    }
}

impl HipContext {
    /// Number of HIP devices reported by the runtime.
    pub(crate) fn device_count() -> HipResult<usize> {
        let api = Api::global()?;
        let mut count: c_int = 0;
        // SAFETY: plain runtime call with a valid out-pointer.
        unsafe { check((api.get_device_count)(&mut count))? };
        usize::try_from(count).map_err(|_| HipError::Invalid("negative device count"))
    }

    /// Loads the runtime and selects device `ordinal`.
    pub(crate) fn new(ordinal: usize) -> HipResult<Arc<Self>> {
        let api = Api::global()?;
        let ordinal = c_int::try_from(ordinal).map_err(|_| HipError::Invalid("device ordinal"))?;
        let mut count: c_int = 0;
        // SAFETY: plain runtime call with a valid out-pointer.
        unsafe {
            check((api.get_device_count)(&mut count))?;
        }
        if ordinal >= count {
            return Err(HipError::Invalid("no such device"));
        }
        let mut buf = [0 as c_char; 256];
        // SAFETY: `buf` holds `len` bytes; the runtime writes a NUL-terminated name.
        unsafe {
            check((api.device_get_name)(
                buf.as_mut_ptr(),
                buf.len() as c_int,
                ordinal,
            ))?
        };
        buf[buf.len() - 1] = 0;
        // SAFETY: NUL-terminated above.
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let arch = device_arch(api, ordinal);
        let mut stream: Ptr = std::ptr::null_mut();
        {
            let _device = bind_device(api, ordinal)?;
            // A scheduling hint: without it the waits only cost more host time.
            // SAFETY: plain flags for the device just selected.
            let _ = unsafe { (api.set_device_flags)(HIP_DEVICE_SCHEDULE_BLOCKING_SYNC) };
            // SAFETY: valid out-pointer; the stream belongs to the device just selected.
            check(unsafe { (api.stream_create)(&mut stream, HIP_STREAM_NON_BLOCKING) })?;
        }
        Ok(Arc::new(Self {
            api,
            ordinal,
            name,
            arch,
            stream,
        }))
    }

    /// The device's marketing name.
    pub(crate) fn name(&self) -> HipResult<String> {
        Ok(self.name.clone())
    }

    /// The device's free and total memory in bytes.
    pub(crate) fn mem_get_info(&self) -> HipResult<(usize, usize)> {
        let _device = self.bind()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: valid out-pointers.
        check(unsafe { (self.api.mem_get_info)(&mut free, &mut total) })?;
        Ok((free, total))
    }

    /// The stream of this context: the one stream everything runs on, under the name the
    /// CUDA bindings give theirs.
    pub(crate) fn default_stream(self: &Arc<Self>) -> Arc<HipStream> {
        Arc::new(HipStream { ctx: self.clone() })
    }

    /// Selects this device for the calling thread until the result is dropped.
    fn bind(&self) -> HipResult<DeviceGuard<'_>> {
        bind_device(self.api, self.ordinal)
    }

    /// Compiles HIP C++ `src` for this device and loads the result.
    pub(crate) fn compile(
        self: &Arc<Self>,
        src: &str,
        options: &[&str],
    ) -> HipResult<Arc<HipModule>> {
        let _device = self.bind()?;
        let src = CString::new(src).map_err(|_| HipError::Invalid("NUL in kernel source"))?;
        let name = CString::new("praxis_kernels.cu").expect("no NUL");
        // Left to itself the compiler asks the runtime for the architecture, which it finds
        // by opening the runtime library under a name of its own; some installations do not
        // have that name. It is also the architecture of this device, not of the thread's.
        let arch = self
            .arch
            .as_ref()
            .filter(|_| !options.iter().any(|o| o.starts_with("--offload-arch=")))
            .map(|arch| format!("--offload-arch={arch}"));
        let options: Vec<CString> = options
            .iter()
            .copied()
            .chain(arch.as_deref())
            .map(|o| CString::new(o).map_err(|_| HipError::Invalid("NUL in compile option")))
            .collect::<HipResult<_>>()?;
        let option_ptrs: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
        let api = self.api;
        let mut prog: Ptr = std::ptr::null_mut();
        // SAFETY: the strings outlive the calls; `prog` is destroyed on every path below.
        unsafe {
            check_rtc((api.rtc_create_program)(
                &mut prog,
                src.as_ptr(),
                name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            ))?;
        }
        let built = (|| {
            // SAFETY: `prog` is a live program; buffers are sized by the runtime's own answers.
            unsafe {
                let compiled = (api.rtc_compile_program)(
                    prog,
                    option_ptrs.len() as c_int,
                    option_ptrs.as_ptr(),
                );
                if compiled != 0 {
                    let mut len = 0usize;
                    let mut log = Vec::new();
                    if (api.rtc_get_program_log_size)(prog, &mut len) == 0 && len > 0 {
                        log = vec![0u8; len];
                        (api.rtc_get_program_log)(prog, log.as_mut_ptr().cast());
                    }
                    let log = String::from_utf8_lossy(&log)
                        .trim_end_matches('\0')
                        .to_string();
                    return Err(HipError::Compile(format!("hiprtc error {compiled}: {log}")));
                }
                let mut len = 0usize;
                check_rtc((api.rtc_get_code_size)(prog, &mut len))?;
                let mut code = vec![0u8; len];
                check_rtc((api.rtc_get_code)(prog, code.as_mut_ptr().cast()))?;
                let mut module: Ptr = std::ptr::null_mut();
                check((api.module_load_data)(&mut module, code.as_ptr().cast()))?;
                Ok(module)
            }
        })();
        // SAFETY: `prog` was created above and is not used again.
        unsafe { (api.rtc_destroy_program)(&mut prog) };
        Ok(Arc::new(HipModule {
            module: built?,
            ctx: self.clone(),
        }))
    }
}

/// A loaded code object.
#[derive(Debug)]
pub(crate) struct HipModule {
    module: Ptr,
    ctx: Arc<HipContext>,
}

// SAFETY: the handle is an opaque token the thread-safe HIP runtime accepts from any thread.
unsafe impl Send for HipModule {}
// SAFETY: as above.
unsafe impl Sync for HipModule {}

impl HipModule {
    /// Looks up the kernel `name`.
    pub(crate) fn load_function(self: &Arc<Self>, name: &str) -> HipResult<HipFunction> {
        let c_name = CString::new(name).map_err(|_| HipError::Invalid("NUL in kernel name"))?;
        let mut func: Ptr = std::ptr::null_mut();
        // SAFETY: live module, NUL-terminated name, valid out-pointer.
        check(unsafe {
            (self.ctx.api.module_get_function)(&mut func, self.module, c_name.as_ptr())
        })?;
        Ok(HipFunction {
            func,
            _module: self.clone(),
        })
    }
}

impl Drop for HipModule {
    fn drop(&mut self) {
        // SAFETY: every `HipFunction` holds this module alive, so none is left.
        unsafe { (self.ctx.api.module_unload)(self.module) };
    }
}

/// A kernel of a loaded module.
#[derive(Debug, Clone)]
pub(crate) struct HipFunction {
    func: Ptr,
    _module: Arc<HipModule>,
}

// SAFETY: an opaque runtime handle, as for `HipModule`.
unsafe impl Send for HipFunction {}
// SAFETY: as above.
unsafe impl Sync for HipFunction {}

/// Plain data a device buffer may hold.
pub(crate) trait DeviceRepr: Copy + 'static {}
impl DeviceRepr for u32 {}
impl DeviceRepr for u64 {}

/// A device buffer of `len` values of `T`, freed on drop.
#[derive(Debug)]
pub(crate) struct HipSlice<T> {
    ptr: Ptr,
    len: usize,
    ctx: Arc<HipContext>,
    _values: PhantomData<T>,
}

// SAFETY: the buffer is device memory named by an address; the runtime is thread-safe.
unsafe impl<T: Send> Send for HipSlice<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for HipSlice<T> {}

impl<T> HipSlice<T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The values in `bounds`.
    pub(crate) fn slice(&self, bounds: impl RangeBounds<usize>) -> HipView<'_, T> {
        let start = match bounds.start_bound() {
            Bound::Included(&s) => s,
            Bound::Excluded(&s) => s + 1,
            Bound::Unbounded => 0,
        };
        let end = match bounds.end_bound() {
            Bound::Included(&e) => e + 1,
            Bound::Excluded(&e) => e,
            Bound::Unbounded => self.len,
        };
        assert!(start <= end && end <= self.len, "device slice out of range");
        HipView {
            // Use `wrapping_add` rather than `add` because device pointers are not Rust host
            // allocations.
            ptr: self.ptr.cast::<T>().wrapping_add(start).cast(),
            len: end - start,
            _buffer: PhantomData,
        }
    }
}

impl<T> Drop for HipSlice<T> {
    fn drop(&mut self) {
        let _device = self.ctx.bind();
        // Kernels queued on the stream may still use the buffer.
        // SAFETY: the pointer came from `hipMalloc` and is freed once.
        unsafe {
            (self.ctx.api.stream_synchronize)(self.ctx.stream);
            (self.ctx.api.free)(self.ptr);
        }
    }
}

/// Part of a [`HipSlice`].
#[derive(Debug)]
pub(crate) struct HipView<'a, T> {
    ptr: Ptr,
    len: usize,
    _buffer: PhantomData<&'a HipSlice<T>>,
}

/// Something that names `len` device values of `T`.
pub(crate) trait DevicePtr<T> {
    fn device_ptr(&self) -> *mut c_void;
    fn len(&self) -> usize;
}

impl<T> DevicePtr<T> for HipSlice<T> {
    fn device_ptr(&self) -> *mut c_void {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
}

impl<T> DevicePtr<T> for HipView<'_, T> {
    fn device_ptr(&self) -> *mut c_void {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
}

/// Grid and block shape of a launch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LaunchConfig {
    pub(crate) grid_dim: (u32, u32, u32),
    pub(crate) block_dim: (u32, u32, u32),
    pub(crate) shared_mem_bytes: u32,
}

/// The stream of a [`HipContext`].
#[derive(Debug)]
pub(crate) struct HipStream {
    ctx: Arc<HipContext>,
}

impl HipStream {
    /// The context the stream belongs to.
    pub(crate) fn context(&self) -> &Arc<HipContext> {
        &self.ctx
    }

    fn bytes<T>(len: usize) -> HipResult<usize> {
        len.checked_mul(std::mem::size_of::<T>())
            .ok_or(HipError::Invalid("buffer size overflow"))
    }

    /// Waits for everything queued on the stream.
    pub(crate) fn synchronize(&self) -> HipResult<()> {
        let _device = self.ctx.bind()?;
        // SAFETY: the stream lives as long as its context.
        check(unsafe { (self.ctx.api.stream_synchronize)(self.ctx.stream) })
    }

    /// Allocates `len` values without initializing them.
    ///
    /// # Safety
    /// The contents are indeterminate until written.
    pub(crate) unsafe fn alloc<T: DeviceRepr>(&self, len: usize) -> HipResult<HipSlice<T>> {
        let _device = self.ctx.bind()?;
        let mut ptr: Ptr = std::ptr::null_mut();
        // SAFETY: valid out-pointer; a zero-length buffer still gets a distinct allocation.
        check(unsafe { (self.ctx.api.malloc)(&mut ptr, Self::bytes::<T>(len)?.max(8)) })?;
        Ok(HipSlice {
            ptr,
            len,
            ctx: self.ctx.clone(),
            _values: PhantomData,
        })
    }

    /// Allocates `len` zeroed values. Fresh HIP allocations are not zeroed by the runtime.
    pub(crate) fn alloc_zeros<T: DeviceRepr>(&self, len: usize) -> HipResult<HipSlice<T>> {
        // SAFETY: zeroed right below.
        let mut buf = unsafe { self.alloc::<T>(len) }?;
        self.memset_zeros(&mut buf)?;
        Ok(buf)
    }

    /// Zeroes `dst`, after the kernels queued before the call, and waits for it.
    pub(crate) fn memset_zeros<T: DeviceRepr>(&self, dst: &mut HipSlice<T>) -> HipResult<()> {
        let _device = self.ctx.bind()?;
        let bytes = Self::bytes::<T>(dst.len)?;
        // SAFETY: `dst` owns `len` values at `ptr`.
        check(unsafe { (self.ctx.api.memset)(dst.ptr, 0, bytes, self.ctx.stream) })?;
        self.synchronize()
    }

    /// Copies `src` to a new device buffer.
    pub(crate) fn clone_htod<T: DeviceRepr>(&self, src: &[T]) -> HipResult<HipSlice<T>> {
        // SAFETY: fully written right below.
        let mut dst = unsafe { self.alloc::<T>(src.len()) }?;
        self.memcpy_htod(src, &mut dst)?;
        Ok(dst)
    }

    /// Copies `src` over the start of `dst`, after the kernels queued before the call.
    pub(crate) fn memcpy_htod<T: DeviceRepr>(
        &self,
        src: &[T],
        dst: &mut HipSlice<T>,
    ) -> HipResult<()> {
        if src.len() > dst.len {
            return Err(HipError::Invalid(
                "host slice longer than the device buffer",
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        let _device = self.ctx.bind()?;
        // SAFETY: both sides hold `len` values of `T`; the copy returns when it is done.
        check(unsafe {
            (self.ctx.api.memcpy)(
                dst.ptr,
                src.as_ptr().cast(),
                Self::bytes::<T>(src.len())?,
                HIP_MEMCPY_HOST_TO_DEVICE,
                self.ctx.stream,
            )
        })
    }

    /// Copies device values to `dst`, after the kernels queued before the call.
    pub(crate) fn memcpy_dtoh<T: DeviceRepr, S: DevicePtr<T>>(
        &self,
        src: &S,
        dst: &mut [T],
    ) -> HipResult<()> {
        if src.len() != dst.len() {
            return Err(HipError::Invalid("host and device lengths differ"));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let _device = self.ctx.bind()?;
        // SAFETY: both sides hold `len` values of `T`; the copy returns when it is done.
        check(unsafe {
            (self.ctx.api.memcpy)(
                dst.as_mut_ptr().cast(),
                src.device_ptr(),
                Self::bytes::<T>(dst.len())?,
                HIP_MEMCPY_DEVICE_TO_HOST,
                self.ctx.stream,
            )
        })
    }

    /// Copies device values to a new vector.
    pub(crate) fn clone_dtoh<T: DeviceRepr, S: DevicePtr<T>>(&self, src: &S) -> HipResult<Vec<T>> {
        let len = src.len();
        let mut out = Vec::<T>::with_capacity(len);
        if len > 0 {
            let _device = self.ctx.bind()?;
            // SAFETY: `out` has room for `len` values, which the copy writes before it
            // returns; `T` is plain data, so any bytes are a valid value.
            unsafe {
                check((self.ctx.api.memcpy)(
                    out.as_mut_ptr().cast(),
                    src.device_ptr(),
                    Self::bytes::<T>(len)?,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    self.ctx.stream,
                ))?;
                out.set_len(len);
            }
        }
        Ok(out)
    }

    /// Starts collecting the arguments of a launch of `func`.
    pub(crate) fn launch_builder<'a>(&'a self, func: &'a HipFunction) -> LaunchArgs<'a> {
        LaunchArgs {
            stream: self,
            func,
            values: Vec::new(),
        }
    }
}

/// The arguments of one kernel launch, in order. Each is kept as one 8-byte value: a device
/// address, or a scalar in its low bytes.
#[derive(Debug)]
pub(crate) struct LaunchArgs<'a> {
    stream: &'a HipStream,
    func: &'a HipFunction,
    values: Vec<u64>,
}

/// Appends one kernel argument.
pub(crate) trait PushKernelArg<T> {
    fn arg(&mut self, value: T) -> &mut Self;
}

impl<'a, 'b, T> PushKernelArg<&'b HipSlice<T>> for LaunchArgs<'a> {
    fn arg(&mut self, value: &'b HipSlice<T>) -> &mut Self {
        self.values.push(value.ptr as u64);
        self
    }
}

impl<'a, 'b, T> PushKernelArg<&'b mut HipSlice<T>> for LaunchArgs<'a> {
    fn arg(&mut self, value: &'b mut HipSlice<T>) -> &mut Self {
        self.values.push(value.ptr as u64);
        self
    }
}

impl<'a, 'b> PushKernelArg<&'b u32> for LaunchArgs<'a> {
    fn arg(&mut self, value: &'b u32) -> &mut Self {
        self.values.push(u64::from(*value));
        self
    }
}

impl<'a, 'b> PushKernelArg<&'b u64> for LaunchArgs<'a> {
    fn arg(&mut self, value: &'b u64) -> &mut Self {
        self.values.push(*value);
        self
    }
}

impl LaunchArgs<'_> {
    /// Queues the kernel on the stream.
    ///
    /// # Safety
    /// The arguments must match the kernel's parameters in number, order and type, and every
    /// buffer must be large enough for what the kernel reads and writes with this shape.
    pub(crate) unsafe fn launch(&mut self, cfg: LaunchConfig) -> HipResult<()> {
        let ctx = &self.stream.ctx;
        let _device = ctx.bind()?;
        // The runtime reads each argument through its pointer, with the size the kernel
        // declares; the low bytes of a little-endian `u64` are the `u32` it stands for.
        let mut params: Vec<Ptr> = self
            .values
            .iter_mut()
            .map(|v| (v as *mut u64).cast())
            .collect();
        // SAFETY: `params` points at live values; the caller vouches for the kernel contract.
        check(unsafe {
            (ctx.api.module_launch_kernel)(
                self.func.func,
                cfg.grid_dim.0,
                cfg.grid_dim.1,
                cfg.grid_dim.2,
                cfg.block_dim.0,
                cfg.block_dim.1,
                cfg.block_dim.2,
                cfg.shared_mem_bytes,
                ctx.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn retain_and_init_does_not_drop_on_init_failure() {
        static DROPPED: AtomicBool = AtomicBool::new(false);
        #[derive(Debug)]
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                DROPPED.store(true, Ordering::SeqCst);
            }
        }

        let err = retain_and_init(Guard, |_| Err(HipError::Code(100))).unwrap_err();
        assert!(matches!(err, HipError::Code(100)));
        assert!(
            !DROPPED.load(Ordering::SeqCst),
            "loaded runtime handle must stay leaked when initialization fails"
        );
    }
}
