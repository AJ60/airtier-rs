pub mod safetensors;

use memmap2::Mmap;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use thiserror::Error;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid GGUF magic")]
    InvalidMagic,
    #[error("unsupported GGUF version: {0}")]
    UnsupportedVersion(u32),
    #[error("unexpected EOF while parsing GGUF at offset {0}")]
    UnexpectedEof(usize),
    #[error("invalid UTF-8 string in GGUF metadata")]
    InvalidUtf8,
    #[error("unknown GGUF metadata value type: {0}")]
    UnknownValueType(u32),
    #[error("unknown GGML tensor type: {0}")]
    UnknownTensorType(u32),
    #[error("tensor data out of bounds for '{0}'")]
    TensorOutOfBounds(String),
    #[error("integer overflow in GGUF layout")]
    Overflow,
    #[error("duplicate tensor name '{0}' in GGUF")]
    DuplicateTensor(String),
    #[error("invalid tensor header: {0}")]
    InvalidTensorHeader(String),
}

/// GGUF tensors never carry more than a handful of dimensions (embeddings 2, packed MoE 3).
/// A file-controlled `n_dims` is used to pre-allocate and to bound a read loop, so an
/// absurd value is rejected up front instead of triggering a huge allocation or a slow scan.
const MAX_TENSOR_DIMS: usize = 64;
/// Pre-allocation cap for the dims vector; the loop is EOF-bounded regardless, so a small
/// initial capacity is plenty and keeps a malformed header from aborting on a giant alloc.
const DIMS_PREALLOC_CAP: usize = 8;
/// Ceiling on the shard count parsed out of a `*-00001-of-NNNNN.gguf` filename. Guards the
/// pre-allocation and existence-scan loop in `discover_split_parts` against hostile names.
const MAX_SPLIT_PARTS: usize = 4096;

/// GGML tensor quantization / storage types (subset of llama.cpp enum values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ1S,
    IQ4NL,
    IQ3S,
    IQ2S,
    IQ4XS,
    I8,
    I16,
    I32,
    I64,
    F64,
    IQ1M,
    BF16,
    MXFP4,
    Q2_0,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, FormatError> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            39 => Self::MXFP4,
            42 => Self::Q2_0,
            other => return Err(FormatError::UnknownTensorType(other)),
        })
    }

    /// Block element count and byte size per block.
    pub fn block_layout(self) -> (u64, u64) {
        match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::BF16 | Self::I16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::IQ2XXS => (256, 66),
            Self::IQ2XS => (256, 74),
            Self::IQ3XXS => (256, 98),
            Self::IQ1S => (256, 50),
            Self::IQ4NL => (32, 18),
            Self::IQ3S => (256, 110),
            Self::IQ2S => (256, 82),
            Self::IQ4XS => (256, 136),
            Self::IQ1M => (256, 56),
            Self::MXFP4 => (32, 17),
            Self::Q2_0 => (64, 18),
        }
    }

    /// Exact byte size of `num_elements` stored in this type.
    pub fn byte_size(self, num_elements: u64) -> Result<u64, FormatError> {
        let (block_elems, block_bytes) = self.block_layout();
        let blocks = num_elements
            .checked_add(block_elems - 1)
            .ok_or(FormatError::Overflow)?
            / block_elems;
        blocks.checked_mul(block_bytes).ok_or(FormatError::Overflow)
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint8(v) => Some(*v as u64),
            Self::Uint16(v) => Some(*v as u64),
            Self::Uint32(v) => Some(*v as u64),
            Self::Uint64(v) => Some(*v),
            Self::Int32(v) if *v >= 0 => Some(*v as u64),
            Self::Int64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GgufSummary {
    pub version: u32,
    pub architecture: Option<String>,
    pub model_name: Option<String>,
    pub block_count: Option<u64>,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub tensor_count: usize,
    pub metadata_count: usize,
    pub total_tensor_bytes: u64,
    pub alignment: u64,
    pub dtypes: BTreeMap<String, usize>,
}

/// Zero-copy memory-mapped GGUF v2/v3 file.
pub struct GgufFile {
    mmap: Mmap,
    source_path: Option<PathBuf>,
    extra_shards: Vec<GgufFile>,
    tensor_to_shard: BTreeMap<String, usize>,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: usize,
    pub metadata: BTreeMap<String, MetadataValue>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let p = path.as_ref().to_path_buf();
        let file = File::open(&p)?;
        // Safety: GGUF files are read-only immutable model artifacts.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut g = Self::parse_mmap(mmap)?;
        g.source_path = Some(p);
        Ok(g)
    }

    /// Open a single GGUF or automatically attach sibling split shards (`*-00001-of-NNNNN.gguf`)
    /// so every downstream engine and server transparently accesses all tensors via `tensor_bytes`.
    pub fn open_auto_split<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let paths = discover_split_parts(path.as_ref());
        let mut primary = Self::open(&paths[0])?;
        for (extra_idx, extra_path) in paths.iter().skip(1).enumerate() {
            let shard = Self::open(extra_path)?;
            for (name, info) in &shard.tensors {
                if !primary.tensors.contains_key(name) {
                    primary.tensors.insert(name.clone(), info.clone());
                    primary.tensor_to_shard.insert(name.clone(), extra_idx);
                }
            }
            primary.extra_shards.push(shard);
        }
        Ok(primary)
    }

    /// Number of GGUF shard files backing this handle (1 for single-file models).
    pub fn shard_count(&self) -> usize {
        1 + self.extra_shards.len()
    }

    fn parse_mmap(mmap: Mmap) -> Result<Self, FormatError> {
        let mut cursor = Cursor::new(&mmap);
        let magic = cursor.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(FormatError::InvalidMagic);
        }
        let version = cursor.read_u32()?;
        if version != 2 && version != 3 {
            return Err(FormatError::UnsupportedVersion(version));
        }

        let tensor_count = cursor.read_u64()? as usize;
        let kv_count = cursor.read_u64()? as usize;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cursor.read_string()?;
            let val_type = cursor.read_u32()?;
            let val = read_value(&mut cursor, val_type)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = cursor.read_string()?;
            let n_dims = cursor.read_u32()? as usize;
            // `n_dims` is file-controlled: bound it before using it to pre-allocate or to drive
            // a read loop, so a malformed header cannot abort on a giant allocation or stall on
            // an effectively infinite scan.
            if n_dims > MAX_TENSOR_DIMS {
                return Err(FormatError::InvalidTensorHeader(format!(
                    "tensor '{name}' declares {n_dims} dimensions (max {MAX_TENSOR_DIMS})"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims.min(DIMS_PREALLOC_CAP));
            let mut num_elems = 1u64;
            for _ in 0..n_dims {
                let d = cursor.read_u64()?;
                num_elems = num_elems.checked_mul(d).ok_or(FormatError::Overflow)?;
                dims.push(d);
            }
            let ggml_type = GgmlType::from_u32(cursor.read_u32()?)?;
            let offset = cursor.read_u64()?;
            let byte_len = ggml_type.byte_size(num_elems)?;
            // Tensor names are keys; a duplicate signals a corrupted or hostile file and would
            // otherwise silently overwrite the earlier entry.
            if tensors.contains_key(&name) {
                return Err(FormatError::DuplicateTensor(name));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    byte_len,
                },
            );
        }

        let pos = cursor.pos as u64;
        let data_offset = align_up(pos, alignment) as usize;

        for info in tensors.values() {
            let start = data_offset
                .checked_add(info.offset as usize)
                .ok_or(FormatError::Overflow)?;
            let end = start
                .checked_add(info.byte_len as usize)
                .ok_or(FormatError::Overflow)?;
            if end > mmap.len() {
                return Err(FormatError::TensorOutOfBounds(info.name.clone()));
            }
        }

        Ok(Self {
            mmap,
            source_path: None,
            extra_shards: Vec::new(),
            tensor_to_shard: BTreeMap::new(),
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    /// Zero-copy slice view into a tensor's raw bytes inside the mmap (or attached split shard).
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        if let Some(&shard_idx) = self.tensor_to_shard.get(name) {
            return self.extra_shards.get(shard_idx)?.tensor_bytes(name);
        }
        let info = self.tensors.get(name)?;
        let start = self.data_offset + info.offset as usize;
        let end = start + info.byte_len as usize;
        Some(&self.mmap[start..end])
    }

    /// Return `(shard_path, file_byte_offset, byte_len)` for any tensor (primary or split shard).
    pub fn tensor_shard_file_offset(&self, name: &str) -> Option<(PathBuf, u64, u64)> {
        if let Some(&shard_idx) = self.tensor_to_shard.get(name) {
            return self.extra_shards.get(shard_idx)?.tensor_shard_file_offset(name);
        }
        let path = self.source_path.clone()?;
        let info = self.tensors.get(name)?;
        Some((path, self.data_offset as u64 + info.offset, info.byte_len))
    }

    /// File offset of a tensor's raw data, for explicit `seek_read` SSD-tier reads.
    /// Returns `None` if the tensor is not found or lives in a split shard.
    pub fn tensor_file_offset(&self, name: &str) -> Option<u64> {
        if self.tensor_to_shard.contains_key(name) {
            return None;
        }
        let info = self.tensors.get(name)?;
        Some(self.data_offset as u64 + info.offset as u64)
    }

    /// Issue an OS virtual-memory prefetch hint for a byte range inside this mapped GGUF.
    /// Uses `PrefetchVirtualMemory` on Windows and `madvise(MADV_WILLNEED)` on Linux/macOS.
    pub fn prefetch_range(&self, offset: usize, len: usize) {
        if let Some(end) = offset.checked_add(len) {
            if end <= self.mmap.len() && len > 0 {
                prefetch_slice(&self.mmap[offset..end]);
            }
        }
    }

    /// Issue an OS prefetch hint for a named tensor's mapped byte range.
    pub fn prefetch_tensor(&self, name: &str) {
        if let Some(bytes) = self.tensor_bytes(name) {
            prefetch_slice(bytes);
        }
    }

    pub fn summary(&self) -> GgufSummary {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let model_name = self
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let arch_u64 = |suffix: &str| {
            let prefix = arch.as_deref()?;
            self.metadata
                .get(&format!("{prefix}.{suffix}"))
                .and_then(|v| v.as_u64())
        };

        let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_tensor_bytes = 0u64;
        for t in self.tensors.values() {
            *dtypes.entry(format!("{:?}", t.ggml_type)).or_insert(0) += 1;
            total_tensor_bytes += t.byte_len;
        }

        GgufSummary {
            version: self.version,
            architecture: arch.clone(),
            model_name,
            block_count: arch_u64("block_count"),
            context_length: arch_u64("context_length"),
            embedding_length: arch_u64("embedding_length"),
            head_count: arch_u64("attention.head_count"),
            head_count_kv: arch_u64("attention.head_count_kv"),
            tensor_count: self.tensors.len(),
            metadata_count: self.metadata.len(),
            total_tensor_bytes,
            alignment: self.alignment,
            dtypes,
        }
    }
}

fn align_up(value: u64, align: u64) -> u64 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// Unified zero-copy loader across single or split multi-part GGUF shards
/// (e.g. `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` + `00002-of-00002.gguf`).
pub struct MultipartGguf {
    pub shards: Vec<GgufFile>,
    tensor_to_shard: BTreeMap<String, usize>,
}

impl MultipartGguf {
    /// Open `path` and automatically attach sibling split parts when the filename matches
    /// `*-00001-of-NNNNN.gguf`.
    pub fn open_auto_split<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let p = path.as_ref();
        let paths = discover_split_parts(p);
        Self::open_parts(&paths)
    }

    pub fn open_parts(paths: &[std::path::PathBuf]) -> Result<Self, FormatError> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut tensor_to_shard = BTreeMap::new();
        for (idx, p) in paths.iter().enumerate() {
            let shard = GgufFile::open(p)?;
            for name in shard.tensors.keys() {
                tensor_to_shard.insert(name.clone(), idx);
            }
            shards.push(shard);
        }
        Ok(Self {
            shards,
            tensor_to_shard,
        })
    }

    pub fn primary(&self) -> &GgufFile {
        &self.shards[0]
    }

    pub fn total_tensors(&self) -> usize {
        self.tensor_to_shard.len()
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.shards
            .iter()
            .flat_map(|s| s.tensors.values())
            .map(|t| t.byte_len)
            .sum()
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let &idx = self.tensor_to_shard.get(name)?;
        self.shards[idx].tensor_bytes(name)
    }

    /// File offset of a tensor's raw data. Not implemented for multipart shards (returns None).
    pub fn tensor_file_offset(&self, _name: &str) -> Option<u64> {
        None
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        let &idx = self.tensor_to_shard.get(name)?;
        self.shards[idx].tensors.get(name)
    }

    /// Issue an OS prefetch hint for a named tensor across multi-part GGUF shards.
    pub fn prefetch_tensor(&self, name: &str) {
        if let Some(bytes) = self.tensor_bytes(name) {
            prefetch_slice(bytes);
        }
    }
}

/// Hint the OS to asynchronously fault a single mapped byte slice into RAM.
#[inline]
pub fn prefetch_slice(slice: &[u8]) {
    if slice.is_empty() {
        return;
    }
    prefetch_slices(&[slice]);
}

/// Hint the OS to asynchronously fault multiple mapped byte slices in one syscall (when supported).
pub fn prefetch_slices(slices: &[&[u8]]) {
    if slices.is_empty() {
        return;
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Win32MemoryRangeEntry {
            virtual_address: *const core::ffi::c_void,
            number_of_bytes: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn PrefetchVirtualMemory(
                h_process: *mut core::ffi::c_void,
                number_of_entries: usize,
                virtual_addresses: *const Win32MemoryRangeEntry,
                flags: u32,
            ) -> i32;
        }
        let entries: Vec<Win32MemoryRangeEntry> = slices
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| Win32MemoryRangeEntry {
                virtual_address: s.as_ptr() as *const core::ffi::c_void,
                number_of_bytes: s.len(),
            })
            .collect();
        if !entries.is_empty() {
            unsafe {
                let _ = PrefetchVirtualMemory(
                    GetCurrentProcess(),
                    entries.len(),
                    entries.as_ptr(),
                    0,
                );
            }
        }
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        const MADV_WILLNEED: i32 = 3;
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        for s in slices {
            if !s.is_empty() {
                unsafe {
                    let _ = madvise(s.as_ptr() as *mut core::ffi::c_void, s.len(), MADV_WILLNEED);
                }
            }
        }
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let _ = slices;
    }
}

fn discover_split_parts(path: &Path) -> Vec<std::path::PathBuf> {
    let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
        return vec![path.to_path_buf()];
    };
    let Some(marker) = file_name.rfind("-00001-of-") else {
        return vec![path.to_path_buf()];
    };
    let prefix = &file_name[..marker];
    let rest = &file_name[marker + "-00001-of-".len()..];
    let Some(total_str) = rest.strip_suffix(".gguf") else {
        return vec![path.to_path_buf()];
    };
    let Ok(total) = total_str.parse::<usize>() else {
        return vec![path.to_path_buf()];
    };
    // `total` comes from the filename; a hostile name like `-00001-of-999999999999.gguf` would
    // otherwise drive a giant `with_capacity` and a near-infinite existence-scan loop. Real
    // checkpoints split into far fewer parts than this generous ceiling.
    if total <= 1 || total > MAX_SPLIT_PARTS {
        return vec![path.to_path_buf()];
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut found = Vec::with_capacity(total);
    for i in 1..=total {
        let candidate = parent.join(format!("{prefix}-{i:05}-of-{total:05}.gguf"));
        if candidate.exists() {
            found.push(candidate);
        }
    }
    if found.is_empty() {
        vec![path.to_path_buf()]
    } else {
        found
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(FormatError::UnexpectedEof(self.pos))?;
        if end > self.buf.len() {
            return Err(FormatError::UnexpectedEof(self.pos));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8, FormatError> {
        Ok(self.read_bytes(1)?[0] as i8)
    }
    fn read_u16(&mut self) -> Result<u16, FormatError> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16, FormatError> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, FormatError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, FormatError> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, FormatError> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, FormatError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, FormatError> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, FormatError> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_string(&mut self) -> Result<String, FormatError> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|_| FormatError::InvalidUtf8)
    }
}

fn read_value(cursor: &mut Cursor<'_>, value_type: u32) -> Result<MetadataValue, FormatError> {
    Ok(match value_type {
        0 => MetadataValue::Uint8(cursor.read_u8()?),
        1 => MetadataValue::Int8(cursor.read_i8()?),
        2 => MetadataValue::Uint16(cursor.read_u16()?),
        3 => MetadataValue::Int16(cursor.read_i16()?),
        4 => MetadataValue::Uint32(cursor.read_u32()?),
        5 => MetadataValue::Int32(cursor.read_i32()?),
        6 => MetadataValue::Float32(cursor.read_f32()?),
        7 => MetadataValue::Bool(cursor.read_u8()? != 0),
        8 => MetadataValue::String(cursor.read_string()?),
        9 => {
            let elem_type = cursor.read_u32()?;
            let len = cursor.read_u64()? as usize;
            let mut items = Vec::with_capacity(len.min(1024));
            for _ in 0..len {
                items.push(read_value(cursor, elem_type)?);
            }
            MetadataValue::Array(items)
        }
        10 => MetadataValue::Uint64(cursor.read_u64()?),
        11 => MetadataValue::Int64(cursor.read_i64()?),
        12 => MetadataValue::Float64(cursor.read_f64()?),
        other => return Err(FormatError::UnknownValueType(other)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_gguf_string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_gguf_v3_zero_copy() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&2u64.to_le_bytes()); // kv_count

        // KV 1: general.architecture = "qwen3"
        write_gguf_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_string(&mut buf, "qwen3");

        // KV 2: qwen3.block_count = 36
        write_gguf_string(&mut buf, "qwen3.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&36u32.to_le_bytes());

        // Tensor 0: tok_embd.weight, dims [4], F32, offset 0
        write_gguf_string(&mut buf, "tok_embd.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes());

        let aligned = align_up(buf.len() as u64, DEFAULT_ALIGNMENT) as usize;
        buf.resize(aligned, 0);
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let tmp = std::env::temp_dir().join("airtier_test_sample.gguf");
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&buf).unwrap();
        }
        let gguf = GgufFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let summary = gguf.summary();
        assert_eq!(summary.version, 3);
        assert_eq!(summary.architecture.as_deref(), Some("qwen3"));
        assert_eq!(summary.block_count, Some(36));
        assert_eq!(summary.tensor_count, 1);

        let raw = gguf.tensor_bytes("tok_embd.weight").unwrap();
        assert_eq!(raw.len(), 16);
        let first = f32::from_le_bytes(raw[0..4].try_into().unwrap());
        let last = f32::from_le_bytes(raw[12..16].try_into().unwrap());
        assert_eq!(first, 1.0);
        assert_eq!(last, 4.0);
    }

    // --- malformed-input strictness (regressions for DoS / silent overwrite) ---

    fn gguf_header(tensor_count: u64, kv_count: u64) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&tensor_count.to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());
        buf
    }

    fn write_tmp_gguf(name: &str, buf: &[u8]) -> std::path::PathBuf {
        let tmp = std::env::temp_dir().join(format!("airtier_test_{name}.gguf"));
        let mut f = File::create(&tmp).unwrap();
        f.write_all(buf).unwrap();
        tmp
    }

    // `GgufFile` is not `Debug` (it owns an `Mmap`), so `unwrap_err` is unavailable; this gives
    // the error back without that bound.
    fn open_err(path: &std::path::Path) -> FormatError {
        match GgufFile::open(path) {
            Ok(_) => panic!("expected GgufFile::open to fail for {}", path.display()),
            Err(e) => e,
        }
    }

    #[test]
    fn duplicate_tensor_names_are_rejected() {
        let mut buf = gguf_header(2, 0);
        for _ in 0..2 {
            write_gguf_string(&mut buf, "dup.weight");
            buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
            buf.extend_from_slice(&4u64.to_le_bytes()); // dim = 4
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&0u64.to_le_bytes()); // offset = 0
        }
        let tmp = write_tmp_gguf("dup", &buf);
        let err = open_err(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert!(
            matches!(err, FormatError::DuplicateTensor(ref n) if n == "dup.weight"),
            "got {err:?}"
        );
    }

    #[test]
    fn absurd_dim_count_is_rejected_before_allocating() {
        let mut buf = gguf_header(1, 0);
        write_gguf_string(&mut buf, "bad.weight");
        // n_dims far above MAX_TENSOR_DIMS; the parser must reject before reading dims or
        // pre-allocating, so no dim payload is needed in the file.
        buf.extend_from_slice(&((MAX_TENSOR_DIMS as u32) + 1).to_le_bytes());
        let tmp = write_tmp_gguf("baddims", &buf);
        let err = open_err(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert!(
            matches!(err, FormatError::InvalidTensorHeader(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn truncated_file_returns_eof_not_hang() {
        // Header claims one KV pair, but the string value is missing -> EOF while parsing.
        let mut buf = gguf_header(1, 1);
        write_gguf_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // value type = string, payload absent
        let tmp = write_tmp_gguf("truncated", &buf);
        let err = open_err(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert!(matches!(err, FormatError::UnexpectedEof(_)), "got {err:?}");
    }

    #[test]
    fn open_auto_split_merges_two_synthetic_shards() {
        let dir = std::env::temp_dir().join(format!("airtier_split_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let make_shard = |name: &str, val: f32| {
            let mut b = gguf_header(1, 0);
            write_gguf_string(&mut b, name);
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&4u64.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&0u64.to_le_bytes());
            while b.len() % 32 != 0 {
                b.push(0);
            }
            for _ in 0..4 {
                b.extend_from_slice(&val.to_le_bytes());
            }
            b
        };
        let p1 = dir.join("model-00001-of-00002.gguf");
        let p2 = dir.join("model-00002-of-00002.gguf");
        std::fs::write(&p1, make_shard("a.weight", 1.5)).unwrap();
        std::fs::write(&p2, make_shard("b.weight", -2.25)).unwrap();
        let g = GgufFile::open_auto_split(&p1).unwrap();
        assert_eq!(g.shard_count(), 2);
        assert_eq!(g.tensors.len(), 2);
        let a = f32::from_le_bytes(g.tensor_bytes("a.weight").unwrap()[0..4].try_into().unwrap());
        let b = f32::from_le_bytes(g.tensor_bytes("b.weight").unwrap()[0..4].try_into().unwrap());
        assert_eq!(a, 1.5);
        assert_eq!(b, -2.25);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
