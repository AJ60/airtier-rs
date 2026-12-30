use memmap2::Mmap;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SafetensorsError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid safetensors header: {0}")]
    InvalidHeader(String),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("tensor out of bounds: {0}")]
    OutOfBounds(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct SafetensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// Zero-copy memory-mapped Hugging Face `.safetensors` reader.
pub struct SafetensorsFile {
    mmap: Mmap,
    data_offset: usize,
    pub tensors: BTreeMap<String, SafetensorInfo>,
}

impl SafetensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, SafetensorsError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(SafetensorsError::InvalidHeader("file too small".into()));
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| SafetensorsError::InvalidHeader("header overflow".into()))?;
        if data_offset > mmap.len() {
            return Err(SafetensorsError::InvalidHeader("header exceeds file length".into()));
        }

        let header: BTreeMap<String, Value> = serde_json::from_slice(&mmap[8..data_offset])?;
        let mut tensors = BTreeMap::new();
        for (name, val) in header {
            if name == "__metadata__" {
                continue;
            }
            // dtype is required: silently defaulting a missing dtype to F16 would misread every
            // byte of the tensor.
            let dtype = val
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| SafetensorsError::InvalidHeader(format!("missing dtype for {name}")))?;
            let elem_size = dtype_elem_size(dtype).ok_or_else(|| {
                SafetensorsError::InvalidHeader(format!("unknown dtype '{dtype}' for {name}"))
            })?;
            // shape must be present and every entry must be a non-negative integer; the old
            // `filter_map` silently dropped malformed entries, corrupting the shape.
            let shape_arr = val
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| SafetensorsError::InvalidHeader(format!("missing shape for {name}")))?;
            let mut shape: Vec<usize> = Vec::with_capacity(shape_arr.len());
            let mut num_elems: usize = 1;
            for x in shape_arr {
                let n = x.as_u64().ok_or_else(|| {
                    SafetensorsError::InvalidHeader(format!("non-integer shape entry for {name}"))
                })? as usize;
                num_elems = num_elems.checked_mul(n).ok_or_else(|| {
                    SafetensorsError::InvalidHeader(format!("shape overflow for {name}"))
                })?;
                shape.push(n);
            }
            let offsets = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| SafetensorsError::InvalidHeader(format!("missing offsets for {name}")))?;
            if offsets.len() != 2 {
                return Err(SafetensorsError::InvalidHeader(format!("invalid offsets for {name}")));
            }
            let start = offsets[0]
                .as_u64()
                .ok_or_else(|| SafetensorsError::InvalidHeader(format!("non-integer offset for {name}")))?
                as usize;
            let end = offsets[1]
                .as_u64()
                .ok_or_else(|| SafetensorsError::InvalidHeader(format!("non-integer offset for {name}")))?
                as usize;
            if start > end {
                return Err(SafetensorsError::OutOfBounds(name));
            }
            // The declared byte span must exactly match shape * dtype size; a mismatch means the
            // header is corrupt or hostile (and would make tensor_bytes read the wrong region).
            let len = end - start;
            let expected = num_elems.checked_mul(elem_size).ok_or_else(|| {
                SafetensorsError::InvalidHeader(format!("tensor size overflow for {name}"))
            })?;
            if len != expected {
                return Err(SafetensorsError::InvalidHeader(format!(
                    "tensor '{name}' declares {expected} bytes (shape {shape:?} x {dtype}) but its offsets span {len}"
                )));
            }
            if data_offset.checked_add(end).map_or(true, |e| e > mmap.len()) {
                return Err(SafetensorsError::OutOfBounds(name));
            }
            tensors.insert(
                name.clone(),
                SafetensorInfo {
                    name,
                    dtype: dtype.to_string(),
                    shape,
                    start,
                    end,
                },
            );
        }

        // Two tensors sharing bytes signals corruption; reject rather than serve inconsistent views.
        check_no_overlaps(&tensors)?;

        Ok(Self {
            mmap,
            data_offset,
            tensors,
        })
    }

    /// Zero-copy slice view into the raw bytes of a tensor.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let info = self.tensors.get(name)?;
        Some(&self.mmap[self.data_offset + info.start..self.data_offset + info.end])
    }

    /// Split tensors by logical AirLLM layer prefix (e.g. `model.layers.0`, `embed`, `lm_head`)
    /// into standalone `.safetensors` shards inside `out_dir`.
    pub fn split_to_layer_shards(&self, out_dir: &Path) -> Result<Vec<PathBuf>, SafetensorsError> {
        fs::create_dir_all(out_dir)?;
        let mut groups: BTreeMap<String, Vec<&SafetensorInfo>> = BTreeMap::new();
        for info in self.tensors.values() {
            let group = classify_layer_group(&info.name);
            groups.entry(group).or_default().push(info);
        }

        let mut written = Vec::new();
        for (group, infos) in groups {
            let path = out_dir.join(format!("{group}.safetensors"));
            // Write to a temp file, fsync, then atomically rename. A crash or disk failure
            // mid-write must never leave a truncated shard at the final path, which a later run
            // would mistake for a completed split.
            let tmp_path = out_dir.join(format!("{group}.safetensors.tmp"));
            if let Err(e) = write_shard(&self.mmap, self.data_offset, &infos, &tmp_path) {
                let _ = fs::remove_file(&tmp_path);
                return Err(e);
            }
            fs::rename(&tmp_path, &path)?;
            written.push(path);
        }
        Ok(written)
    }
}

/// Write one layer shard (header + tensor bytes) to `tmp_path` and fsync it. The caller performs
/// the atomic rename into place.
fn write_shard(
    mmap: &Mmap,
    data_offset: usize,
    infos: &[&SafetensorInfo],
    tmp_path: &Path,
) -> Result<(), SafetensorsError> {
    let mut header_map = serde_json::Map::new();
    let mut cursor = 0usize;
    for info in infos {
        let len = info.end - info.start;
        header_map.insert(
            info.name.clone(),
            serde_json::json!({
                "dtype": info.dtype,
                "shape": info.shape,
                "data_offsets": [cursor, cursor + len],
            }),
        );
        cursor += len;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    let mut f = File::create(tmp_path)?;
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&header_bytes)?;
    for info in infos {
        let slice = &mmap[data_offset + info.start..data_offset + info.end];
        f.write_all(slice)?;
    }
    f.flush()?;
    f.sync_all()?;
    Ok(())
}

/// Byte width of each safetensors dtype, or `None` for an unknown/unsupported dtype string.
fn dtype_elem_size(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
        _ => return None,
    })
}

/// Reject files whose tensor byte regions overlap (a corruption / hostile-input signal).
fn check_no_overlaps(tensors: &BTreeMap<String, SafetensorInfo>) -> Result<(), SafetensorsError> {
    let mut ranges: Vec<(usize, usize, &str)> = tensors
        .values()
        .map(|t| (t.start, t.end, t.name.as_str()))
        .collect();
    ranges.sort_by_key(|&(start, _, _)| start);
    for window in ranges.windows(2) {
        let (prev_start, prev_end, prev_name) = window[0];
        let (cur_start, _, cur_name) = window[1];
        // Zero-length tensors are ignored: only a strictly-interior overlap is a conflict.
        if prev_end > prev_start && cur_start < prev_end {
            return Err(SafetensorsError::InvalidHeader(format!(
                "overlapping tensor regions: '{prev_name}' [{prev_start}..{prev_end}) and '{cur_name}' starts at {cur_start}"
            )));
        }
    }
    Ok(())
}

fn classify_layer_group(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some(idx) = rest.split('.').next() {
            if idx.chars().all(|c| c.is_ascii_digit()) {
                return format!("model.layers.{idx}");
            }
        }
    }
    if name.starts_with("model.embed_tokens") {
        "model.embed_tokens".to_string()
    } else if name.starts_with("model.norm") {
        "model.norm".to_string()
    } else if name.starts_with("lm_head") {
        "lm_head".to_string()
    } else {
        "misc".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_and_splits_synthetic_safetensors() {
        let header = serde_json::json!({
            "model.embed_tokens.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "model.layers.0.self_attn.q_proj.weight": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
            "model.layers.1.self_attn.q_proj.weight": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]}
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let src_path = std::env::temp_dir().join("airtier_test_src.safetensors");
        let out_dir = std::env::temp_dir().join("airtier_test_shards");
        let _ = fs::remove_dir_all(&out_dir);

        {
            let mut f = File::create(&src_path).unwrap();
            f.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&header_bytes).unwrap();
            for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }

        let sf = SafetensorsFile::open(&src_path).unwrap();
        assert_eq!(sf.tensors.len(), 3);
        let raw = sf.tensor_bytes("model.layers.0.self_attn.q_proj.weight").unwrap();
        assert_eq!(f32::from_le_bytes(raw[0..4].try_into().unwrap()), 3.0);

        let shards = sf.split_to_layer_shards(&out_dir).unwrap();
        assert_eq!(shards.len(), 3);

        let shard0 = SafetensorsFile::open(out_dir.join("model.layers.0.safetensors")).unwrap();
        let s0_raw = shard0.tensor_bytes("model.layers.0.self_attn.q_proj.weight").unwrap();
        assert_eq!(f32::from_le_bytes(s0_raw[4..8].try_into().unwrap()), 4.0);

        let _ = fs::remove_file(&src_path);
        let _ = fs::remove_dir_all(&out_dir);
    }

    // --- malformed-input strictness (regressions for silent misreads & corruption) ---

    fn build_safetensors(header: Value, data: &[u8]) -> Vec<u8> {
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&header_bytes);
        buf.extend_from_slice(data);
        buf
    }

    // `SafetensorsFile` is not `Debug` (it owns an `Mmap`), so `unwrap_err` is unavailable.
    fn open_safetensors_err(name: &str, buf: &[u8]) -> SafetensorsError {
        let path = std::env::temp_dir().join(format!("airtier_test_st_{name}.safetensors"));
        let mut f = File::create(&path).unwrap();
        f.write_all(buf).unwrap();
        let res = match SafetensorsFile::open(&path) {
            Ok(_) => {
                let _ = fs::remove_file(&path);
                panic!("expected SafetensorsFile::open to fail for {name}");
            }
            Err(e) => e,
        };
        let _ = fs::remove_file(&path);
        res
    }

    #[test]
    fn unknown_dtype_is_rejected() {
        let header = serde_json::json!({
            "w": {"dtype": "QUANTUM", "shape": [2], "data_offsets": [0, 8]}
        });
        let err = open_safetensors_err("baddtype", &build_safetensors(header, &vec![0u8; 8]));
        assert!(matches!(err, SafetensorsError::InvalidHeader(_)), "got {err:?}");
    }

    #[test]
    fn missing_dtype_is_rejected_not_defaulted() {
        let header = serde_json::json!({
            "w": {"shape": [2], "data_offsets": [0, 8]}
        });
        let err = open_safetensors_err("nodtype", &build_safetensors(header, &vec![0u8; 8]));
        assert!(matches!(err, SafetensorsError::InvalidHeader(_)), "got {err:?}");
    }

    #[test]
    fn shape_offset_mismatch_is_rejected() {
        // shape [2] x F32 = 8 bytes expected, but the offsets span only 4.
        let header = serde_json::json!({
            "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}
        });
        let err = open_safetensors_err("mismatch", &build_safetensors(header, &vec![0u8; 8]));
        assert!(matches!(err, SafetensorsError::InvalidHeader(_)), "got {err:?}");
    }

    #[test]
    fn non_integer_shape_entry_is_rejected() {
        let header = serde_json::json!({
            "w": {"dtype": "F32", "shape": [2, -1], "data_offsets": [0, 8]}
        });
        let err = open_safetensors_err("badshape", &build_safetensors(header, &vec![0u8; 8]));
        assert!(matches!(err, SafetensorsError::InvalidHeader(_)), "got {err:?}");
    }

    #[test]
    fn overlapping_tensors_are_rejected() {
        let header = serde_json::json!({
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}
        });
        let err = open_safetensors_err("overlap", &build_safetensors(header, &vec![0u8; 12]));
        assert!(matches!(err, SafetensorsError::InvalidHeader(_)), "got {err:?}");
    }
}
