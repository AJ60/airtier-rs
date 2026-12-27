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
            let dtype = val
                .get("dtype")
                .and_then(|v| v.as_str())
                .unwrap_or("F16")
                .to_string();
            let shape: Vec<usize> = val
                .get("shape")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            let offsets = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| SafetensorsError::InvalidHeader(format!("missing offsets for {name}")))?;
            if offsets.len() != 2 {
                return Err(SafetensorsError::InvalidHeader(format!("invalid offsets for {name}")));
            }
            let start = offsets[0].as_u64().unwrap_or(0) as usize;
            let end = offsets[1].as_u64().unwrap_or(0) as usize;
            if data_offset + end > mmap.len() || start > end {
                return Err(SafetensorsError::OutOfBounds(name));
            }
            tensors.insert(
                name.clone(),
                SafetensorInfo {
                    name,
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }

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
            let mut header_map = serde_json::Map::new();
            let mut cursor = 0usize;
            for info in &infos {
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
            let path = out_dir.join(format!("{group}.safetensors"));
            let mut f = File::create(&path)?;
            f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
            f.write_all(&header_bytes)?;
            for info in &infos {
                let slice = &self.mmap[self.data_offset + info.start..self.data_offset + info.end];
                f.write_all(slice)?;
            }
            written.push(path);
        }
        Ok(written)
    }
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
}
