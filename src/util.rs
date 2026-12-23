use anyhow::Context as _;
use futures::{FutureExt as _, TryStreamExt as _, future::BoxFuture};
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use std::fmt;
use std::path::{Path, PathBuf};
use tokio::fs;

pub fn create_rngs(requested_seed: Option<u64>) -> (u64, SmallRng, SmallRng) {
    let s = requested_seed.unwrap_or_else(|| rand::rng().random::<u64>());
    (s, SmallRng::seed_from_u64(s), SmallRng::seed_from_u64(s))
}

/// What a file of the `storage/` directory is used for, derived from its parent directories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorageCategory {
    Dense,
    DenseQuant,
    MultiDense,
    MultiDenseQuant,
    Sparse,
    Payload,
    Other,
}

/// Per-category size breakdown of a Qdrant `storage/` directory.
///
/// Each file is bucketed into exactly one category (buckets are disjoint;
/// their sum equals `total`):
/// * `dense`             -- `vector_storage-dense-*` without quantization
/// * `dense_quant`       -- `vector_storage-dense-*` using bq/pq/sq/tq/hnsw-inline
/// * `multi_dense`       -- `vector_storage-multi-dense-*` without quantization
/// * `multi_dense_quant` -- `vector_storage-multi-dense-*` using bq/pq/sq/tq
/// * `sparse`            -- `vector_storage-sparse-*`
/// * `payload`           -- `payload_index/` or `payload_storage/` subtrees
/// * `other`             -- segment metadata, WAL, id_tracker, etc.
#[derive(Default, Debug, Clone, Copy)]
pub struct StorageBreakdown {
    pub total: u64,
    pub dense: u64,
    pub dense_quant: u64,
    pub multi_dense: u64,
    pub multi_dense_quant: u64,
    pub sparse: u64,
    pub payload: u64,
    pub other: u64,
}

impl StorageBreakdown {
    fn add(&mut self, category: StorageCategory, len: u64) {
        self.total += len;
        let bucket = match category {
            StorageCategory::Dense => &mut self.dense,
            StorageCategory::DenseQuant => &mut self.dense_quant,
            StorageCategory::MultiDense => &mut self.multi_dense,
            StorageCategory::MultiDenseQuant => &mut self.multi_dense_quant,
            StorageCategory::Sparse => &mut self.sparse,
            StorageCategory::Payload => &mut self.payload,
            StorageCategory::Other => &mut self.other,
        };
        *bucket += len;
    }
}

impl fmt::Display for StorageBreakdown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (dense={} dense_q={} multi={} multi_q={} sparse={} payload={} other={})",
            format_mb(self.total),
            format_mb(self.dense),
            format_mb(self.dense_quant),
            format_mb(self.multi_dense),
            format_mb(self.multi_dense_quant),
            format_mb(self.sparse),
            format_mb(self.payload),
            format_mb(self.other),
        )
    }
}

/// Storage size report: overall totals plus per-shard breakdown.
/// Shards are detected by their position in the tree
/// (`storage/collections/<name>/<shard_id>/...`).
#[derive(Default, Debug)]
pub struct StorageReport {
    pub total: StorageBreakdown,
    pub per_shard: std::collections::BTreeMap<String, StorageBreakdown>,
}

pub async fn storage_report(root: &Path) -> StorageReport {
    let mut report = StorageReport::default();
    // Stack entries: (dir, inherited category, inherited shard id)
    let mut stack: Vec<(PathBuf, StorageCategory, Option<String>)> =
        vec![(root.to_path_buf(), StorageCategory::Other, None)];
    while let Some((dir, category, shard)) = stack.pop() {
        let Ok(mut entries) = fs::read_dir(&dir).await else {
            continue;
        };
        while let Ok(Some(entry)) = entries.next_entry().await {
            let name = entry.file_name().to_string_lossy().into_owned();
            let child_path = entry.path();
            let Ok(ft) = entry.file_type().await else {
                continue;
            };
            if ft.is_dir() {
                let next_category = classify(&name, category);
                let next_shard = if shard.is_some() {
                    shard.clone()
                } else if is_shard_dir(&child_path) {
                    Some(name.clone())
                } else {
                    None
                };
                stack.push((child_path, next_category, next_shard));
            } else if let Ok(md) = entry.metadata().await {
                let len = md.len();
                report.total.add(category, len);
                if let Some(sid) = &shard {
                    report
                        .per_shard
                        .entry(sid.clone())
                        .or_default()
                        .add(category, len);
                }
            }
        }
    }
    report
}

fn classify(dir_name: &str, inherited: StorageCategory) -> StorageCategory {
    // Once we're inside a categorized subtree, stay in it.
    if inherited != StorageCategory::Other {
        return inherited;
    }
    if dir_name == "payload_index" || dir_name == "payload_storage" {
        return StorageCategory::Payload;
    }
    let Some(vector_name) = dir_name.strip_prefix("vector_storage-") else {
        return StorageCategory::Other;
    };
    if vector_name.starts_with("sparse-") {
        return StorageCategory::Sparse;
    }
    // Detect quantized variants by their name tokens. The crasher config
    // uses `-bq-`, `-pq-`, `-sq-`, `-tq-` as the quantization tag, and
    // `-hnsw-inline-` which applies BQ under the hood.
    let quantized = ["-bq-", "-pq-", "-sq-", "-tq-", "-hnsw-inline-"]
        .iter()
        .any(|tag| vector_name.contains(tag));
    match (vector_name.starts_with("multi-dense-"), quantized) {
        (true, true) => StorageCategory::MultiDenseQuant,
        (true, false) => StorageCategory::MultiDense,
        (false, true) => StorageCategory::DenseQuant,
        (false, false) => StorageCategory::Dense,
    }
}

/// A directory is a shard dir if its grandparent is named `collections`,
/// i.e. the path looks like `.../collections/<collection_name>/<shard_id>`.
fn is_shard_dir(path: &Path) -> bool {
    path.parent()
        .and_then(|p| p.parent())
        .and_then(|pp| pp.file_name())
        .map(|n| n == "collections")
        .unwrap_or(false)
}

/// Free bytes on the filesystem hosting `path`, via `statvfs`.
pub fn fs_free_bytes(path: &Path) -> Option<u64> {
    nix::sys::statvfs::statvfs(path)
        .ok()
        .map(|s| s.blocks_available() * s.block_size())
}

pub fn format_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / 1_048_576.0)
}

pub fn copy_dir(
    src: impl Into<PathBuf>,
    dst: impl Into<PathBuf>,
) -> BoxFuture<'static, anyhow::Result<()>> {
    copy_dir_impl(src.into(), dst.into()).boxed()
}

async fn copy_dir_impl(src: PathBuf, dst: PathBuf) -> anyhow::Result<()> {
    let read_dir = fs::read_dir(&src)
        .await
        .with_context(|| format!("failed to read directory {}", src.display()))?;

    let dst_exists = fs::try_exists(&dst)
        .await
        .with_context(|| format!("failed to query if {} directory exists", dst.display()))?;

    if dst_exists {
        return Err(anyhow::format_err!(
            "{} directory already exists",
            dst.display()
        ));
    }

    fs::create_dir_all(&dst)
        .await
        .with_context(|| format!("failed to create directory {}", dst.display()))?;

    let mut entries = tokio_stream::wrappers::ReadDirStream::new(read_dir).map_err(|err| {
        anyhow::Error::new(err).context(format!(
            "failed to read next entry in {} directory",
            src.display(),
        ))
    });

    while let Some(entry) = entries.try_next().await? {
        let entry_type = entry
            .file_type()
            .await
            .with_context(|| format!("failed to read {} entry type", entry.path().display()))?;

        let dst = dst.join(entry.file_name());

        if entry_type.is_dir() {
            copy_dir(entry.path(), dst).await?;
        } else {
            let entry_path = entry.path();

            // qdrant's storage holds large mmap files that are mostly holes. A plain
            // fs::copy (copy_file_range) can materialize those holes as real zero
            // blocks, doubling real disk usage and filling the CI runner. Copy with
            // hole detection so the backup stays as sparse as the source.
            let src = entry_path.clone();
            let out = dst.clone();
            tokio::task::spawn_blocking(move || copy_file_sparse(&src, &out))
                .await
                .with_context(|| format!("sparse-copy task for {} panicked", entry_path.display()))?
                .with_context(|| {
                    format!(
                        "failed to sparse-copy {} file to {}",
                        entry_path.display(),
                        dst.display()
                    )
                })?;
        }
    }

    Ok(())
}

/// Copy a single file while preserving sparseness: runs of zero bytes are left as
/// holes in the destination instead of being written out. Mirrors the behaviour of
/// `cp --sparse=always` and is filesystem-agnostic (it detects zeros rather than
/// relying on the source reporting its holes).
fn copy_file_sparse(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::io::{Read as _, Seek as _, SeekFrom, Write as _};

    // Block granularity for hole detection; matches a typical filesystem page run.
    const BLOCK: usize = 64 * 1024;

    let mut reader = std::fs::File::open(src)?;
    let mut writer = std::fs::File::create(dst)?;

    let mut buf = vec![0u8; BLOCK];
    loop {
        // Fill a full block (or until EOF); File::read may return short reads.
        let mut filled = 0;
        while filled < buf.len() {
            match reader.read(&mut buf[filled..])? {
                0 => break,
                n => filled += n,
            }
        }
        if filled == 0 {
            break;
        }

        let chunk = &buf[..filled];
        if chunk.iter().all(|&b| b == 0) {
            // Leave a hole: just advance the write position. The region only
            // becomes part of the file once a later write or set_len extends it.
            writer.seek(SeekFrom::Current(filled as i64))?;
        } else {
            writer.write_all(chunk)?;
        }
    }

    // Pin the exact length so a trailing hole (or an all-zero file) is preserved.
    let meta = reader.metadata()?;
    writer.set_len(meta.len())?;
    writer.set_permissions(meta.permissions())?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_directories_are_classified() {
        use StorageCategory::{
            Dense, DenseQuant, MultiDense, MultiDenseQuant, Other, Payload, Sparse,
        };
        for (dir_name, expected) in [
            ("vector_storage-dense-vector-mmap-1", Dense),
            ("vector_storage-dense-vector-bq-1Hb-1", DenseQuant),
            ("vector_storage-dense-vector-hnsw-inline-1", DenseQuant),
            ("vector_storage-multi-dense-vector-uint8-1", MultiDense),
            ("vector_storage-multi-dense-vector-pq-1", MultiDenseQuant),
            ("vector_storage-sparse-vector-IDF-1", Sparse),
            ("payload_index", Payload),
            ("payload_storage", Payload),
            ("wal", Other),
        ] {
            assert_eq!(classify(dir_name, Other), expected, "{dir_name}");
        }
        assert_eq!(classify("wal", Sparse), Sparse);
    }
}
