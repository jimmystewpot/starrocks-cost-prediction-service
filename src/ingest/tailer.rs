use crate::ingest::parser::parse_features_log_line;
use crate::storage::sqlite::SqliteStore;
use crate::types::TelemetrySample;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const MAX_LINES_PER_POLL: usize = 5_000;
pub const MAX_LINE_BYTES: usize = 1024 * 1024;

pub trait CheckpointStore {
    fn get_checkpoint(&self, file_path: &str) -> std::io::Result<Option<(u64, u64)>>;
    fn set_checkpoint(&self, file_path: &str, inode: u64, byte_offset: u64) -> std::io::Result<()>;
}

#[derive(Debug, Serialize, Deserialize)]
struct FileCheckpointPayload {
    file_path: String,
    inode: u64,
    byte_offset: u64,
}

#[derive(Clone, Debug)]
pub struct FileCheckpointStore {
    path: PathBuf,
}

impl FileCheckpointStore {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }
}

impl CheckpointStore for FileCheckpointStore {
    fn get_checkpoint(&self, file_path: &str) -> std::io::Result<Option<(u64, u64)>> {
        if !self.path.exists() {
            return Ok(None);
        }
        let raw = match std::fs::read(&self.path) {
            Ok(b) => b,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err),
        };
        match serde_json::from_slice::<FileCheckpointPayload>(&raw) {
            Ok(parsed) if parsed.file_path == file_path => {
                Ok(Some((parsed.inode, parsed.byte_offset)))
            }
            Ok(_) => Ok(None),
            Err(err) => {
                tracing::warn!(
                    path = %self.path.display(),
                    error = %err,
                    "ignoring corrupt checkpoint file; resetting tailer offset to 0"
                );
                Ok(None)
            }
        }
    }

    fn set_checkpoint(&self, file_path: &str, inode: u64, byte_offset: u64) -> std::io::Result<()> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let payload = FileCheckpointPayload {
            file_path: file_path.to_string(),
            inode,
            byte_offset,
        };
        let encoded = serde_json::to_vec(&payload).map_err(std::io::Error::other)?;
        let tmp_path = self.path.with_extension("json.tmp");
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&encoded)?;
            file.sync_all()?;
        }
        std::fs::rename(&tmp_path, &self.path)?;
        Ok(())
    }
}

#[derive(Debug)]
pub struct TailBatch {
    pub samples: Vec<TelemetrySample>,
    pub inode: u64,
    pub new_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawTailBatch {
    pub payload: String,
    pub line_count: usize,
    pub has_more: bool,
    pub inode: u64,
    pub new_offset: u64,
}

pub struct FileTailer;

impl FileTailer {
    pub fn poll_once(
        log_path: &Path,
        store: &SqliteStore,
    ) -> Result<Vec<TelemetrySample>, std::io::Error> {
        Self::poll_once_with_limit(log_path, store, MAX_LINES_PER_POLL)
    }

    pub fn poll_once_with_limit(
        log_path: &Path,
        store: &SqliteStore,
        max_lines: usize,
    ) -> Result<Vec<TelemetrySample>, std::io::Error> {
        let Some(batch) = Self::read_batch_with_limit(log_path, store, max_lines)? else {
            return Ok(Vec::new());
        };
        Self::commit_batch(log_path, store, &batch)?;
        Ok(batch.samples)
    }

    pub fn read_batch_with_limit(
        log_path: &Path,
        store: &SqliteStore,
        max_lines: usize,
    ) -> Result<Option<TailBatch>, std::io::Error> {
        Self::read_batch_with_limits(log_path, store, max_lines, MAX_LINE_BYTES)
    }

    pub fn read_batch_with_limits(
        log_path: &Path,
        store: &SqliteStore,
        max_lines: usize,
        max_line_bytes: usize,
    ) -> Result<Option<TailBatch>, std::io::Error> {
        let mut file = File::open(log_path)?;
        let meta = file.metadata()?;
        let current_inode = file_inode(&meta);
        let file_len = meta.len();

        let path_key = log_path.to_string_lossy();
        let saved = store
            .get_file_checkpoint(&path_key)
            .map_err(std::io::Error::other)?;

        let mut offset = match saved {
            Some((saved_inode, saved_offset))
                if saved_inode == current_inode && file_len >= saved_offset =>
            {
                saved_offset
            }
            _ => 0,
        };

        if file_len == offset {
            if saved != Some((current_inode, offset)) {
                store
                    .set_file_checkpoint(&path_key, current_inode, offset)
                    .map_err(std::io::Error::other)?;
            }
            return Ok(None);
        }

        file.seek(SeekFrom::Start(offset))?;
        let mut reader = BufReader::new(file);
        let mut line_buf = Vec::new();
        let mut samples = Vec::new();
        let line_limit = max_lines.max(1);
        let byte_limit = max_line_bytes.max(64);
        let mut lines_processed = 0usize;

        while lines_processed < line_limit {
            line_buf.clear();
            let bytes_read = (&mut reader)
                .take((byte_limit + 1) as u64)
                .read_until(b'\n', &mut line_buf)?;
            if bytes_read == 0 {
                break;
            }
            if bytes_read > byte_limit && !line_buf.ends_with(b"\n") {
                let mut discard = Vec::new();
                let mut skipped = bytes_read as u64;
                let mut hit_newline = false;
                loop {
                    discard.clear();
                    let n = (&mut reader).take(65_536).read_until(b'\n', &mut discard)?;
                    if n == 0 {
                        break;
                    }
                    skipped += n as u64;
                    if discard.ends_with(b"\n") {
                        hit_newline = true;
                        break;
                    }
                }
                if !hit_newline {
                    break;
                }
                offset += skipped;
                lines_processed += 1;
                tracing::warn!(
                    path = %path_key,
                    skipped_bytes = skipped,
                    "skipping oversized features log line"
                );
                continue;
            }
            if !line_buf.ends_with(b"\n") {
                // Partial trailing line; do not advance checkpoint until newline arrives.
                break;
            }

            offset += bytes_read as u64;
            lines_processed += 1;
            let line_str = String::from_utf8_lossy(&line_buf);
            match parse_features_log_line(&line_str) {
                Ok(Some(sample)) => samples.push(sample),
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!(
                        path = %path_key,
                        error = %err,
                        "skipping malformed features log line"
                    );
                }
            }
        }

        Ok(Some(TailBatch {
            samples,
            inode: current_inode,
            new_offset: offset,
        }))
    }

    pub fn commit_batch(
        log_path: &Path,
        store: &SqliteStore,
        batch: &TailBatch,
    ) -> Result<(), std::io::Error> {
        let path_key = log_path.to_string_lossy();
        store
            .set_file_checkpoint(&path_key, batch.inode, batch.new_offset)
            .map_err(std::io::Error::other)
    }

    pub fn read_raw_lines_batch<C: CheckpointStore>(
        log_path: &Path,
        store: &C,
        max_lines: usize,
        max_batch_bytes: usize,
        max_line_bytes: usize,
    ) -> Result<Option<RawTailBatch>, std::io::Error> {
        let mut file = File::open(log_path)?;
        let meta = file.metadata()?;
        let current_inode = file_inode(&meta);
        let file_len = meta.len();

        let path_key = log_path.to_string_lossy();
        let saved = store.get_checkpoint(&path_key)?;

        let start_offset = match saved {
            Some((saved_inode, saved_offset))
                if saved_inode == current_inode && file_len >= saved_offset =>
            {
                saved_offset
            }
            _ => 0,
        };

        if file_len == start_offset {
            if saved != Some((current_inode, start_offset)) {
                store.set_checkpoint(&path_key, current_inode, start_offset)?;
            }
            return Ok(None);
        }

        Self::read_raw_lines_from_open_file(
            &mut file,
            current_inode,
            start_offset,
            &path_key,
            max_lines,
            max_batch_bytes,
            max_line_bytes,
        )
    }

    pub fn read_raw_lines_from_open_file(
        file: &mut File,
        current_inode: u64,
        start_offset: u64,
        path_key: &str,
        max_lines: usize,
        max_batch_bytes: usize,
        max_line_bytes: usize,
    ) -> Result<Option<RawTailBatch>, std::io::Error> {
        let file_len = file.metadata()?.len();
        if file_len <= start_offset {
            return Ok(None);
        }
        let mut offset = start_offset;
        file.seek(SeekFrom::Start(offset))?;
        let mut reader = BufReader::new(file);
        let mut line_buf = Vec::new();
        let mut payload = String::new();
        let line_limit = max_lines.max(1);
        let batch_byte_limit = max_batch_bytes.max(64);
        let byte_limit = max_line_bytes.max(64);
        let mut line_count = 0usize;
        let mut deferred_for_bytes = false;

        while line_count < line_limit {
            line_buf.clear();
            let bytes_read = (&mut reader)
                .take((byte_limit + 1) as u64)
                .read_until(b'\n', &mut line_buf)?;
            if bytes_read == 0 {
                break;
            }
            if bytes_read > byte_limit && !line_buf.ends_with(b"\n") {
                let mut discard = Vec::new();
                let mut skipped = bytes_read as u64;
                let mut hit_newline = false;
                loop {
                    discard.clear();
                    let n = (&mut reader).take(65_536).read_until(b'\n', &mut discard)?;
                    if n == 0 {
                        break;
                    }
                    skipped += n as u64;
                    if discard.ends_with(b"\n") {
                        hit_newline = true;
                        break;
                    }
                }
                if !hit_newline {
                    break;
                }
                offset += skipped;
                tracing::warn!(
                    path = %path_key,
                    skipped_bytes = skipped,
                    "skipping oversized features log line"
                );
                continue;
            }
            if !line_buf.ends_with(b"\n") {
                // Partial trailing line; do not advance checkpoint until newline arrives.
                break;
            }

            let line_str = String::from_utf8_lossy(&line_buf);
            if line_count > 0 && payload.len() + line_str.len() > batch_byte_limit {
                // Defer this line to the next batch without advancing offset past it.
                deferred_for_bytes = true;
                break;
            }

            offset += bytes_read as u64;
            if !line_str.trim().is_empty() {
                payload.push_str(&line_str);
                line_count += 1;
            }
        }

        if offset == start_offset {
            return Ok(None);
        }

        let has_more = (deferred_for_bytes || line_count >= line_limit) && offset < file_len;
        Ok(Some(RawTailBatch {
            payload,
            line_count,
            has_more,
            inode: current_inode,
            new_offset: offset,
        }))
    }

    pub fn commit_raw_batch<C: CheckpointStore>(
        log_path: &Path,
        store: &C,
        batch: &RawTailBatch,
    ) -> Result<(), std::io::Error> {
        let path_key = log_path.to_string_lossy();
        store.set_checkpoint(&path_key, batch.inode, batch.new_offset)
    }
}

#[cfg(unix)]
pub(crate) fn file_inode(meta: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    meta.ino()
}

#[cfg(not(unix))]
pub(crate) fn file_inode(_meta: &std::fs::Metadata) -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_file_tailer_checkpoints_offset_and_handles_log_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test.db");
        let log_path = dir.path().join("fe.features.log");
        let store = SqliteStore::open(&db_path, 100).unwrap();

        let line1 = "digest=d1|cpuCostNs=100|memCostBytes=10000000|scanBytes=1000|scanRows=10|returnRows=1|spilledBytes=0|time=10|state=EOF|catalog=c|database=d|tables=[0,0,101]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]\n";
        std::fs::write(&log_path, line1).unwrap();

        let batch1 = FileTailer::poll_once(&log_path, &store).unwrap();
        assert_eq!(batch1.len(), 1);
        assert_eq!(batch1[0].digest, "d1");

        let batch2 = FileTailer::poll_once(&log_path, &store).unwrap();
        assert_eq!(batch2.len(), 0);

        // Append a partial line without trailing newline: checkpoint must NOT advance past it.
        let partial_part1 = "digest=d2|cpuCostNs=200|memCostBytes=20000000|scanBytes=2000|scanRows=20|returnRows=2|spilledBytes=0|time=20|state=EOF";
        {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&log_path)
                .unwrap();
            f.write_all(partial_part1.as_bytes()).unwrap();
        }
        let batch_partial = FileTailer::poll_once(&log_path, &store).unwrap();
        assert_eq!(batch_partial.len(), 0);

        // Complete the partial line with a newline and verify it is ingested.
        let partial_part2 = "|catalog=c|database=d|tables=[0,0,102]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]\n";
        {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&log_path)
                .unwrap();
            f.write_all(partial_part2.as_bytes()).unwrap();
        }
        let batch_completed = FileTailer::poll_once(&log_path, &store).unwrap();
        assert_eq!(batch_completed.len(), 1);
        assert_eq!(batch_completed[0].digest, "d2");

        // Simulate log truncation (shorter file at same path) -> resets offset to 0.
        let truncated_line = "digest=d3|cpuCostNs=300|memCostBytes=30000000|scanBytes=3000|scanRows=30|returnRows=3|spilledBytes=0|time=30|state=EOF|catalog=c|database=d|tables=[0,0,103]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]\n";
        std::fs::write(&log_path, truncated_line).unwrap();
        let batch_truncated = FileTailer::poll_once(&log_path, &store).unwrap();
        assert_eq!(batch_truncated.len(), 1);
        assert_eq!(batch_truncated[0].digest, "d3");
    }

    #[test]
    fn test_file_tailer_respects_max_lines_per_poll() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test_limit.db");
        let log_path = dir.path().join("fe.features.log");
        let store = SqliteStore::open(&db_path, 100).unwrap();

        let mut content = String::new();
        for i in 1..=5 {
            content.push_str(&format!(
                "digest=d{i}|cpuCostNs=100|memCostBytes=10000000|scanBytes=1000|scanRows=10|returnRows=1|spilledBytes=0|time=10|state=EOF|catalog=c|database=d|tables=[0,0,10{i}]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]\n"
            ));
        }
        std::fs::write(&log_path, content).unwrap();

        let poll1 = FileTailer::poll_once_with_limit(&log_path, &store, 2).unwrap();
        assert_eq!(poll1.len(), 2);
        assert_eq!(poll1[0].digest, "d1");
        assert_eq!(poll1[1].digest, "d2");

        let poll2 = FileTailer::poll_once_with_limit(&log_path, &store, 2).unwrap();
        assert_eq!(poll2.len(), 2);
        assert_eq!(poll2[0].digest, "d3");
        assert_eq!(poll2[1].digest, "d4");

        let poll3 = FileTailer::poll_once_with_limit(&log_path, &store, 2).unwrap();
        assert_eq!(poll3.len(), 1);
        assert_eq!(poll3[0].digest, "d5");

        let poll4 = FileTailer::poll_once_with_limit(&log_path, &store, 2).unwrap();
        assert!(poll4.is_empty());
    }

    #[test]
    fn test_file_tailer_skips_oversized_corrupt_line_and_commits_checkpoint_only_on_commit() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("test_oversized.db");
        let log_path = dir.path().join("fe.features.log");
        let store = SqliteStore::open(&db_path, 100).unwrap();

        let line1 = "digest=d1|cpuCostNs=100|memCostBytes=10000000|scanBytes=1000|scanRows=10|returnRows=1|spilledBytes=0|time=10|state=EOF|catalog=c|database=d|tables=[0,0,101]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]\n";
        let oversized = format!("digest=corrupt|{}\n", "X".repeat(2000));
        let line2 = "digest=d2|cpuCostNs=100|memCostBytes=10000000|scanBytes=1000|scanRows=10|returnRows=1|spilledBytes=0|time=10|state=EOF|catalog=c|database=d|tables=[0,0,102]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]\n";

        std::fs::write(&log_path, format!("{line1}{oversized}{line2}")).unwrap();

        let batch = FileTailer::read_batch_with_limits(&log_path, &store, 10, 512)
            .unwrap()
            .expect("should read batch");
        assert_eq!(batch.samples.len(), 2);
        assert_eq!(batch.samples[0].digest, "d1");
        assert_eq!(batch.samples[1].digest, "d2");

        // Checkpoint must NOT be saved before commit_batch is called
        assert!(
            store
                .get_file_checkpoint(&log_path.to_string_lossy())
                .unwrap()
                .is_none()
        );

        FileTailer::commit_batch(&log_path, &store, &batch).unwrap();
        assert_eq!(
            store
                .get_file_checkpoint(&log_path.to_string_lossy())
                .unwrap()
                .unwrap()
                .1,
            batch.new_offset
        );

        // Verify empty file checkpoint initialization, non-finalized line (Ok(None)), malformed line (Err), and oversized line without newline
        let empty_log = dir.path().join("empty.features.log");
        std::fs::write(&empty_log, "").unwrap();
        assert!(
            FileTailer::read_batch_with_limits(&empty_log, &store, 10, 512)
                .unwrap()
                .is_none()
        );

        let running_line = "digest=d_run|cpuCostNs=100|memCostBytes=10000000|scanBytes=1000|scanRows=10|returnRows=1|spilledBytes=0|time=10|state=RUNNING|catalog=c|database=d|tables=[0,0,101]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]\n";
        let malformed_line = "digest=d_bad|state=EOF|memCostBytes=1000|tables=[1]|env=[1]\n";
        let oversized_no_newline = format!("digest=partial|{}", "Y".repeat(1200));
        std::fs::write(
            &empty_log,
            format!("{running_line}{malformed_line}{oversized_no_newline}"),
        )
        .unwrap();
        let batch2 = FileTailer::read_batch_with_limits(&empty_log, &store, 10, 512)
            .unwrap()
            .expect("should read batch with skipped lines");
        assert!(batch2.samples.is_empty());
    }

    #[test]
    fn test_file_checkpoint_store_roundtrip_and_corrupt_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let ckpt_path = dir.path().join("nested").join("checkpoint.json");
        let store = FileCheckpointStore::new(ckpt_path.clone());

        assert_eq!(
            store.get_checkpoint("/var/log/fe.features.log").unwrap(),
            None
        );

        store
            .set_checkpoint("/var/log/fe.features.log", 42, 1024)
            .unwrap();
        assert_eq!(
            store.get_checkpoint("/var/log/fe.features.log").unwrap(),
            Some((42, 1024))
        );
        // Different file_path does not match stored checkpoint
        assert_eq!(store.get_checkpoint("/var/log/other.log").unwrap(), None);

        // Corrupt JSON recovers gracefully to None instead of erroring
        std::fs::write(&ckpt_path, b"{corrupt json").unwrap();
        assert_eq!(
            store.get_checkpoint("/var/log/fe.features.log").unwrap(),
            None
        );
    }

    #[test]
    fn test_read_raw_lines_batch_respects_byte_limit_partial_lines_and_rotation() {
        let dir = tempfile::tempdir().unwrap();
        let ckpt_store = FileCheckpointStore::new(dir.path().join("ckpt.json"));
        let log_path = dir.path().join("fe.features.log");

        let l1 = "digest=r1|memCostBytes=100\n";
        let l2 = "digest=r2|memCostBytes=200\n";
        let l3 = "digest=r3|memCostBytes=300\n";
        let partial = "digest=r4|memCostBytes=400";
        std::fs::write(&log_path, format!("{l1}{l2}{l3}{partial}")).unwrap();

        // Cap batch bytes to fit exactly 2 lines (l1 + l2 = 54 bytes, l3 would be 81 > 60)
        let b1 = FileTailer::read_raw_lines_batch(&log_path, &ckpt_store, 10, 60, 1024)
            .unwrap()
            .expect("first raw batch");
        assert_eq!(b1.line_count, 2);
        assert!(b1.has_more);
        assert_eq!(b1.payload, format!("{l1}{l2}"));
        // Checkpoint not committed yet
        assert_eq!(
            ckpt_store
                .get_checkpoint(&log_path.to_string_lossy())
                .unwrap(),
            None
        );

        FileTailer::commit_raw_batch(&log_path, &ckpt_store, &b1).unwrap();

        // Second batch gets l3 only (partial held back without newline)
        let b2 = FileTailer::read_raw_lines_batch(&log_path, &ckpt_store, 10, 60, 1024)
            .unwrap()
            .expect("second raw batch");
        assert_eq!(b2.line_count, 1);
        assert!(!b2.has_more);
        assert_eq!(b2.payload, l3);
        FileTailer::commit_raw_batch(&log_path, &ckpt_store, &b2).unwrap();

        // Third poll sees only partial line -> returns None (no complete lines)
        let b3 = FileTailer::read_raw_lines_batch(&log_path, &ckpt_store, 10, 60, 1024).unwrap();
        assert!(b3.is_none());

        // Simulate Log4j2 rotation/truncation with shorter content -> resets to offset 0
        let rotated = "digest=rot1|memCostBytes=500\n";
        std::fs::write(&log_path, rotated).unwrap();
        let b4 = FileTailer::read_raw_lines_batch(&log_path, &ckpt_store, 10, 1024, 1024)
            .unwrap()
            .expect("rotated batch");
        assert_eq!(b4.line_count, 1);
        assert_eq!(b4.payload, rotated);
    }
}
