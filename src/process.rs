use crate::args::Args;
use crate::client::wait_server_ready;
use crate::crasher_error::CrasherError;
use crate::util;
use anyhow::Context as _;
use qdrant_client::Qdrant;
use rand::{Rng, RngExt};
use std::io;
use std::path::PathBuf;
use std::process::ExitStatus;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::fs;
use tokio::process::{Child, Command};
use tokio::time::sleep;

pub fn start_process(
    working_dir_path: &str,
    exec_path: &str,
    kill_on_drop: bool, // kill child process if parent is dropped
    cpu_quota: Option<u32>,
    async_io: bool,
    serverless_compatible: bool,
) -> io::Result<Child> {
    let mut cmd = if let Some(cpu_quota) = cpu_quota {
        let mut c = Command::new("systemd-run");
        c.arg("--user")
            .arg("--scope")
            .arg("-p")
            .arg(format!("CPUQuota={cpu_quota}%"))
            .arg("--")
            .arg(exec_path);
        c
    } else {
        Command::new(exec_path)
    };

    if async_io {
        cmd.env("QDRANT__STORAGE__PERFORMANCE__ASYNC_SCORER", "true");
    }

    if serverless_compatible {
        cmd.env("QDRANT__FEATURE_FLAGS__SERVERLESS_COMPATIBLE", "true");
    }

    cmd.current_dir(working_dir_path)
        .env("QDRANT__CLUSTER__ENABLED", "true")
        .arg("--uri")
        .arg("http://127.0.0.1:6335")
        //.env("QDRANT__SERVICE__HARDWARE_REPORTING", "true")
        //.env("QDRANT__STORAGE__COLLECTION_STRICT_MODE", "true")
        //.env("QDRANT__FEATURE_FLAGS__ALL", "true")
        //.env("QDRANT__LOG_LEVEL", "TRACE,raft::raft=info,actix_http=info,tonic=info,want=info,mio=info")
        //.stdout(std::process::Stdio::piped())
        //.stderr(std::process::Stdio::piped())
        .kill_on_drop(kill_on_drop)
        .spawn()
}

pub struct ProcessManager {
    pub working_dir: String,
    pub binary_path: String,
    pub backup_dir: Option<String>,
    pub child_process: Child,
    pub kill_on_drop: bool,
    pub cpu_quota: Option<u32>,
    pub async_io: bool,
    pub serverless_compatible: bool,
}

impl ProcessManager {
    pub fn from_args(args: &Args) -> io::Result<Self> {
        let mut manager = Self::new(
            &args.working_dir,
            &args.exec_path,
            args.shutdown_on_error,
            args.cpu_quota,
            args.async_io,
            args.serverless_compatible,
        )?;

        if let Some(storage_backup) = &args.storage_backup {
            manager = manager.with_backup_dirs(storage_backup);
        }

        Ok(manager)
    }

    pub fn new(
        working_dir: &str,
        binary_path: &str,
        kill_on_drop: bool,
        cpu_quota: Option<u32>,
        async_io: bool,
        serverless_compatible: bool,
    ) -> io::Result<Self> {
        let child = start_process(
            working_dir,
            binary_path,
            kill_on_drop,
            cpu_quota,
            async_io,
            serverless_compatible,
        )?;

        Ok(Self {
            working_dir: working_dir.to_string(),
            binary_path: binary_path.to_string(),
            backup_dir: None,
            child_process: child,
            kill_on_drop,
            cpu_quota,
            async_io,
            serverless_compatible,
        })
    }

    pub fn with_backup_dirs(mut self, backup_dir: impl Into<String>) -> Self {
        self.backup_dir = Some(backup_dir.into());
        self
    }

    // Doc says: This is equivalent to sending a SIGKILL on unix platforms.
    pub async fn kill_process(&mut self) {
        self.child_process.kill().await.unwrap();
    }

    pub async fn backup_storage_dir(&self) -> anyhow::Result<()> {
        let Some(backup_dir) = &self.backup_dir else {
            return Ok(());
        };

        let backup_exists = fs::try_exists(backup_dir).await.with_context(|| {
            format!("failed to query if backup storage dir {backup_dir} exists")
        })?;

        let backup_dir = PathBuf::from(backup_dir);
        let backup_dir_path = backup_dir.as_path();

        let source_storage_dir = PathBuf::from(&self.working_dir).join("storage");

        if backup_exists {
            fs::remove_dir_all(backup_dir_path).await.with_context(|| {
                format!("failed to remove backup storage dir {backup_dir_path:?}")
            })?;
        }

        util::copy_dir(&source_storage_dir, backup_dir_path).await?;

        Ok(())
    }

    /// Wait for Qdrant to be ready, failing right away if the process exits in the meantime.
    pub async fn wait_ready(
        &mut self,
        client: &Qdrant,
        stopped: Arc<AtomicBool>,
        wait_for_replicas: bool,
    ) -> Result<(), CrasherError> {
        tokio::select! {
            ready = wait_server_ready(client, stopped.clone(), wait_for_replicas) => ready.map(|_| ()),
            status = self.child_process.wait() => {
                Err(unexpected_exit(&stopped, status.context("failed to wait for qdrant")?))
            }
        }
    }

    /// Fail if Qdrant exited without being killed by the crasher (panic, segfault, OOM kill, ...).
    ///
    /// Must be called before every deliberate kill, as restarting would hide the unexpected exit.
    async fn check_still_running(&mut self, stopped: &AtomicBool) -> Result<(), CrasherError> {
        let status = self
            .child_process
            .try_wait()
            .context("failed to query qdrant process status")?;
        let Some(status) = status else {
            return Ok(());
        };
        let error = unexpected_exit(stopped, status);
        if matches!(error, CrasherError::Invariant(_)) {
            // The existing backup predates this process, replace it with the state at time of death
            if let Err(err) = self.backup_storage_dir().await {
                log::error!("Failed to backup storage after unexpected exit: {err:?}");
            }
        }
        Err(error)
    }

    /// Randomly kill and restart Qdrant until stopped.
    ///
    /// Returns an error if Qdrant exits on its own or does not recover from a restart.
    pub async fn chaos(
        &mut self,
        stopped: Arc<AtomicBool>,
        crash_lock: Arc<tokio::sync::Mutex<()>>,
        client: &Qdrant,
        crash_probability: f64,
        sleep_duration_between_crash_sec: u32,
        rng: &mut impl Rng,
    ) -> Result<(), CrasherError> {
        loop {
            if stopped.load(Ordering::Relaxed) {
                return Ok(());
            }
            self.check_still_running(&stopped).await?;
            if rng.random_bool(crash_probability) {
                let Ok(_crash_lock_guard) = crash_lock.try_lock() else {
                    // give up draw if crashing is not allowed
                    continue;
                };

                // Capture storage footprint before the restart event.
                // Runs on every restart (with or without --storage-backup) so we
                // get a growth trace even on successful runs. Per-family and
                // per-shard breakdowns help spot which vector type or shard is
                // driving any blow-up.
                let source = PathBuf::from(&self.working_dir).join("storage");
                let report = util::storage_report(&source).await;
                let fs_free = util::fs_free_bytes(&source).unwrap_or(0);
                let bd = &report.total;
                log::info!("** Restarting qdrant **");
                log::info!(
                    "storage={} (dense={} dense_q={} multi={} multi_q={} sparse={} payload={} other={}) fs_free={}",
                    util::format_mb(bd.total),
                    util::format_mb(bd.dense),
                    util::format_mb(bd.dense_quant),
                    util::format_mb(bd.multi_dense),
                    util::format_mb(bd.multi_dense_quant),
                    util::format_mb(bd.sparse),
                    util::format_mb(bd.payload),
                    util::format_mb(bd.other),
                    util::format_mb(fs_free),
                );
                for (shard_id, sbd) in &report.per_shard {
                    log::info!(
                        "  shard {shard_id}: {} (dense={} dense_q={} multi={} multi_q={} sparse={} payload={} other={})",
                        util::format_mb(sbd.total),
                        util::format_mb(sbd.dense),
                        util::format_mb(sbd.dense_quant),
                        util::format_mb(sbd.multi_dense),
                        util::format_mb(sbd.multi_dense_quant),
                        util::format_mb(sbd.sparse),
                        util::format_mb(sbd.payload),
                        util::format_mb(sbd.other),
                    );
                }
                // Collecting the storage report takes a while, check again right before the kill
                self.check_still_running(&stopped).await?;
                self.kill_process().await;

                self.backup_storage_dir().await.unwrap();

                self.child_process = start_process(
                    &self.working_dir,
                    &self.binary_path,
                    self.kill_on_drop,
                    self.cpu_quota,
                    self.async_io,
                    self.serverless_compatible,
                )
                .unwrap();

                if let Err(err) = self.wait_ready(client, stopped.clone(), true).await {
                    // The caller exits the crasher on error, and std::process::exit() bypasses Drop.
                    // Kill the qdrant child explicitly, otherwise it is orphaned and keeps
                    // holding the inherited stdout/stderr pipe open (hangs the CI runner).
                    let _ = self.child_process.kill().await;
                    return Err(err);
                }

                log::info!("Qdrant is ready!");
            }
            // wait a bit before next chaos
            sleep(Duration::from_secs(u64::from(
                sleep_duration_between_crash_sec,
            )))
            .await;
        }
    }
}

/// Classify the exit of a Qdrant process that the crasher did not kill.
///
/// Ctrl-C reaches the whole foreground process group, so Qdrant exiting while the crasher is
/// stopping is expected.
fn unexpected_exit(stopped: &AtomicBool, status: ExitStatus) -> CrasherError {
    if stopped.load(Ordering::Relaxed) {
        CrasherError::Cancelled
    } else {
        CrasherError::Invariant(format!("Qdrant exited on its own ({status})"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::SmallRng};

    /// Manager for a shell command standing in for Qdrant.
    fn manager(script: &str) -> ProcessManager {
        let child_process = Command::new("sh")
            .args(["-c", script])
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        ProcessManager {
            working_dir: String::new(),
            binary_path: String::new(),
            backup_dir: None,
            child_process,
            kill_on_drop: true,
            cpu_quota: None,
            async_io: false,
            serverless_compatible: false,
        }
    }

    /// Client for a port nothing listens on.
    fn unreachable_client() -> Qdrant {
        Qdrant::from_url("http://127.0.0.1:1")
            .skip_compatibility_check()
            .build()
            .unwrap()
    }

    async fn run_chaos(manager: &mut ProcessManager, stopped: bool) -> Result<(), CrasherError> {
        manager
            .chaos(
                Arc::new(AtomicBool::new(stopped)),
                Arc::default(),
                &unreachable_client(),
                0.0,
                0,
                &mut SmallRng::seed_from_u64(0),
            )
            .await
    }

    #[tokio::test]
    async fn chaos_reports_unexpected_exit() {
        let mut manager = manager("kill -SEGV $$");
        let Err(CrasherError::Invariant(msg)) = run_chaos(&mut manager, false).await else {
            panic!("unexpected exit not reported");
        };
        assert!(msg.contains("signal: 11"), "{msg}");
    }

    #[tokio::test]
    async fn chaos_ignores_exit_when_stopped() {
        let mut manager = manager("exit 0");
        manager.child_process.wait().await.unwrap();
        assert!(run_chaos(&mut manager, true).await.is_ok());
    }

    #[tokio::test]
    async fn wait_ready_fails_fast_when_process_exits() {
        let mut manager = manager("exit 3");
        let stopped = Arc::new(AtomicBool::new(false));
        let result = manager
            .wait_ready(&unreachable_client(), stopped, false)
            .await;
        let Err(CrasherError::Invariant(msg)) = result else {
            panic!("unexpected exit not reported");
        };
        assert!(msg.contains("exit status: 3"), "{msg}");
    }
}
