use crate::args::Args;
use crate::client::wait_server_ready;
use crate::crasher_error::CrasherError;
use crate::util;
use anyhow::Context as _;
use qdrant_client::Qdrant;
use rand::{Rng, RngExt};
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::fs;
use tokio::process::{Child, Command};
use tokio::time::sleep;

/// Everything needed to (re)start the Qdrant process
struct LaunchConfig {
    working_dir: String,
    /// Relative to `working_dir`
    exec_path: String,
    /// Kill the child process when its handle is dropped
    kill_on_drop: bool,
    cpu_quota: Option<u32>,
    async_io: bool,
    serverless_compatible: bool,
}

impl LaunchConfig {
    fn from_args(args: &Args) -> Self {
        Self {
            working_dir: args.working_dir.clone(),
            exec_path: args.exec_path.clone(),
            kill_on_drop: args.shutdown_on_error,
            cpu_quota: args.cpu_quota,
            async_io: args.async_io,
            serverless_compatible: args.serverless_compatible,
        }
    }

    fn spawn(&self) -> io::Result<Child> {
        let mut cmd = if let Some(cpu_quota) = self.cpu_quota {
            let mut c = Command::new("systemd-run");
            c.arg("--user")
                .arg("--scope")
                .arg("-p")
                .arg(format!("CPUQuota={cpu_quota}%"))
                .arg("--")
                .arg(&self.exec_path);
            c
        } else {
            Command::new(&self.exec_path)
        };

        if self.async_io {
            cmd.env("QDRANT__STORAGE__PERFORMANCE__ASYNC_SCORER", "true");
        }

        if self.serverless_compatible {
            cmd.env("QDRANT__FEATURE_FLAGS__SERVERLESS_COMPATIBLE", "true");
        }

        cmd.current_dir(&self.working_dir)
            .env("QDRANT__CLUSTER__ENABLED", "true")
            .arg("--uri")
            .arg("http://127.0.0.1:6335")
            //.env("QDRANT__SERVICE__HARDWARE_REPORTING", "true")
            //.env("QDRANT__STORAGE__COLLECTION_STRICT_MODE", "true")
            //.env("QDRANT__FEATURE_FLAGS__ALL", "true")
            //.env("QDRANT__LOG_LEVEL", "TRACE,raft::raft=info,actix_http=info,tonic=info,want=info,mio=info")
            //.stdout(std::process::Stdio::piped())
            //.stderr(std::process::Stdio::piped())
            .kill_on_drop(self.kill_on_drop)
            .spawn()
    }
}

/// How to crash Qdrant
pub struct ChaosConfig {
    /// Collection that must be fully recovered after each restart
    pub collection_name: String,
    /// Probability to crash at each iteration
    pub crash_probability: f64,
    pub sleep_between_crashes: Duration,
}

pub struct ProcessManager {
    launch_config: LaunchConfig,
    backup_dir: Option<String>,
    pub child_process: Child,
}

impl ProcessManager {
    /// Start Qdrant
    pub fn from_args(args: &Args) -> io::Result<Self> {
        let launch_config = LaunchConfig::from_args(args);
        let child_process = launch_config.spawn()?;
        Ok(Self {
            launch_config,
            backup_dir: args.storage_backup.clone(),
            child_process,
        })
    }

    fn storage_dir(&self) -> PathBuf {
        Path::new(&self.launch_config.working_dir).join("storage")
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

        if backup_exists {
            fs::remove_dir_all(backup_dir_path).await.with_context(|| {
                format!("failed to remove backup storage dir {backup_dir_path:?}")
            })?;
        }

        util::copy_dir(self.storage_dir(), backup_dir_path).await?;

        Ok(())
    }

    /// Wait for Qdrant to be ready, failing right away if the process exits in the meantime.
    pub async fn wait_ready(
        &mut self,
        client: &Qdrant,
        stopped: Arc<AtomicBool>,
        replicas_of: Option<&str>,
    ) -> Result<(), CrasherError> {
        tokio::select! {
            ready = wait_server_ready(client, stopped.clone(), replicas_of) => ready,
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
        config: &ChaosConfig,
        rng: &mut impl Rng,
    ) -> Result<(), CrasherError> {
        loop {
            if stopped.load(Ordering::Relaxed) {
                return Ok(());
            }
            self.check_still_running(&stopped).await?;
            if rng.random_bool(config.crash_probability) {
                let Ok(_crash_lock_guard) = crash_lock.try_lock() else {
                    // give up draw if crashing is not allowed
                    continue;
                };

                // Capture storage footprint before the restart event.
                // Runs on every restart (with or without --storage-backup) so we
                // get a growth trace even on successful runs. Per-family and
                // per-shard breakdowns help spot which vector type or shard is
                // driving any blow-up.
                let source = self.storage_dir();
                let report = util::storage_report(&source).await;
                let fs_free = util::fs_free_bytes(&source).unwrap_or(0);
                log::info!("** Restarting qdrant **");
                log::info!(
                    "storage={} fs_free={}",
                    report.total,
                    util::format_mb(fs_free),
                );
                for (shard_id, breakdown) in &report.per_shard {
                    log::info!("  shard {shard_id}: {breakdown}");
                }
                // Collecting the storage report takes a while, check again right before the kill
                self.check_still_running(&stopped).await?;
                self.kill_process().await;

                self.backup_storage_dir().await.unwrap();

                self.child_process = self.launch_config.spawn().unwrap();

                let replicas_of = Some(config.collection_name.as_str());
                if let Err(err) = self.wait_ready(client, stopped.clone(), replicas_of).await {
                    // The caller exits the crasher on error, and std::process::exit() bypasses Drop.
                    // Kill the qdrant child explicitly, otherwise it is orphaned and keeps
                    // holding the inherited stdout/stderr pipe open (hangs the CI runner).
                    let _ = self.child_process.kill().await;
                    return Err(err);
                }

                log::info!("Qdrant is ready!");
            }
            // wait a bit before next chaos
            sleep(config.sleep_between_crashes).await;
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
            launch_config: LaunchConfig {
                working_dir: String::new(),
                exec_path: String::new(),
                kill_on_drop: true,
                cpu_quota: None,
                async_io: false,
                serverless_compatible: false,
            },
            backup_dir: None,
            child_process,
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
                &ChaosConfig {
                    collection_name: "test".to_string(),
                    crash_probability: 0.0,
                    sleep_between_crashes: Duration::ZERO,
                },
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
            .wait_ready(&unreachable_client(), stopped, None)
            .await;
        let Err(CrasherError::Invariant(msg)) = result else {
            panic!("unexpected exit not reported");
        };
        assert!(msg.contains("exit status: 3"), "{msg}");
    }
}
