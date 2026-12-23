use crate::crasher_error::CrasherError;
use qdrant_client::Qdrant;
use qdrant_client::qdrant::{
    CreateSnapshotResponse, DeleteSnapshotRequestBuilder, DeleteSnapshotResponse,
    SnapshotDescription,
};
use serde_json::json;

/// Trigger collection snapshot
pub async fn create_collection_snapshot(
    client: &Qdrant,
    collection_name: &str,
) -> Result<CreateSnapshotResponse, CrasherError> {
    let collection_snapshot_info = client.create_snapshot(collection_name).await?;
    Ok(collection_snapshot_info)
}

/// Delete collection snapshot
pub async fn delete_collection_snapshot(
    client: &Qdrant,
    collection_name: &str,
    snapshot_name: &str,
) -> Result<DeleteSnapshotResponse, CrasherError> {
    let collection_snapshot_info = client
        .delete_snapshot(DeleteSnapshotRequestBuilder::new(
            collection_name,
            snapshot_name,
        ))
        .await?;
    Ok(collection_snapshot_info)
}

/// List collection snapshots
pub async fn list_collection_snapshots(
    client: &Qdrant,
    collection_name: &str,
) -> Result<Vec<SnapshotDescription>, CrasherError> {
    let snapshots = client.list_snapshots(collection_name).await?;
    Ok(snapshots.snapshot_descriptions)
}

/// Restore local collection snapshot
pub async fn restore_collection_snapshot(
    collection_name: &str,
    snapshot_name: &str,
    checksum: &str,
    client: &reqwest::Client,
    http_port: u32,
) -> Result<(), CrasherError> {
    let url =
        format!("http://localhost:{http_port}/collections/{collection_name}/snapshots/recover");

    // setup snapshot location
    let body = json!({
        "location": format!(
            "http://localhost:{http_port}/collections/{collection_name}/snapshots/{snapshot_name}"
        ),
        "priority": "snapshot",
        "checksum": checksum
    });

    let response = client.put(&url).json(&body).send().await?;
    let status = response.status();
    if !status.is_success() {
        let response_text = response.text().await?;
        return Err(CrasherError::Invariant(format!(
            "Invalid snapshot restore - status:{status} '{response_text}'"
        )));
    }
    Ok(())
}
