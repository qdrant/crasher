//! Thin wrappers around the Qdrant gRPC and REST clients.

mod indexes;
mod points;
mod snapshots;
mod telemetry;

pub use indexes::{INDEXED_FIELDS, MANDATORY_INDEXED_FIELDS, create_payload_indexes};
pub use points::{
    count_points, delete_points, get_exact_points_count, insert_points_batch, query_batch_points,
    scroll_all_points, set_payload,
};
pub use snapshots::{
    create_collection_snapshot, delete_collection_snapshot, list_collection_snapshots,
    restore_collection_snapshot,
};
pub use telemetry::{dump_segments_diagnostic, get_telemetry};

use crate::args::Args;
use crate::crasher_error::CrasherError;
use crate::crasher_error::CrasherError::Cancelled;
use crate::generators::TestNamedVectors;
use qdrant_client::Qdrant;
use qdrant_client::qdrant::vectors_config::Config::ParamsMap;
use qdrant_client::qdrant::{
    CollectionInfo, CreateCollectionBuilder, CreateVectorNameRequestBuilder,
    DeleteVectorNameRequestBuilder, DenseVectorCreationConfigBuilder, Distance,
    OptimizersConfigDiff, ReplicaState, SparseVectorConfig, VectorParamsMap, VectorsConfig,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::time::sleep;

/// Wait for the server to be healthy and, if `replicas_of` names a collection, for all of its
/// replicas to be active
pub async fn wait_server_ready(
    client: &Qdrant,
    stopped: Arc<AtomicBool>,
    replicas_of: Option<&str>,
) -> Result<(), CrasherError> {
    let start = std::time::Instant::now();

    loop {
        if stopped.load(Ordering::Relaxed) {
            return Err(Cancelled);
        }
        sleep(Duration::from_secs(1)).await;
        let healthcheck = client.health_check().await;
        match healthcheck {
            Ok(_) => break,
            Err(err) => {
                if start.elapsed().as_secs_f64() > 60.0 {
                    return Err(CrasherError::Invariant(
                        "Server did not start in time, health check failing".to_string(),
                    ));
                }
                log::debug!("Healthcheck failed: {err:?}");
            }
        }
    }

    if let Some(collection_name) = replicas_of {
        loop {
            if stopped.load(Ordering::Relaxed) {
                return Err(Cancelled);
            }

            let cluster_info = client.collection_cluster_info(collection_name).await?;

            let all_local_active = cluster_info
                .local_shards
                .iter()
                .all(|shard| shard.state == ReplicaState::Active as i32);
            let all_remote_active = cluster_info
                .remote_shards
                .iter()
                .all(|shard| shard.state == ReplicaState::Active as i32);

            if all_local_active && all_remote_active {
                break;
            }

            // Wait up to 3 minutes for recovery to finish
            if start.elapsed().as_secs_f64() > 180.0 {
                return Err(CrasherError::Invariant(
                    "Server did not start in time, not all replicas are active".to_string(),
                ));
            }

            sleep(Duration::from_secs(1)).await;
        }
    }

    Ok(())
}

/// Get collection info
pub async fn get_collection_info(
    client: &Qdrant,
    collection_name: &str,
) -> Result<CollectionInfo, CrasherError> {
    let collection_info = client
        .collection_info(collection_name)
        .await?
        .result
        .unwrap();
    Ok(collection_info)
}

/// Delete collection
pub async fn delete_collection(client: &Qdrant, collection_name: &str) -> Result<(), CrasherError> {
    client.delete_collection(collection_name).await?;
    Ok(())
}

/// Create collection
pub async fn create_collection(
    client: &Qdrant,
    collection_name: &str,
    test_named_vectors: &TestNamedVectors,
    args: Arc<Args>,
) -> Result<(), CrasherError> {
    let sparse_vector_params = test_named_vectors.sparse_params();
    let sparse_vectors_config = SparseVectorConfig {
        map: sparse_vector_params,
    };

    let dense_vectors_config = if args.only_sparse {
        None
    } else {
        let mut all_dense_params = HashMap::new();

        // dense vectors
        let dense_vector_params = test_named_vectors.dense_params();
        all_dense_params.extend(dense_vector_params);

        // multi dense vectors
        let multi_dense_vector_params = test_named_vectors.multi_dense_params();
        all_dense_params.extend(multi_dense_vector_params);

        Some(VectorsConfig {
            config: Some(ParamsMap(VectorParamsMap {
                map: all_dense_params,
            })),
        })
    };

    let mut request = CreateCollectionBuilder::new(collection_name)
        .sparse_vectors_config(sparse_vectors_config)
        .replication_factor(args.replication_factor)
        .write_consistency_factor(args.write_consistency_factor)
        .shard_number(args.shard_count)
        .optimizers_config(OptimizersConfigDiff {
            deleted_threshold: None,
            vacuum_min_vector_number: None,
            default_segment_number: Some(u64::from(args.segment_count)), // to force constant merges
            indexing_threshold: args.indexing_threshold.map(u64::from),
            flush_interval_sec: Some(u64::from(args.flush_interval_sec)),
            memmap_threshold: args.memmap_threshold.map(u64::from),
            max_segment_size: None,
            max_optimization_threads: None,
            deprecated_max_optimization_threads: None,
            prevent_unoptimized: Some(args.prevent_unindexed),
        })
        .on_disk_payload(args.on_disk_payload);
    if let Some(dense_vectors_config) = dense_vectors_config {
        request = request.vectors_config(dense_vectors_config);
    }

    client.create_collection(request).await?;
    Ok(())
}

/// Create an ephemeral named dense vector on an existing collection.
///
/// Existing points have no data for this vector; intended for chaos coverage of the
/// vector-schema-mutation code path. Pair with [`delete_ephemeral_named_vector`].
pub async fn create_ephemeral_named_vector(
    client: &Qdrant,
    collection_name: &str,
    vector_name: &str,
    vec_dim: u32,
) -> Result<(), CrasherError> {
    client
        .create_vector_name(
            CreateVectorNameRequestBuilder::new(
                collection_name,
                vector_name,
                DenseVectorCreationConfigBuilder::new(u64::from(vec_dim), Distance::Dot),
            )
            .wait(true),
        )
        .await?;
    Ok(())
}

/// Delete a named vector from an existing collection.
pub async fn delete_ephemeral_named_vector(
    client: &Qdrant,
    collection_name: &str,
    vector_name: &str,
) -> Result<(), CrasherError> {
    client
        .delete_vector_name(
            DeleteVectorNameRequestBuilder::new(collection_name, vector_name).wait(true),
        )
        .await?;
    Ok(())
}
