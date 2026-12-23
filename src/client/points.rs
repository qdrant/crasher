use crate::crasher_error::CrasherError;
use crate::crasher_error::CrasherError::Cancelled;
use crate::generators::{
    TestNamedVectors, add_mandatory_payload, random_dense_vector, random_filter,
    random_multi_dense_vector, random_payload, random_sparse_vector,
};
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{
    CountPointsBuilder, DeletePointsBuilder, Filter, PointId, PointStruct, Query,
    QueryBatchPointsBuilder, QueryBatchResponse, QueryPoints, RetrievedPoint, ScrollPointsBuilder,
    SetPayloadPointsBuilder, UpsertPointsBuilder, Vector, VectorInput, Vectors, WriteOrdering,
};
use qdrant_client::{Payload, Qdrant};
use rand::Rng;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Count all points exactly
pub async fn get_exact_points_count(
    client: &Qdrant,
    collection_name: &str,
) -> Result<usize, CrasherError> {
    let count = client
        .count(CountPointsBuilder::new(collection_name).exact(true))
        .await?
        .result
        .unwrap()
        .count;
    Ok(count as usize)
}

/// Count the points matching a filter exactly
pub async fn count_points(
    client: &Qdrant,
    collection_name: &str,
    filter: Filter,
) -> Result<u64, CrasherError> {
    let count = client
        .count(
            CountPointsBuilder::new(collection_name)
                .filter(filter)
                .exact(true),
        )
        .await?
        .result
        .unwrap()
        .count;
    Ok(count)
}

/// Query every named vector with a random vector, in a single batch
#[allow(clippy::too_many_arguments)]
pub async fn query_batch_points(
    client: &Qdrant,
    collection_name: &str,
    test_named_vectors: &TestNamedVectors,
    only_sparse: bool,
    vec_dim: u32,
    payload_count: u32,
    with_vector: bool,
    limit: u64,
    rng: &mut impl Rng,
) -> Result<QueryBatchResponse, CrasherError> {
    let filter = random_filter(rng, Some(payload_count));
    let nearest = |vector_name: String, vector: VectorInput| QueryPoints {
        collection_name: collection_name.to_string(),
        query: Some(Query::new_nearest(vector)),
        using: Some(vector_name),
        filter: filter.clone(),
        limit: Some(limit),
        with_payload: Some(true.into()),
        with_vectors: Some(with_vector.into()),
        ..Default::default()
    };

    let mut requests = vec![];
    for name in test_named_vectors.sparse_names() {
        let (indices, values): (Vec<_>, Vec<_>) =
            random_sparse_vector(rng, vec_dim, 0.1).into_iter().unzip();
        requests.push(nearest(name, VectorInput::new_sparse(indices, values)));
    }
    if !only_sparse {
        for name in test_named_vectors.dense_names() {
            let vector = random_dense_vector(rng, &name, vec_dim);
            requests.push(nearest(name, VectorInput::new_dense(vector)));
        }
        for name in test_named_vectors.multi_names() {
            let vectors = random_multi_dense_vector(rng, &name, vec_dim);
            requests.push(nearest(name, VectorInput::new_multi(vectors)));
        }
    }

    let response = client
        .query_batch(QueryBatchPointsBuilder::new(collection_name, requests))
        .await?;

    Ok(response)
}

/// Scroll the collection (optionally filtered), invoking `on_point` for every retrieved point.
///
/// Pagination is handled internally; memory is bounded by page size, not collection size.
pub async fn scroll_all_points<F>(
    client: &Qdrant,
    collection_name: &str,
    filter: Option<Filter>,
    with_payload: bool,
    with_vectors: bool,
    mut on_point: F,
) -> Result<(), CrasherError>
where
    F: FnMut(&RetrievedPoint),
{
    let page_size: u32 = 1_000;
    let mut next_offset: Option<PointId> = None;
    loop {
        let mut builder = ScrollPointsBuilder::new(collection_name)
            .with_payload(with_payload)
            .with_vectors(with_vectors)
            .limit(page_size);
        if let Some(filter) = filter.clone() {
            builder = builder.filter(filter);
        }
        if let Some(off) = next_offset.take() {
            builder = builder.offset(off);
        }
        let resp = client.scroll(builder).await?;
        for point in &resp.result {
            on_point(point);
        }
        match resp.next_page_offset {
            Some(off) => next_offset = Some(off),
            None => break,
        }
    }
    Ok(())
}

/// insert points into collection (blocking)
///
/// Split into upload into batches.
/// Only wait for the last batch to finish.
#[allow(clippy::too_many_arguments)]
pub async fn insert_points_batch(
    client: &Qdrant,
    collection_name: &str,
    points_count: u32,
    vec_dim: u32,
    payload_count: u32,
    mandatory_payload: bool,
    only_sparse_vectors: bool,
    test_named_vectors: &TestNamedVectors,
    write_ordering: Option<WriteOrdering>,
    stopped: Arc<AtomicBool>,
    rng: &mut impl Rng,
    on_batch_confirmation: impl Fn(u64) + Send + Sync,
) -> Result<(), CrasherError> {
    let max_batch_size = 10;
    // handle less than batch & spill over
    let (batch_size, num_batches, last_batch_size) = if points_count <= max_batch_size {
        (points_count, 1, points_count)
    } else {
        let remainder = points_count % max_batch_size;
        let div = points_count / max_batch_size;
        let num_batches = div + u32::from(remainder > 0);
        let last_batch_size = if remainder > 0 {
            remainder
        } else {
            max_batch_size
        };
        (max_batch_size, num_batches, last_batch_size)
    };
    for batch_id in 0..num_batches {
        let (wait, batch_size) = if batch_id == num_batches - 1 {
            (true, last_batch_size)
        } else {
            (false, batch_size)
        };
        let mut points = Vec::with_capacity(batch_size as usize);
        let batch_base_id = u64::from(batch_id) * u64::from(max_batch_size);
        for i in 0..batch_size {
            let idx = batch_base_id + u64::from(i);
            let point_id = PointId {
                point_id_options: Some(PointIdOptions::Num(idx)),
            };
            let mut vectors_map: HashMap<String, Vector> = HashMap::new();

            if !only_sparse_vectors {
                // dense
                for name in test_named_vectors.dense_names() {
                    vectors_map.insert(
                        name.clone(),
                        Vector::new_dense(random_dense_vector(rng, &name, vec_dim)),
                    );
                }
                // multi dense
                for name in test_named_vectors.multi_names() {
                    let multi_vector = random_multi_dense_vector(rng, &name, vec_dim);
                    vectors_map.insert(name.clone(), Vector::new_multi(multi_vector));
                }
            }

            // always add sparse vectors
            for name in test_named_vectors.sparse_names() {
                vectors_map.insert(name.clone(), random_sparse_vector(rng, vec_dim, 0.1).into());
            }

            let vectors: Vectors = vectors_map.into();

            let mut payload = random_payload(rng, Some(payload_count));

            if mandatory_payload {
                add_mandatory_payload(&mut payload, idx);
            }

            points.push(PointStruct::new(point_id, vectors, payload));
        }
        if stopped.load(Ordering::Relaxed) {
            return Err(Cancelled);
        }

        let inserting_points: Vec<_> = points
            .iter()
            .map(
                |p| match p.id.as_ref().unwrap().point_id_options.as_ref().unwrap() {
                    PointIdOptions::Num(id) => *id,
                    PointIdOptions::Uuid(_) => unreachable!("UUIDs are not supported"),
                },
            )
            .collect::<Vec<_>>();

        log::info!("Inserting points: {inserting_points:?}");

        let max_point_id = inserting_points.iter().max().unwrap();

        let _resp = client
            .upsert_points(
                UpsertPointsBuilder::new(collection_name, points)
                    .ordering(write_ordering.unwrap_or_default())
                    .wait(wait),
            )
            .await?;
        // Assume response is successful if we are here
        on_batch_confirmation(*max_point_id);
    }
    Ok(())
}

/// Set payload (blocking)
///
/// Expects the `point_id` to exist.
pub async fn set_payload(
    client: &Qdrant,
    collection_name: &str,
    point_id: u64,
    payload: Payload,
    write_ordering: Option<WriteOrdering>,
) -> Result<(), CrasherError> {
    let points_id_selector = vec![PointId {
        point_id_options: Some(PointIdOptions::Num(point_id)),
    }];

    let _resp = client
        .set_payload(
            SetPayloadPointsBuilder::new(collection_name, payload)
                .points_selector(points_id_selector)
                .ordering(write_ordering.unwrap_or_default())
                .wait(true),
        )
        .await?;

    Ok(())
}

/// delete points (blocking)
pub async fn delete_points(client: &Qdrant, collection_name: &str) -> Result<(), CrasherError> {
    let points_selector = Filter::must([]);

    // delete all points
    client
        .delete_points(
            DeletePointsBuilder::new(collection_name)
                .points(points_selector)
                .wait(true),
        )
        .await?;
    Ok(())
}
