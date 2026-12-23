use crate::client::{get_collection_info, get_exact_points_count, scroll_all_points};
use crate::crasher_error::CrasherError::Invariant;
use ahash::{AHashMap, AHashSet};
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::value::Kind;
use qdrant_client::qdrant::vectors_output::VectorsOptions;
use qdrant_client::qdrant::{
    Condition, CountPointsBuilder, Filter, QueryBatchResponse, ScrollPointsBuilder, Value,
    VectorOutput, vector_output,
};
use qdrant_client::{Payload, Qdrant};

use crate::crasher_error::CrasherError;
use crate::generators::{
    BOOL_PAYLOAD_KEY, DATETIME_PAYLOAD_KEY, FLOAT_PAYLOAD_KEY, GEO_PAYLOAD_KEY,
    INTEGER_PAYLOAD_KEY, KEYWORD_PAYLOAD_KEY, MANDATORY_PAYLOAD_BOOL_KEY,
    MANDATORY_PAYLOAD_FLOAT_KEY, MANDATORY_PAYLOAD_GEO_KEY, MANDATORY_PAYLOAD_INTEGER_KEY,
    MANDATORY_PAYLOAD_KEYWORD_KEY, MANDATORY_PAYLOAD_TEXT_KEY, MANDATORY_PAYLOAD_TIMESTAMP_KEY,
    MANDATORY_PAYLOAD_UUID_KEY, TEXT_PAYLOAD_KEY, UUID_PAYLOAD_KEY, add_mandatory_payload,
};
use std::collections::HashMap;

/// Scroll-based consistency check over the whole collection.
///
/// Iterates every stored point and asserts:
/// - well-formedness of each point (vectors present, expected named vectors, no zeroed vectors);
/// - every mandatory payload key holds the value derived from the point id;
/// - every payload in `confirmed_payloads` is still set on its point;
/// - every id in `[0, expected_present_count)` is present in storage (missing-id check);
/// - no numeric id is `>= max_id_exclusive` (phantom-id check);
/// - no UUID-typed id is returned (the workload only inserts numeric ids);
/// - no id is returned more than once (duplicate check — weak guarantee, since the read
///   path generally dedupes by id, but cross-shard / replication-recovery edge cases can leak).
pub async fn check_points_consistency(
    collection_name: &str,
    client: &Qdrant,
    expected_present_count: usize,
    max_id_exclusive: u64,
    expected_vector_names: &AHashSet<String>,
    confirmed_payloads: &AHashMap<u64, Payload>,
) -> Result<(), CrasherError> {
    let mut seen: AHashMap<u64, u32> = AHashMap::default();
    let mut uuid_ids: Vec<String> = Vec::new();
    let mut malformed_points_errors: Vec<String> = Vec::new();

    scroll_all_points(client, collection_name, None, true, true, |point| {
        // Track id occurrences and bucket by type
        match point.id.as_ref().and_then(|p| p.point_id_options.as_ref()) {
            Some(PointIdOptions::Num(id)) => {
                *seen.entry(*id).or_insert(0) += 1;
            }
            Some(PointIdOptions::Uuid(s)) => {
                uuid_ids.push(s.clone());
            }
            None => {
                malformed_points_errors.push("Point with no id field".to_string());
                return;
            }
        }

        let point_id = point.id.as_ref().expect("Point id should be present");
        // well-formed vectors
        if let Some(vectors) = &point.vectors {
            if let Some(vector) = &vectors.vectors_options {
                match vector {
                    VectorsOptions::Vector(anonymous) => {
                        malformed_points_errors.push(format!(
                            "Vector {point_id:?} should be named: {anonymous:?}"
                        ));
                    }
                    VectorsOptions::Vectors(named_vectors) => {
                        if named_vectors.vectors.is_empty() {
                            malformed_points_errors
                                .push(format!("Named vector {point_id:?} should not be empty"));
                        }
                        let present_names: AHashSet<&String> =
                            named_vectors.vectors.keys().collect();
                        for expected_name in expected_vector_names {
                            if !present_names.contains(expected_name) {
                                malformed_points_errors.push(format!(
                                    "Point {point_id:?} is missing expected named vector '{expected_name}'"
                                ));
                            }
                        }
                        for (name, vector) in &named_vectors.vectors {
                            if let Some(anomaly) = vector_anomaly(vector) {
                                malformed_points_errors.push(format!(
                                    "Vector {name} with id {point_id:?} is {}",
                                    anomaly.describe()
                                ));
                            }
                        }
                    }
                }
            }
        } else {
            malformed_points_errors.push(format!(
                "Vector {point_id:?} should be present in the response"
            ));
        }
        // payload values, only numeric ids are ever inserted
        if let Some(PointIdOptions::Num(id)) = point_id.point_id_options {
            let mut expected = confirmed_payloads.get(&id).cloned().unwrap_or_default();
            add_mandatory_payload(&mut expected, id);
            for mismatch in payload_mismatches(&point.payload, expected) {
                malformed_points_errors.push(format!("Point {id} has invalid payload {mismatch}"));
            }
        }
    })
    .await?;

    // missing ids in [0, expected_present_count)
    let missing_ids: Vec<u64> = (0..expected_present_count as u64)
        .filter(|id| !seen.contains_key(id))
        .collect();

    // duplicate numeric ids (count > 1)
    let mut duplicates: Vec<(u64, u32)> = seen
        .iter()
        .filter(|(_, c)| **c > 1)
        .map(|(id, c)| (*id, *c))
        .collect();
    duplicates.sort_unstable_by_key(|(id, _)| *id);

    // phantom numeric ids (>= max_id_exclusive)
    let mut phantom_ids: Vec<u64> = seen
        .keys()
        .copied()
        .filter(|id| *id >= max_id_exclusive)
        .collect();
    phantom_ids.sort_unstable();

    let mut errors_found: Vec<String> = Vec::new();
    if !missing_ids.is_empty() {
        errors_found.push(format!(
            "detected {} missing points (expected ids [0, {expected_present_count})):\n{missing_ids:?}",
            missing_ids.len(),
        ));
    }
    if !phantom_ids.is_empty() {
        errors_found.push(format!(
            "detected {} phantom point ids (>= {max_id_exclusive}):\n{phantom_ids:?}",
            phantom_ids.len(),
        ));
    }
    if !uuid_ids.is_empty() {
        errors_found.push(format!(
            "detected {} UUID point ids (only numeric ids are inserted):\n{uuid_ids:?}",
            uuid_ids.len(),
        ));
    }
    if !duplicates.is_empty() {
        errors_found.push(format!(
            "detected {} duplicate point ids (id, occurrences):\n{duplicates:?}",
            duplicates.len(),
        ));
    }
    if !malformed_points_errors.is_empty() {
        errors_found.push(format!(
            "detected {} malformed points:\n{}",
            malformed_points_errors.len(),
            malformed_points_errors.join("\n"),
        ));
    }

    if errors_found.is_empty() {
        Ok(())
    } else {
        Err(Invariant(errors_found.join("\n")))
    }
}

/// Describe every `expected` key that is missing from `actual` or holds another value.
///
/// Extra keys are fine: an unconfirmed set payload operation may have been applied.
fn payload_mismatches(actual: &HashMap<String, Value>, expected: Payload) -> Vec<String> {
    let mut mismatches: Vec<String> = HashMap::<String, Value>::from(expected)
        .into_iter()
        .filter_map(|(key, expected)| match actual.get(&key) {
            None => Some(format!("'{key}': missing, expected {expected}")),
            Some(actual) if !same_value(actual, &expected) => {
                Some(format!("'{key}': got {actual}, expected {expected}"))
            }
            Some(_) => None,
        })
        .collect();
    mismatches.sort_unstable();
    mismatches
}

/// Payload value equality, tolerating rounding noise on floats.
///
/// Qdrant stores payloads as JSON and parses them without `float_roundtrip`, so a float may come
/// back a few ULPs away from what was sent.
fn same_value(a: &Value, b: &Value) -> bool {
    match (&a.kind, &b.kind) {
        (Some(Kind::DoubleValue(a)), Some(Kind::DoubleValue(b))) => {
            (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
        }
        (Some(Kind::StructValue(a)), Some(Kind::StructValue(b))) => {
            a.fields.len() == b.fields.len()
                && a.fields
                    .iter()
                    .all(|(key, a)| b.fields.get(key).is_some_and(|b| same_value(a, b)))
        }
        (a, b) => a == b,
    }
}

pub async fn check_filter_null_index(
    collection_name: &str,
    client: &Qdrant,
    current_count: usize,
) -> Result<(), CrasherError> {
    let resp = client
        .scroll(
            ScrollPointsBuilder::new(collection_name)
                .filter(Filter::must([Condition::is_empty(
                    MANDATORY_PAYLOAD_TIMESTAMP_KEY,
                )]))
                .limit(current_count as u32),
        )
        .await?;
    let points: Vec<_> = resp
        .result
        .into_iter()
        .map(|point| point.id.and_then(|pid| pid.point_id_options))
        .collect();

    if points.is_empty() {
        Ok(())
    } else {
        Err(Invariant(format!(
            "detected {} points missing the '{}' payload key when matching for null values:\n{:?}",
            points.len(),
            MANDATORY_PAYLOAD_TIMESTAMP_KEY,
            points,
        )))
    }
}

pub async fn check_filter_bool_index(
    collection_name: &str,
    client: &Qdrant,
    current_count: usize,
) -> Result<(), CrasherError> {
    let resp = client
        .scroll(
            ScrollPointsBuilder::new(collection_name)
                .filter(Filter::must([Condition::matches(
                    MANDATORY_PAYLOAD_BOOL_KEY,
                    true,
                )]))
                .limit(current_count as u32),
        )
        .await?;
    let points: AHashSet<_> = resp
        .result
        .into_iter()
        .filter_map(|point| {
            point.id.and_then(|pid| {
                pid.point_id_options.and_then(|options| match options {
                    PointIdOptions::Num(id) => Some(id),
                    PointIdOptions::Uuid(_) => None,
                })
            })
        })
        .collect();

    let missing_points: Vec<_> = (0..current_count as u64)
        .filter(|id| !points.contains(id))
        .collect();

    if missing_points.is_empty() {
        Ok(())
    } else {
        Err(Invariant(format!(
            "detected {} points missing the '{}: true' when matching payload:\n{:?}",
            missing_points.len(),
            MANDATORY_PAYLOAD_BOOL_KEY,
            missing_points,
        )))
    }
}

const INDEXED_PAYLOAD_KEYS: &[&str] = &[
    KEYWORD_PAYLOAD_KEY,
    INTEGER_PAYLOAD_KEY,
    FLOAT_PAYLOAD_KEY,
    GEO_PAYLOAD_KEY,
    TEXT_PAYLOAD_KEY,
    BOOL_PAYLOAD_KEY,
    DATETIME_PAYLOAD_KEY,
    UUID_PAYLOAD_KEY,
];

/// Check the indexed crasher payload fields for internal consistency. The workload sets all of
/// them together on the same points (see `set payload` in the workload), so the assertions are
/// crash-safe regardless of how many points have been set — they hold whether zero, some, or all
/// points carry the payload, which matters because the check also runs after a crash that may have
/// interrupted the set-payload phase. We deliberately do *not* assert the fully-set distribution
/// (e.g. "exactly half are non-empty"), since a partially-applied set-payload is a valid recovered
/// state.
///
/// For every field we require that `non_empty + empty` is never *below* the point count — a deficit
/// means points were lost from both buckets of that field's index. The overshoot *above* the point
/// count is left unbounded: under copy-on-write `set_payload` copies a point from a non-appendable
/// segment into an appendable one (new copy carries the value → `non_empty`) and retires the stale
/// pre-set copy (empty → `empty`); after a crash that retirement lags, double-counting the point in
/// the filtered buckets until the optimizer's dedup pass scrubs it. `total_count` dedups by id and
/// is stable across the check, so a per-field sum can only dip *below* it through genuine loss —
/// that deficit is the sharp signal, and it holds even while dedup is mid-flight.
///
/// We previously also required every field to report an identical `empty` (and `non_empty`) count,
/// on the theory that fields set as a unit must agree. That cross-field check is unsalvageable and
/// has been dropped: the per-field counts are gathered via separate, non-atomic `count` RPCs while
/// the background optimizer concurrently dedups, so the overshoot differs field-to-field purely by
/// *when* each was measured — benign skew, not corruption — and there is no read-snapshot across
/// count calls to remove it. Waiting for the optimizer to quiesce is not a fix either: it would
/// check a healed state and mask the very recovery bugs this tool exists to catch.
pub async fn check_payload_indexes_consistency(
    collection_name: &str,
    client: &Qdrant,
) -> Result<(), CrasherError> {
    let total_count = get_exact_points_count(client, collection_name).await? as u64;

    let mut index_totals: Vec<(&str, u64, u64)> = Vec::new();
    for &field_name in INDEXED_PAYLOAD_KEYS {
        let non_empty_count = client
            .count(
                CountPointsBuilder::new(collection_name)
                    .filter(Filter::must_not([Condition::is_empty(field_name)]))
                    .exact(true),
            )
            .await?
            .result
            .unwrap()
            .count;

        let empty_count = client
            .count(
                CountPointsBuilder::new(collection_name)
                    .filter(Filter::must([Condition::is_empty(field_name)]))
                    .exact(true),
            )
            .await?
            .result
            .unwrap()
            .count;

        index_totals.push((field_name, non_empty_count, empty_count));
    }

    let mut errors: Vec<String> = Vec::new();

    // non_empty + empty must never fall below the point count (points lost from both buckets of a
    // field's index). The overshoot is left unbounded: it is benign copy-on-write residue whose
    // size only reflects how far the optimizer's dedup pass has progressed, so capping it — or
    // comparing it across fields — is just flakiness with no corruption-detecting value.
    for (name, non_empty, empty) in &index_totals {
        let sum = non_empty + empty;
        if sum < total_count {
            errors.push(format!(
                "'{name}': non_empty({non_empty}) + empty({empty}) = {sum} below point count {total_count} (points lost from both buckets)"
            ));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(Invariant(format!(
            "Payload indexes disagree with point count ({total_count}):\n{}",
            errors.join("\n")
        )))
    }
}

/// Mandatory indexed payload keys that the workload always sets via `add_mandatory_payload`.
/// Each one has a corresponding field index, so a divergence between "everyone has this key"
/// (the workload guarantee) and `count(is_empty(key))` (what the index reports) is a bug.
///
/// `MANDATORY_PAYLOAD_BOOL_KEY` and `MANDATORY_PAYLOAD_TIMESTAMP_KEY` already have dedicated
/// checks (`check_filter_bool_index`, `check_filter_null_index`) that go further than just
/// "non-empty"; they're not duplicated here.
const MANDATORY_INDEXED_PAYLOAD_KEYS: &[&str] = &[
    MANDATORY_PAYLOAD_KEYWORD_KEY,
    MANDATORY_PAYLOAD_INTEGER_KEY,
    MANDATORY_PAYLOAD_FLOAT_KEY,
    MANDATORY_PAYLOAD_GEO_KEY,
    MANDATORY_PAYLOAD_TEXT_KEY,
    MANDATORY_PAYLOAD_UUID_KEY,
];

/// For each mandatory indexed payload key, assert `count(is_empty(key)) == 0`.
///
/// The workload writes a deterministic value for every mandatory key on every point, so any
/// non-zero count from `is_empty` reflects an index that lost — or never indexed — the
/// underlying value. This is a tighter constraint than the sum-based check in
/// [`check_payload_indexes_consistency`], which can pass when records are miscategorised
/// between the empty/non-empty buckets without the sum changing.
pub async fn check_mandatory_payload_keys_present(
    collection_name: &str,
    client: &Qdrant,
) -> Result<(), CrasherError> {
    let mut errors: Vec<String> = Vec::new();

    for &key in MANDATORY_INDEXED_PAYLOAD_KEYS {
        let empty_count = client
            .count(
                CountPointsBuilder::new(collection_name)
                    .filter(Filter::must([Condition::is_empty(key)]))
                    .exact(true),
            )
            .await?
            .result
            .unwrap()
            .count;

        if empty_count != 0 {
            errors.push(format!(
                "'{key}': {empty_count} points report is_empty (expected 0)"
            ));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(Invariant(format!(
            "Mandatory payload keys missing on some points:\n{}",
            errors.join("\n"),
        )))
    }
}

/// Cross-check that `count(filter)` and `scroll(filter)` return the same number of points.
///
/// Catches divergence between the index-driven count path and the storage-iteration scroll
/// path: a payload-index bug that drops records from one but not the other would slip past
/// every other check (the indexes can still agree on totals — see
/// [`check_payload_indexes_consistency`] — yet count and scroll disagree).
///
/// Uses a small set of stable filters so it doesn't need an RNG. Both filters target the
/// mandatory payload keys and have well-known expected results across the collection.
pub async fn check_count_scroll_parity(
    collection_name: &str,
    client: &Qdrant,
) -> Result<(), CrasherError> {
    // Every inserted point sets MANDATORY_PAYLOAD_BOOL_KEY=true and a non-null timestamp,
    // so case (a) should match all points and case (b) should match none — but the value of
    // the parity check holds regardless of the absolute counts.
    let cases: [(&str, Filter); 2] = [
        (
            "match-mandatory-bool-true",
            Filter::must([Condition::matches(MANDATORY_PAYLOAD_BOOL_KEY, true)]),
        ),
        (
            "is-empty-mandatory-timestamp",
            Filter::must([Condition::is_empty(MANDATORY_PAYLOAD_TIMESTAMP_KEY)]),
        ),
    ];

    let mut errors: Vec<String> = Vec::new();
    for (name, filter) in cases {
        let count = client
            .count(
                CountPointsBuilder::new(collection_name)
                    .filter(filter.clone())
                    .exact(true),
            )
            .await?
            .result
            .unwrap()
            .count;

        let mut scroll_count: u64 = 0;
        scroll_all_points(
            client,
            collection_name,
            Some(filter),
            false,
            false,
            |_point| {
                scroll_count += 1;
            },
        )
        .await?;

        if count != scroll_count {
            errors.push(format!(
                "filter '{name}': count={count}, scroll={scroll_count}"
            ));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(Invariant(format!(
            "Count/scroll filter parity violations:\n{}",
            errors.join("\n"),
        )))
    }
}

/// Anomaly detected on a returned vector.
///
/// The two cases point at different failure modes and must not be conflated:
/// `Empty` means the storage returned no data at all for the vector (lost data),
/// `Zeroed` means data is present but every value is zero (corrupted values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorAnomaly {
    Empty,
    Zeroed,
}

impl VectorAnomaly {
    pub fn describe(&self) -> &'static str {
        match self {
            VectorAnomaly::Empty => "empty (no data returned)",
            VectorAnomaly::Zeroed => "zeroed (all values are 0.0)",
        }
    }
}

/// Checks a returned vector for anomalies (empty or all-zero data).
pub fn vector_anomaly(vector: &VectorOutput) -> Option<VectorAnomaly> {
    // A `None` variant means the data sits in the deprecated legacy fields; not flagged.
    match vector.vector.as_ref()? {
        vector_output::Vector::Dense(dense_vector) => {
            if dense_vector.data.is_empty() {
                Some(VectorAnomaly::Empty)
            } else if dense_vector.data.iter().all(|v| *v == 0.0) {
                Some(VectorAnomaly::Zeroed)
            } else {
                None
            }
        }
        // All-zero sparse values are not flagged: with the uint8 datatype small
        // values legitimately quantize to zero. Only a missing index list is anomalous.
        vector_output::Vector::Sparse(sparse_vector) => sparse_vector
            .indices
            .is_empty()
            .then_some(VectorAnomaly::Empty),
        vector_output::Vector::MultiDense(multi_dense_vector) => {
            let value_count: usize = multi_dense_vector
                .vectors
                .iter()
                .map(|v| v.data.len())
                .sum();
            if value_count == 0 {
                Some(VectorAnomaly::Empty)
            } else if multi_dense_vector
                .vectors
                .iter()
                .all(|v| v.data.iter().all(|v| *v == 0.0))
            {
                Some(VectorAnomaly::Zeroed)
            } else {
                None
            }
        }
    }
}

pub async fn check_optimizer_status(
    collection_name: &str,
    client: &Qdrant,
) -> Result<(), CrasherError> {
    let info = get_collection_info(client, collection_name).await?;
    if let Some(optimizer_status) = &info.optimizer_status
        && !optimizer_status.ok
    {
        return Err(Invariant(format!(
            "Optimizer status is red: {}",
            optimizer_status.error
        )));
    }
    Ok(())
}

/// Sanity-check a batched query response.
///
/// Per scored point: score must be finite, returned vectors must not be empty or all-zero.
/// Per per-query result: scores must be monotonic (either non-increasing or non-decreasing) —
/// the direction is not asserted because the workload mixes Cosine/Dot (higher = better)
/// and Euclid/Manhattan (lower = better) named vectors. Both directions are valid; what's
/// invalid is a zig-zag, which would indicate the result list isn't sorted at all.
pub fn check_search_result(results: &QueryBatchResponse) -> Result<(), CrasherError> {
    let mut errors: Vec<String> = Vec::new();

    for (query_idx, batch_result) in results.result.iter().enumerate() {
        for (rank, point) in batch_result.result.iter().enumerate() {
            // finite score
            if !point.score.is_finite() {
                errors.push(format!(
                    "query #{query_idx} rank #{rank}: non-finite score {} for point {:?}",
                    point.score, point.id,
                ));
            }
            // empty or zeroed vectors
            if let Some(vectors) = point
                .vectors
                .as_ref()
                .and_then(|v| v.vectors_options.as_ref())
            {
                let anomalous_vector = match vectors {
                    VectorsOptions::Vector(v) => {
                        vector_anomaly(v).map(|anomaly| (String::new(), anomaly, v))
                    }
                    VectorsOptions::Vectors(vectors) => {
                        vectors.vectors.iter().find_map(|(name, v)| {
                            vector_anomaly(v).map(|anomaly| (name.clone(), anomaly, v))
                        })
                    }
                };
                if let Some((name, anomaly, vector)) = anomalous_vector {
                    errors.push(format!(
                        "query #{query_idx} rank #{rank}: vector '{name}' on point {:?} is {}: {vector:?}",
                        point.id,
                        anomaly.describe(),
                    ));
                }
            }
        }

        // monotonicity (only when every score is finite — otherwise comparison is meaningless)
        let scores: Vec<f32> = batch_result.result.iter().map(|p| p.score).collect();
        if scores.len() >= 2 && scores.iter().all(|s| s.is_finite()) {
            let non_increasing = scores.windows(2).all(|w| w[0] >= w[1]);
            let non_decreasing = scores.windows(2).all(|w| w[0] <= w[1]);
            if !non_increasing && !non_decreasing {
                errors.push(format!(
                    "query #{query_idx}: scores not monotonic: {scores:?}"
                ));
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(Invariant(format!(
            "Search result violations:\n{}",
            errors.join("\n"),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qdrant_client::qdrant::{DenseVector, MultiDenseVector, SparseVector};

    fn mandatory(point_id: u64) -> Payload {
        let mut payload = Payload::new();
        add_mandatory_payload(&mut payload, point_id);
        payload
    }

    #[test]
    fn mandatory_payload_is_deterministic() {
        assert!(payload_mismatches(&mandatory(7).into(), mandatory(7)).is_empty());
    }

    #[test]
    fn swapped_payload_is_detected() {
        // every value depends on the id, except the bool
        let mismatches = payload_mismatches(&mandatory(8).into(), mandatory(7));
        assert_eq!(mismatches.len(), 7, "{mismatches:?}");
    }

    #[test]
    fn missing_key_is_detected_and_extra_key_is_not() {
        let mut expected = mandatory(7);
        expected.insert(KEYWORD_PAYLOAD_KEY, "keyword_1");
        let mismatches = payload_mismatches(&mandatory(7).into(), expected.clone());
        assert_eq!(mismatches.len(), 1, "{mismatches:?}");
        assert!(mismatches[0].contains("missing"), "{mismatches:?}");

        assert!(payload_mismatches(&expected.into(), mandatory(7)).is_empty());
    }

    #[test]
    fn float_rounding_noise_is_tolerated() {
        let value = 73.123_456_789_f64;
        assert!(same_value(&value.into(), &value.next_up().into()));
        assert!(same_value(&0.0.into(), &0.0.into()));
        assert!(!same_value(&value.into(), &(value + 1e-6).into()));
        assert!(!same_value(&1.0.into(), &1.into()));
    }

    fn output(vector: vector_output::Vector) -> VectorOutput {
        VectorOutput {
            vector: Some(vector),
            ..Default::default()
        }
    }

    #[test]
    fn dense_vector_anomaly() {
        let empty = output(vector_output::Vector::Dense(DenseVector { data: vec![] }));
        assert_eq!(vector_anomaly(&empty), Some(VectorAnomaly::Empty));

        let zeroed = output(vector_output::Vector::Dense(DenseVector {
            data: vec![0.0, 0.0],
        }));
        assert_eq!(vector_anomaly(&zeroed), Some(VectorAnomaly::Zeroed));

        let healthy = output(vector_output::Vector::Dense(DenseVector {
            data: vec![0.0, 1.5],
        }));
        assert_eq!(vector_anomaly(&healthy), None);
    }

    #[test]
    fn sparse_vector_anomaly() {
        let empty = output(vector_output::Vector::Sparse(SparseVector {
            values: vec![],
            indices: vec![],
        }));
        assert_eq!(vector_anomaly(&empty), Some(VectorAnomaly::Empty));

        // all-zero sparse values are legitimate (uint8 quantization), not an anomaly
        let zero_values = output(vector_output::Vector::Sparse(SparseVector {
            values: vec![0.0, 0.0],
            indices: vec![1, 2],
        }));
        assert_eq!(vector_anomaly(&zero_values), None);
    }

    #[test]
    fn multi_dense_vector_anomaly() {
        let no_vectors = output(vector_output::Vector::MultiDense(MultiDenseVector {
            vectors: vec![],
        }));
        assert_eq!(vector_anomaly(&no_vectors), Some(VectorAnomaly::Empty));

        let empty_sub_vectors = output(vector_output::Vector::MultiDense(MultiDenseVector {
            vectors: vec![DenseVector { data: vec![] }, DenseVector { data: vec![] }],
        }));
        assert_eq!(
            vector_anomaly(&empty_sub_vectors),
            Some(VectorAnomaly::Empty)
        );

        let zeroed = output(vector_output::Vector::MultiDense(MultiDenseVector {
            vectors: vec![
                DenseVector { data: vec![0.0] },
                DenseVector {
                    data: vec![0.0, 0.0],
                },
            ],
        }));
        assert_eq!(vector_anomaly(&zeroed), Some(VectorAnomaly::Zeroed));

        let healthy = output(vector_output::Vector::MultiDense(MultiDenseVector {
            vectors: vec![
                DenseVector { data: vec![] },
                DenseVector { data: vec![2.0] },
            ],
        }));
        assert_eq!(vector_anomaly(&healthy), None);
    }

    #[test]
    fn legacy_encoding_not_flagged() {
        let legacy = VectorOutput::default();
        assert_eq!(vector_anomaly(&legacy), None);
    }
}
