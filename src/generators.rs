use ahash::AHashSet;
use qdrant_client::Payload;
use qdrant_client::qdrant::r#match::MatchValue;
use qdrant_client::qdrant::{
    BinaryQuantizationBuilder, BinaryQuantizationEncoding, CompressionRatio, Condition, Datatype,
    Distance, Filter, HnswConfigDiff, HnswConfigDiffBuilder, Memory, Modifier,
    MultiVectorComparator, MultiVectorConfig, ProductQuantizationBuilder,
    ScalarQuantizationBuilder, SparseIndexConfigBuilder, SparseVectorParams,
    SparseVectorParamsBuilder, TurboQuantBitSize, TurboQuantizationBuilder, VectorParams,
    VectorParamsBuilder, quantization_config,
};
use rand::{Rng, RngExt};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
/// Configuration of a dense or multi-dense named vector.
struct VectorSpec {
    name: &'static str,
    distance: Distance,
    memory: Memory,
    datatype: Option<Datatype>,
    hnsw: Hnsw,
    quantization: Option<Quantization>,
}

enum Hnsw {
    Cached,
    OnDisk,
    /// Requires quantization
    InlineStorage,
}

enum Quantization {
    Scalar,
    /// Pinned in memory, with a quantile
    ScalarPinned,
    Product(CompressionRatio),
    Binary(BinaryQuantizationEncoding),
    Turbo(TurboQuantBitSize),
}

/// Configuration of a sparse named vector.
struct SparseVectorSpec {
    name: &'static str,
    memory: Memory,
    datatype: Option<Datatype>,
    modifier: Option<Modifier>,
}

// TODO do not list vector configurations manually but create all possibilities exhaustively

const DENSE_VECTORS: &[VectorSpec] = &[
    VectorSpec {
        name: "dense-vector-mmap",
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory",
        memory: Memory::Cached,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-uint8",
        datatype: Some(Datatype::Uint8),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-float16",
        datatype: Some(Datatype::Float16),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-turbo4",
        datatype: Some(Datatype::Turbo4),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-sq",
        quantization: Some(Quantization::Scalar),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-pq",
        quantization: Some(Quantization::Product(CompressionRatio::X8)),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-bq-1b",
        quantization: Some(Quantization::Binary(BinaryQuantizationEncoding::OneBit)),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-bq-1Hb",
        quantization: Some(Quantization::Binary(
            BinaryQuantizationEncoding::OneAndHalfBits,
        )),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-bq-2b",
        quantization: Some(Quantization::Binary(BinaryQuantizationEncoding::TwoBits)),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-hnsw-inline",
        quantization: Some(Quantization::Binary(BinaryQuantizationEncoding::TwoBits)),
        hnsw: Hnsw::InlineStorage,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-cosine",
        distance: Distance::Cosine,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-euclid",
        distance: Distance::Euclid,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-manhattan",
        distance: Distance::Manhattan,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-sq",
        memory: Memory::Cached,
        quantization: Some(Quantization::Scalar),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-pq",
        memory: Memory::Cached,
        quantization: Some(Quantization::Product(CompressionRatio::X8)),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-bq",
        memory: Memory::Cached,
        quantization: Some(Quantization::Binary(BinaryQuantizationEncoding::OneBit)),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-bq-1Hb",
        memory: Memory::Cached,
        quantization: Some(Quantization::Binary(
            BinaryQuantizationEncoding::OneAndHalfBits,
        )),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-bq-2b",
        memory: Memory::Cached,
        quantization: Some(Quantization::Binary(BinaryQuantizationEncoding::TwoBits)),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-cosine",
        memory: Memory::Cached,
        distance: Distance::Cosine,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-euclid",
        memory: Memory::Cached,
        distance: Distance::Euclid,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-manhattan",
        memory: Memory::Cached,
        distance: Distance::Manhattan,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-uint8",
        memory: Memory::Cached,
        datatype: Some(Datatype::Uint8),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-float16",
        memory: Memory::Cached,
        datatype: Some(Datatype::Float16),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-memory-turbo4",
        memory: Memory::Cached,
        datatype: Some(Datatype::Turbo4),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-hnsw-on-disk",
        hnsw: Hnsw::OnDisk,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-pq-x16",
        quantization: Some(Quantization::Product(CompressionRatio::X16)),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-tq",
        quantization: Some(Quantization::Turbo(TurboQuantBitSize::Bits2)),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "dense-vector-sq-ram",
        quantization: Some(Quantization::ScalarPinned),
        ..VectorSpec::DEFAULT
    },
];

const MULTI_DENSE_VECTORS: &[VectorSpec] = &[
    VectorSpec {
        name: "multi-dense-vector-mmap",
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "multi-dense-vector-memory",
        memory: Memory::Cached,
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "multi-dense-vector-uint8",
        datatype: Some(Datatype::Uint8),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "multi-dense-vector-float16",
        datatype: Some(Datatype::Float16),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "multi-dense-vector-sq",
        quantization: Some(Quantization::Scalar),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "multi-dense-vector-pq",
        quantization: Some(Quantization::Product(CompressionRatio::X8)),
        ..VectorSpec::DEFAULT
    },
    VectorSpec {
        name: "multi-dense-vector-bq",
        quantization: Some(Quantization::Binary(BinaryQuantizationEncoding::TwoBits)),
        ..VectorSpec::DEFAULT
    },
];

const SPARSE_VECTORS: &[SparseVectorSpec] = &[
    SparseVectorSpec {
        name: "sparse-vector-index-disk",
        ..SparseVectorSpec::DEFAULT
    },
    SparseVectorSpec {
        name: "sparse-vector-index-memory",
        memory: Memory::Pinned,
        ..SparseVectorSpec::DEFAULT
    },
    SparseVectorSpec {
        name: "sparse-vector-uint8",
        datatype: Some(Datatype::Uint8),
        ..SparseVectorSpec::DEFAULT
    },
    SparseVectorSpec {
        name: "sparse-vector-float16",
        datatype: Some(Datatype::Float16),
        ..SparseVectorSpec::DEFAULT
    },
    SparseVectorSpec {
        name: "sparse-vector-IDF",
        datatype: Some(Datatype::Float32),
        modifier: Some(Modifier::Idf),
        ..SparseVectorSpec::DEFAULT
    },
    SparseVectorSpec {
        name: "sparse-vector-memory-uint8",
        memory: Memory::Pinned,
        datatype: Some(Datatype::Uint8),
        ..SparseVectorSpec::DEFAULT
    },
    SparseVectorSpec {
        name: "sparse-vector-memory-float16",
        memory: Memory::Pinned,
        datatype: Some(Datatype::Float16),
        ..SparseVectorSpec::DEFAULT
    },
    SparseVectorSpec {
        name: "sparse-vector-memory-IDF",
        memory: Memory::Pinned,
        datatype: Some(Datatype::Float32),
        modifier: Some(Modifier::Idf),
    },
];

impl VectorSpec {
    const DEFAULT: Self = Self {
        name: "",
        distance: Distance::Dot,
        memory: Memory::Cold,
        datatype: None,
        hnsw: Hnsw::Cached,
        quantization: None,
    };

    fn builder(&self, vec_dim: u32) -> VectorParamsBuilder {
        let mut builder = VectorParamsBuilder::new(u64::from(vec_dim), self.distance)
            .hnsw_config(self.hnsw.config())
            .memory(self.memory);
        if let Some(datatype) = self.datatype {
            builder = builder.datatype(datatype);
        }
        if let Some(quantization) = &self.quantization {
            builder = builder.quantization_config(quantization.config());
        }
        builder
    }
}

impl Hnsw {
    fn config(&self) -> HnswConfigDiff {
        let builder = HnswConfigDiffBuilder::default().m(32);
        match self {
            Hnsw::Cached => builder.memory(Memory::Cached),
            Hnsw::OnDisk => builder.memory(Memory::Cold),
            Hnsw::InlineStorage => builder.memory(Memory::Cached).inline_storage(true),
        }
        .build()
    }
}

impl Quantization {
    fn config(&self) -> quantization_config::Quantization {
        match self {
            Quantization::Scalar => ScalarQuantizationBuilder::default().into(),
            Quantization::ScalarPinned => ScalarQuantizationBuilder::default()
                .quantile(0.95)
                .memory(Memory::Pinned)
                .into(),
            Quantization::Product(ratio) => ProductQuantizationBuilder::new(*ratio as i32).into(),
            Quantization::Binary(encoding) => BinaryQuantizationBuilder::new(false)
                .encoding(*encoding)
                .into(),
            Quantization::Turbo(bits) => TurboQuantizationBuilder::new()
                .bits(*bits)
                .always_ram(false)
                .into(),
        }
    }
}

impl SparseVectorSpec {
    const DEFAULT: Self = Self {
        name: "",
        memory: Memory::Cold,
        datatype: None,
        modifier: None,
    };

    fn params(&self) -> SparseVectorParams {
        let mut index = SparseIndexConfigBuilder::default().memory(self.memory);
        if let Some(datatype) = self.datatype {
            index = index.datatype(datatype);
        }
        let mut builder = SparseVectorParamsBuilder::default().index(index);
        if let Some(modifier) = self.modifier {
            builder = builder.modifier(modifier);
        }
        builder.build()
    }
}

/// Instantiate every spec `duplication_factor` times, as `<name>-<i>` starting from 1.
fn duplicate<S, P: Clone>(
    specs: &[S],
    duplication_factor: u32,
    name: impl Fn(&S) -> &str,
    params: impl Fn(&S) -> P,
) -> BTreeMap<String, P> {
    let mut vectors = BTreeMap::new();
    for spec in specs {
        let (name, params) = (name(spec), params(spec));
        for i in 1..=duplication_factor {
            vectors.insert(format!("{name}-{i}"), params.clone());
        }
    }
    vectors
}

/// Mandatory payload keys (present on every point with deterministic per-id values).
/// Each one is also indexed, so the index path can be cross-checked against a known oracle.
pub const MANDATORY_PAYLOAD_TIMESTAMP_KEY: &str = "mandatory-payload-timestamp";
pub const MANDATORY_PAYLOAD_BOOL_KEY: &str = "mandatory-payload-bool";
pub const MANDATORY_PAYLOAD_KEYWORD_KEY: &str = "mandatory-payload-keyword";
pub const MANDATORY_PAYLOAD_INTEGER_KEY: &str = "mandatory-payload-integer";
pub const MANDATORY_PAYLOAD_FLOAT_KEY: &str = "mandatory-payload-float";
pub const MANDATORY_PAYLOAD_GEO_KEY: &str = "mandatory-payload-geo";
pub const MANDATORY_PAYLOAD_TEXT_KEY: &str = "mandatory-payload-text";
pub const MANDATORY_PAYLOAD_UUID_KEY: &str = "mandatory-payload-uuid";

// Indexed payload keys
pub const KEYWORD_PAYLOAD_KEY: &str = "crasher-payload-keyword";
pub const INTEGER_PAYLOAD_KEY: &str = "crasher-payload-integer";
pub const FLOAT_PAYLOAD_KEY: &str = "crasher-payload-float";
pub const GEO_PAYLOAD_KEY: &str = "crasher-payload-geo";
pub const TEXT_PAYLOAD_KEY: &str = "crasher-payload-text";
pub const BOOL_PAYLOAD_KEY: &str = "crasher-payload-bool";
pub const DATETIME_PAYLOAD_KEY: &str = "crasher-payload-datetime";
pub const UUID_PAYLOAD_KEY: &str = "crasher-payload-uuid";

#[derive(Debug)]
pub struct TestNamedVectors {
    dense: BTreeMap<String, VectorParams>,
    sparse: BTreeMap<String, SparseVectorParams>,
    multi: BTreeMap<String, VectorParams>,
}

impl TestNamedVectors {
    pub fn new(duplication_factor: u32, vec_dim: u32) -> Self {
        let multivector_config = MultiVectorConfig {
            comparator: MultiVectorComparator::MaxSim.into(),
        };
        Self {
            dense: duplicate(
                DENSE_VECTORS,
                duplication_factor,
                |spec| spec.name,
                |spec| spec.builder(vec_dim).build(),
            ),
            sparse: duplicate(
                SPARSE_VECTORS,
                duplication_factor,
                |spec| spec.name,
                SparseVectorSpec::params,
            ),
            multi: duplicate(
                MULTI_DENSE_VECTORS,
                duplication_factor,
                |spec| spec.name,
                |spec| {
                    spec.builder(vec_dim)
                        .multivector_config(multivector_config)
                        .build()
                },
            ),
        }
    }

    pub fn sparse_params(&self) -> HashMap<String, SparseVectorParams> {
        self.sparse.clone().into_iter().collect()
    }

    pub fn dense_params(&self) -> HashMap<String, VectorParams> {
        self.dense.clone().into_iter().collect()
    }

    pub fn multi_dense_params(&self) -> HashMap<String, VectorParams> {
        self.multi.clone().into_iter().collect()
    }

    pub fn sparse_names(&self) -> Vec<String> {
        self.sparse.keys().cloned().collect()
    }

    pub fn dense_names(&self) -> Vec<String> {
        self.dense.keys().cloned().collect()
    }

    pub fn multi_names(&self) -> Vec<String> {
        self.multi.keys().cloned().collect()
    }

    pub fn all_expected_names(&self, only_sparse: bool) -> AHashSet<String> {
        let mut names: AHashSet<String> = self.sparse.keys().cloned().collect();
        if !only_sparse {
            names.extend(self.dense.keys().cloned());
            names.extend(self.multi.keys().cloned());
        }
        names
    }
}

pub fn random_keyword(rng: &mut impl Rng, num_variants: u32) -> String {
    let variant = rng.random_range(0..num_variants);
    format!("keyword_{variant}")
}

const WORDS: [&str; 8] = ["the", "quick", "fox", "jumps", "over", "the", "lazy", "dog"];

pub fn random_sentence(rng: &mut impl Rng, num_variants: u32) -> String {
    let variant = rng.random_range(0..num_variants);
    let words: Vec<_> = WORDS.iter().take(variant as usize).copied().collect();
    words.join(" ")
}

/// 2026-01-01T00:00:00Z
const MANDATORY_TIMESTAMP_BASE_SECS: i64 = 1_767_225_600;

/// Set every mandatory payload key on `payload`, with values that are deterministic in
/// `point_id` so that any indexed-field check can use the value as a per-id oracle.
///
/// Geo deliberately wraps modulo 180/360, so points share lat/lon under a small modulus —
/// duplicates there don't matter for the existence check, and exact-match queries on geo
/// aren't part of the oracle. Float values are id*0.5, exactly representable as f32/f64.
/// UUID is built from `point_id.to_le_bytes()` padded to 16 bytes; unique per id.
/// Timestamps are one second apart per id, starting from a fixed date.
pub fn add_mandatory_payload(payload: &mut Payload, point_id: u64) {
    let timestamp = chrono::DateTime::UNIX_EPOCH
        + chrono::Duration::seconds(MANDATORY_TIMESTAMP_BASE_SECS + point_id as i64);
    payload.insert(
        MANDATORY_PAYLOAD_TIMESTAMP_KEY,
        timestamp.to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
    );
    payload.insert(MANDATORY_PAYLOAD_BOOL_KEY, true);
    payload.insert(MANDATORY_PAYLOAD_KEYWORD_KEY, format!("kw_{point_id}"));
    payload.insert(MANDATORY_PAYLOAD_INTEGER_KEY, point_id as i64);
    payload.insert(MANDATORY_PAYLOAD_FLOAT_KEY, (point_id as f64) * 0.5);

    let lat = (point_id % 180) as f64 - 90.0;
    let lon = (point_id % 360) as f64 - 180.0;
    payload.insert(MANDATORY_PAYLOAD_GEO_KEY, json!({"lat": lat, "lon": lon}));

    payload.insert(
        MANDATORY_PAYLOAD_TEXT_KEY,
        format!("mandatory text {point_id}"),
    );

    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&point_id.to_le_bytes());
    payload.insert(
        MANDATORY_PAYLOAD_UUID_KEY,
        uuid::Uuid::from_bytes(bytes).to_string(),
    );
}

pub fn random_payload(rng: &mut impl Rng, keywords: Option<u32>) -> Payload {
    let mut payload = Payload::new();
    if let Some(keyword_variants) = keywords
        && keyword_variants > 0
    {
        payload.insert(KEYWORD_PAYLOAD_KEY, random_keyword(rng, keyword_variants));
        payload.insert(INTEGER_PAYLOAD_KEY, rng.random_range(0..100));
        payload.insert(FLOAT_PAYLOAD_KEY, rng.random_range(0.0..100.0));
        // create geo payload with random coordinates
        let geo_value = json!({
            "lat": rng.random_range(-90.0..90.0),
            "lon": rng.random_range(-180.0..180.0),
        });
        payload.insert(GEO_PAYLOAD_KEY, geo_value);
        payload.insert(TEXT_PAYLOAD_KEY, random_sentence(rng, keyword_variants));
        payload.insert(BOOL_PAYLOAD_KEY, rng.random_bool(0.5));
        payload.insert(DATETIME_PAYLOAD_KEY, chrono::Utc::now().to_rfc3339());
        payload.insert(UUID_PAYLOAD_KEY, uuid::Uuid::new_v4().to_string());
    }
    payload
}

pub fn random_filter(rng: &mut impl Rng, keywords: Option<u32>) -> Option<Filter> {
    if let Some(keyword_variants) = keywords {
        let mut filter = Filter {
            should: vec![],
            must: vec![],
            must_not: vec![],
            min_should: None,
        };

        filter.must.push(Condition::matches(
            KEYWORD_PAYLOAD_KEY,
            MatchValue::Keyword(random_keyword(rng, keyword_variants)),
        ));
        Some(filter)
    } else {
        None
    }
}

pub fn random_dense_vector(rng: &mut impl Rng, name: &str, dim: u32) -> Vec<f32> {
    let mut res = Vec::with_capacity(dim as usize);
    // uint8 vectors get mapped to integers. If we use regular range it is very possible we get a
    // zeroed vector, which we are asserting should not happen
    if name.contains("uint8") {
        for _ in 0..dim {
            res.push(rng.random_range(1.0..255.0));
        }
    } else {
        for _ in 0..dim {
            res.push(rng.random_range(-10.0..10.0));
        }
    }
    assert!(
        !res.iter().all(|&x| x == 0.0),
        "Zero vector generated {res:?}"
    );
    res
}

/// Between 1 and 4 dense vectors
pub fn random_multi_dense_vector(rng: &mut impl Rng, name: &str, dim: u32) -> Vec<Vec<f32>> {
    let vec_count = rng.random_range(1..5);
    (0..vec_count)
        .map(|_| random_dense_vector(rng, name, dim))
        .collect()
}

pub fn random_sparse_vector(rng: &mut impl Rng, max_size: u32, sparsity: f32) -> Vec<(u32, f32)> {
    let size = rng.random_range(1..=max_size);
    // (index, value)
    let mut pairs = Vec::with_capacity(size as usize);
    for i in 1..=size {
        // probability of skipping a dimension to make the vectors sparse
        let skip = !rng.random_bool(f64::from(sparsity));
        if skip {
            continue;
        }
        // Only positive values are generated to make sure to hit the pruning path.
        pairs.push((i, rng.random_range(0.0..10.0) as f32));
    }
    if pairs.is_empty() {
        // make sure at least one dimension is present
        pairs.push((1, rng.random_range(0.0..10.0) as f32));
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_vectors_are_duplicated_without_collision() {
        let vectors = TestNamedVectors::new(2, 10);
        assert_eq!(vectors.dense_names().len(), 2 * DENSE_VECTORS.len());
        assert_eq!(vectors.multi_names().len(), 2 * MULTI_DENSE_VECTORS.len());
        assert_eq!(vectors.sparse_names().len(), 2 * SPARSE_VECTORS.len());

        let all = vectors.all_expected_names(false);
        let spec_count = DENSE_VECTORS.len() + MULTI_DENSE_VECTORS.len() + SPARSE_VECTORS.len();
        assert_eq!(all.len(), 2 * spec_count);
        assert!(all.contains("dense-vector-mmap-1") && all.contains("dense-vector-mmap-2"));
    }

    #[test]
    fn only_sparse_excludes_dense_names() {
        let vectors = TestNamedVectors::new(1, 10);
        let names = vectors.all_expected_names(true);
        assert_eq!(names.len(), SPARSE_VECTORS.len());
        assert!(names.iter().all(|name| name.starts_with("sparse-")));
    }

    #[test]
    fn idf_vectors_use_the_idf_modifier() {
        for (name, params) in TestNamedVectors::new(1, 10).sparse_params() {
            let expected = name.contains("IDF").then_some(Modifier::Idf as i32);
            assert_eq!(params.modifier, expected, "{name}");
        }
    }
}
