use crate::crasher_error::CrasherError;
use crate::generators::{
    BOOL_PAYLOAD_KEY, DATETIME_PAYLOAD_KEY, FLOAT_PAYLOAD_KEY, GEO_PAYLOAD_KEY,
    INTEGER_PAYLOAD_KEY, KEYWORD_PAYLOAD_KEY, MANDATORY_PAYLOAD_BOOL_KEY,
    MANDATORY_PAYLOAD_FLOAT_KEY, MANDATORY_PAYLOAD_GEO_KEY, MANDATORY_PAYLOAD_INTEGER_KEY,
    MANDATORY_PAYLOAD_KEYWORD_KEY, MANDATORY_PAYLOAD_TEXT_KEY, MANDATORY_PAYLOAD_TIMESTAMP_KEY,
    MANDATORY_PAYLOAD_UUID_KEY, TEXT_PAYLOAD_KEY, UUID_PAYLOAD_KEY,
};
use qdrant_client::Qdrant;
use qdrant_client::qdrant::payload_index_params::IndexParams;
use qdrant_client::qdrant::{
    BoolIndexParamsBuilder, CreateFieldIndexCollectionBuilder, DatetimeIndexParamsBuilder,
    FieldType, FloatIndexParamsBuilder, GeoIndexParamsBuilder, IntegerIndexParamsBuilder,
    KeywordIndexParamsBuilder, TextIndexParamsBuilder, TokenizerType, UuidIndexParamsBuilder,
};

/// A payload key and the type of its index
pub struct IndexedField {
    pub key: &'static str,
    field_type: FieldType,
}

const fn field(key: &'static str, field_type: FieldType) -> IndexedField {
    IndexedField { key, field_type }
}

/// Indexed payload keys set together on a point during the set payload phase
pub const INDEXED_FIELDS: &[IndexedField] = &[
    field(KEYWORD_PAYLOAD_KEY, FieldType::Keyword),
    field(INTEGER_PAYLOAD_KEY, FieldType::Integer),
    field(FLOAT_PAYLOAD_KEY, FieldType::Float),
    field(GEO_PAYLOAD_KEY, FieldType::Geo),
    field(TEXT_PAYLOAD_KEY, FieldType::Text),
    field(BOOL_PAYLOAD_KEY, FieldType::Bool),
    field(DATETIME_PAYLOAD_KEY, FieldType::Datetime),
    field(UUID_PAYLOAD_KEY, FieldType::Uuid),
];

/// Indexed payload keys set on every inserted point by `add_mandatory_payload`
pub const MANDATORY_INDEXED_FIELDS: &[IndexedField] = &[
    field(MANDATORY_PAYLOAD_TIMESTAMP_KEY, FieldType::Datetime),
    field(MANDATORY_PAYLOAD_BOOL_KEY, FieldType::Bool),
    field(MANDATORY_PAYLOAD_KEYWORD_KEY, FieldType::Keyword),
    field(MANDATORY_PAYLOAD_INTEGER_KEY, FieldType::Integer),
    field(MANDATORY_PAYLOAD_FLOAT_KEY, FieldType::Float),
    field(MANDATORY_PAYLOAD_GEO_KEY, FieldType::Geo),
    field(MANDATORY_PAYLOAD_TEXT_KEY, FieldType::Text),
    field(MANDATORY_PAYLOAD_UUID_KEY, FieldType::Uuid),
];

/// Index parameters used for every field of the given type
fn index_params(field_type: FieldType) -> IndexParams {
    match field_type {
        FieldType::Keyword => KeywordIndexParamsBuilder::default()
            .is_tenant(true)
            .on_disk(true)
            .into(),
        FieldType::Integer => IntegerIndexParamsBuilder::new(true, true)
            .is_principal(true)
            .on_disk(true)
            .into(),
        FieldType::Float => FloatIndexParamsBuilder::default()
            .is_principal(true)
            .on_disk(true)
            .into(),
        FieldType::Geo => GeoIndexParamsBuilder::default().on_disk(true).into(),
        FieldType::Text => TextIndexParamsBuilder::new(TokenizerType::Multilingual)
            .ascii_folding(true)
            .snowball_stemmer("english".to_string())
            .stopwords_language("english".to_string())
            .phrase_matching(true)
            .on_disk(true)
            .into(),
        FieldType::Bool => BoolIndexParamsBuilder::default().on_disk(true).into(),
        FieldType::Datetime => DatetimeIndexParamsBuilder::default()
            .is_principal(true)
            .on_disk(true)
            .into(),
        FieldType::Uuid => UuidIndexParamsBuilder::default()
            .is_tenant(true)
            .on_disk(true)
            .into(),
    }
}

/// Create all payload indexes (blocking)
pub async fn create_payload_indexes(
    client: &Qdrant,
    collection_name: &str,
) -> Result<(), CrasherError> {
    for IndexedField { key, field_type } in INDEXED_FIELDS.iter().chain(MANDATORY_INDEXED_FIELDS) {
        client
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(collection_name, *key, *field_type)
                    .field_index_params(index_params(*field_type))
                    .wait(true),
            )
            .await?;
    }
    Ok(())
}
