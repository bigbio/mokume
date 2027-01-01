mod channels;
pub mod feature_mapping;
mod group_specificity;
pub mod localization;
pub mod msstats;
mod output_file;
mod output_paths;
pub mod peptide_parquet;
mod provenance;
pub mod psm;
pub mod qpx;
pub mod sdrf;
pub mod sites;

pub use arrow::record_batch::RecordBatch;
pub use channels::ListedChannels;
pub use feature_mapping::{
    QpxFeatureProteinGroup, QpxFeatureProteinGroupReader, flatten_feature_protein_groups,
};
pub use group_specificity::{GroupSpecificPeptides, GroupSpecificity};
pub use localization::{
    LocalizationCounts, LocalizedSite, ModificationTargets, read_localized_sites,
};
pub use msstats::MsstatsReader;
pub use output_file::PendingOutput;
pub use output_paths::check_output_paths;
pub use peptide_parquet::{
    PeptideParquetLayout, PeptideParquetRow, PeptideParquetWriter, RawPeptideRowRef,
    visit_peptide_parquet,
};
pub use provenance::reject_isotope_corrected;
pub use psm::{QpxPsmParquetReader, QpxPsmRecord, flatten_psm_batch};
pub use qpx::{
    QpxFeatureRecord, QpxIntensityEntry, QpxParquetReader, QpxScoreValue, SOLVER_RESIDUE_FRACTION,
    ScanMeasures, flatten_qpx_batch, flatten_qpx_batch_with_score,
};
pub use sdrf::{
    SdrfLookupCache, SdrfRawTable, SdrfRecord, SdrfTable, SharedSourceName, normalize_file_key,
    normalize_label_key,
};
pub use sites::{SITE_COLUMNS, SiteRow, write_site_parquet};

pub const DEFAULT_QPX_BATCH_SIZE: usize = 65_536;

mod protein_groups;
pub use protein_groups::{ProteinGroupOrders, parse_protein_accession};

mod run;

#[cfg(test)]
mod tests;
