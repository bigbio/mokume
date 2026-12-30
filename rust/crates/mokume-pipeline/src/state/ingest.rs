use crate::accessions::{
    matches_protein_contaminant, peptide_key, protein_group_name, register_id,
    register_loading_context, run_qc_key, sample_name, sdrf_record, strip_contaminant_members,
};
use crate::aggregation::{FeatureAggregation, IntensityFactors};
use crate::exports::{IntermediateExports, IntermediateMeasurement};
use crate::from_peptides::PibaqDigest;
use crate::normalization_factors::{
    has_removed_accession, passes_feature_filter, sample_condition,
};
use crate::state::{
    ContextualIds, FeatureToProteinState, IngestBatch, IngestRecord, PeptideIndex, RowRuns,
};
use crate::technical_replicates::{ReplicatedSamples, TechnicalReplicate};
use crate::validation::fails_protein_fdr;
use crate::{
    FeatureToProteinsConfig, FilterConfig, HashMap, HashSet, QpxFeatureRecord, QuantMethod, Result,
    RunId, SdrfLookupCache, SdrfRawTable, SdrfRecord, SdrfTable, SharedPeptides, StringIdRegistry,
    filters, invalid_input,
};

impl FeatureToProteinState {
    pub(crate) fn new(
        config: &FeatureToProteinsConfig,
        sdrf: Option<&SdrfTable>,
        raw_sdrf: Option<&SdrfRawTable>,
        pibaq_digest: Option<PibaqDigest>,
        run_mode: bool,
    ) -> Result<Self> {
        let export_rows = IntermediateExports::new(config, run_mode);
        let aggregation = FeatureAggregation::from_config(config, sdrf, raw_sdrf, pibaq_digest)?;
        let replicated_samples =
            if !run_mode && (aggregation.uses_replicate_maxima() || export_rows.has_peptides()) {
                ReplicatedSamples::new(sdrf)
            } else {
                ReplicatedSamples::default()
            };
        Ok(Self {
            proteins: StringIdRegistry::new(),
            peptides: StringIdRegistry::new(),
            canonical_peptides: StringIdRegistry::new(),
            conditions: StringIdRegistry::new(),
            loading_contexts: HashMap::new(),
            contextual: ContextualIds::default(),
            samples: StringIdRegistry::new(),
            index: PeptideIndex::default(),
            export_rows,
            aggregation,
            replicated_samples,
            accepted_features: 0,
            accepted_measurements: 0,
            remove_protein_ids: HashSet::new(),
            low_frequency: None,
            keep_shared_peptides: config.shared_peptides == SharedPeptides::Razor,
            peptide_filters: None,
            protein_fdr_allowed: None,
            run_qc_excluded_runs: HashSet::new(),
            excluded_sequence_regexes: Vec::new(),
            quantile_bounds: HashMap::new(),
            cv_dropped: HashSet::new(),
            replicate_agreement_wipes_all: false,
            feature_rows: 0,
            vref_runs: (config.quantification == QuantMethod::VrefMedian).then(|| RowRuns {
                names: StringIdRegistry::new(),
                current: RunId(0),
            }),
        })
    }

    /// Ingest one feature. With `deferred`, the accepted feature's ids are
    /// appended there for [`ingest_features`]'s pipeline threads instead of
    /// being applied to the peptide index and the aggregation here.
    pub(crate) fn ingest(
        &mut self,
        feature: &QpxFeatureRecord,
        sdrf: Option<&mut SdrfLookupCache<'_>>,
        filtering: FilterConfig,
        intensity_factors: Option<&IntensityFactors>,
        deferred: Option<&mut IngestBatch>,
    ) -> Result<()> {
        self.feature_rows += u64::from(feature.row_start);
        if let Some(runs) = &mut self.vref_runs {
            runs.enter(feature)?;
        }
        // A replicate agreement threshold above one drops every feature
        // because the filter runs on one sample at a time.
        if self.replicate_agreement_wipes_all {
            return Ok(());
        }
        let Some((protein_group, cv_group)) = self.ingest_protein_group(feature, filtering) else {
            return Ok(());
        };
        let sdrf_record = sdrf_record(feature, sdrf)?;
        let sample_name = sample_name(feature, sdrf_record);
        if !self.passes_ingest_group_filters(feature, sdrf_record, &sample_name, cv_group) {
            return Ok(());
        }
        let record = self.register_ingest_record(
            feature,
            sdrf_record,
            &sample_name,
            &protein_group,
            intensity_factors,
        )?;
        let measurement = IntermediateMeasurement {
            protein: record.protein,
            sample: record.sample,
            peptide: record.peptide,
            canonical: record.canonical,
            intensity: record.intensity,
            protein_name: &protein_group,
            peptide_canonical: &feature.sequence,
            sample_name: &sample_name,
            run_file_name: &feature.run_file_name,
            sdrf_record,
        };
        self.accept_ingest_record(record, feature, measurement, intensity_factors, deferred)
    }

    fn ingest_protein_group(
        &self,
        feature: &QpxFeatureRecord,
        filtering: FilterConfig,
    ) -> Option<(String, Option<String>)> {
        let keep_shared = self.keep_shared_peptides || self.aggregation.keeps_shared_peptides();
        if !passes_feature_filter(feature, filtering, keep_shared) {
            return None;
        }

        let protein_group = protein_group_name(&feature.protein_accessions)?;
        // The CV pre-pass keys groups by the name before the twin and
        // contaminant-member rewrites below.
        let cv_group = (!self.cv_dropped.is_empty()).then(|| protein_group.clone());
        // Screen the parsed protein-group name with the configured contaminant
        // patterns using case-insensitive substring matching. Use the standard
        // `is_contaminant` rule when the defaults are in effect.
        let contaminant_patterns: &[String] = self
            .peptide_filters
            .as_ref()
            .map_or(&[], |config| &config.protein.contaminant_patterns);
        let protein_group = if filtering.remove_contaminants {
            self.aggregation
                .resolve_contaminant_twins(&protein_group)
                .unwrap_or(protein_group)
        } else {
            protein_group
        };
        if self.rejects_protein_group(
            feature,
            &protein_group,
            filtering.remove_contaminants,
            contaminant_patterns,
        ) {
            return None;
        }
        let protein_group = if filtering.remove_contaminants {
            strip_contaminant_members(&protein_group, contaminant_patterns).unwrap_or(protein_group)
        } else {
            protein_group
        };
        if has_removed_accession(&feature.protein_accessions, &self.remove_protein_ids) {
            return None;
        }
        // Opt-in per-row preprocessing filters run after the load-time filters
        // and before the per-`(protein, sample)` unique-peptide gate.
        if !self.passes_peptide_filter_pipeline(feature) {
            return None;
        }

        Some((protein_group, cv_group))
    }

    fn passes_ingest_group_filters(
        &self,
        feature: &QpxFeatureRecord,
        sdrf_record: Option<&SdrfRecord>,
        sample_name: &str,
        cv_group: Option<String>,
    ) -> bool {
        // Run-QC rejects individual technical replicates within each sample.
        if !self.run_qc_excluded_runs.is_empty()
            && self.run_qc_excluded_runs.contains(&run_qc_key(
                feature,
                sdrf_record,
                sample_name.to_owned(),
            ))
        {
            return false;
        }
        // Drop cells whose raw intensities exceed the within-sample CV cutoff.
        // The pre-pass applies the `min_unique` gate and computes CV before
        // quantile and per-row peptide filters.
        if cv_group.is_some_and(|group| {
            self.cv_dropped
                .contains(&(sample_name.to_owned(), group, feature.sequence.clone()))
        }) {
            return false;
        }
        // Drop raw intensities outside the inclusive sample quantile bounds.
        // The bounds use the `min_unique`-gated rows. The export gate counts
        // canonical peptides again after filtering.
        if let Some(&(lower, upper)) = self.quantile_bounds.get(sample_name)
            && !(feature.intensity >= lower && feature.intensity <= upper)
        {
            return false;
        }
        true
    }

    fn register_ingest_record(
        &mut self,
        feature: &QpxFeatureRecord,
        sdrf_record: Option<&SdrfRecord>,
        sample_name: &str,
        protein_group: &str,
        intensity_factors: Option<&IntensityFactors>,
    ) -> Result<IngestRecord> {
        let sample = register_id(&mut self.samples, sample_name, "sample")?;
        let base_peptide = register_id(&mut self.peptides, &peptide_key(feature), "peptide")?;
        let canonical_peptide = register_id(
            &mut self.canonical_peptides,
            &feature.sequence,
            "canonical peptide",
        )?;
        let context = if self.aggregation.preserves_loading_rows() {
            let biological_replicate = sdrf_record
                .and_then(|record| record.biological_replicate)
                .unwrap_or(1);
            let condition = sample_condition(sample_name, sdrf_record);
            let condition_id = self
                .conditions
                .get_or_insert(&condition)
                .ok_or_else(|| invalid_input("condition id registry overflow"))?;
            Some(register_loading_context(
                &mut self.loading_contexts,
                (biological_replicate, condition_id),
            )?)
        } else {
            None
        };
        let protein = register_id(&mut self.proteins, protein_group, "protein")?;
        let intensity = intensity_factors.map_or(feature.intensity, |factors| {
            factors.normalize(feature.intensity, sample_name, &feature.run_file_name)
        });
        Ok(IngestRecord {
            protein,
            sample,
            peptide: base_peptide,
            canonical: canonical_peptide,
            contextual_canonical: canonical_peptide,
            species: base_peptide,
            context,
            intensity,
            transferred: feature.transferred,
            row: self.feature_rows,
            run: self.row_run(),
            measures: feature.measures,
        })
    }

    /// Run of the current source row, which only vref-median tracks.
    fn row_run(&self) -> RunId {
        self.vref_runs
            .as_ref()
            .map_or(RunId(0), |runs| runs.current)
    }

    fn accept_ingest_record(
        &mut self,
        mut record: IngestRecord,
        feature: &QpxFeatureRecord,
        measurement: IntermediateMeasurement<'_>,
        intensity_factors: Option<&IntensityFactors>,
        deferred: Option<&mut IngestBatch>,
    ) -> Result<()> {
        let contextual = self.aggregation.preserves_contextual_canonical_rows();
        let replicate = self.replicated_samples.replicate(
            measurement.sample_name,
            measurement
                .sdrf_record
                .and_then(|record| record.technical_replicate),
        );
        self.export_measurement(
            &mut record,
            measurement,
            feature.intensity,
            intensity_factors,
            deferred.is_some(),
            replicate,
        )?;
        if let Some(batch) = deferred {
            batch.push(record, replicate);
        } else {
            self.index.add(&record, contextual);
            let data_file = measurement
                .sdrf_record
                .map_or("", |record| record.data_file.as_str());
            let label = measurement
                .sdrf_record
                .and_then(|record| record.label.as_deref());
            self.aggregation.push(record.measurement(
                &feature.sequence,
                measurement.sample_name,
                data_file,
                label,
                replicate,
            ))?;
        }
        if let Some(tracker) = &mut self.low_frequency {
            tracker.observe(measurement.protein_name, &feature.sequence, record.sample);
        }
        self.accepted_measurements += 1;
        self.accepted_features += 1;
        Ok(())
    }

    fn export_measurement(
        &mut self,
        record: &mut IngestRecord,
        measurement: IntermediateMeasurement<'_>,
        raw_intensity: f64,
        intensity_factors: Option<&IntensityFactors>,
        deferred: bool,
        replicate: Option<TechnicalReplicate>,
    ) -> Result<()> {
        // Exports need contextual ion ids before the deferred aggregation worker.
        if !deferred || self.export_rows.has_peptides() {
            self.contextual.resolve(
                record,
                self.aggregation.preserves_contextual_canonical_rows(),
            )?;
        }
        self.export_rows.push(
            IntermediateMeasurement {
                peptide: record.peptide,
                ..measurement
            },
            raw_intensity,
            intensity_factors,
            replicate,
        )
    }

    fn rejects_protein_group(
        &self,
        feature: &QpxFeatureRecord,
        protein_group: &str,
        remove_contaminants: bool,
        contaminant_patterns: &[String],
    ) -> bool {
        (remove_contaminants && matches_protein_contaminant(protein_group, contaminant_patterns))
            || self.fails_protein_fdr(feature)
    }

    fn fails_protein_fdr(&self, feature: &QpxFeatureRecord) -> bool {
        fails_protein_fdr(
            self.protein_fdr_allowed.as_ref(),
            &feature.protein_accessions,
        )
    }

    /// Apply the opt-in `features2peptides` per-row preprocessing filters
    /// for intensity, length, charge, modifications and missed cleavages.
    /// Returns `true` when all active filters pass.
    fn passes_peptide_filter_pipeline(&self, feature: &QpxFeatureRecord) -> bool {
        let Some(config) = &self.peptide_filters else {
            return true;
        };
        // MinIntensityFilter: `remove_zero_intensity` forces a 1e-10 floor even
        // when `min_intensity` is 0. Compare with the raw intensity.
        let min_intensity = filters::effective_min_intensity(
            config.intensity.min_intensity,
            config.intensity.remove_zero_intensity,
        );
        if feature.intensity < min_intensity {
            return false;
        }
        // PeptideLengthFilter on the canonical (modification-stripped) sequence.
        let length = filters::canonical_aa_length(&feature.sequence);
        if length < config.peptide.min_peptide_length || length > config.peptide.max_peptide_length
        {
            return false;
        }
        // ChargeStateFilter.
        if let Some(allowed) = &config.peptide.allowed_charge_states
            && !filters::charge_is_allowed(feature.charge, allowed)
        {
            return false;
        }
        // ModificationFilter, matched against the modified sequence.
        if filters::peptide_has_excluded_modification(
            &feature.peptidoform,
            feature.modifications.as_deref(),
            &config.peptide.exclude_modifications,
        ) {
            return false;
        }
        // MissedCleavageFilter (trypsin), on the canonical sequence.
        if let Some(max) = config.peptide.max_missed_cleavages
            && filters::trypsin_missed_cleavages(&feature.sequence) > max
        {
            return false;
        }
        if let Some(threshold) = config.peptide.fdr_threshold
            && !feature
                .peptide_qvalue
                .is_some_and(|qvalue| qvalue.is_finite() && qvalue <= threshold)
        {
            return false;
        }
        // Drop canonical sequences matching any compiled exclusion pattern.
        !filters::sequence_matches_excluded(&feature.sequence, &self.excluded_sequence_regexes)
    }
}

impl RowRuns {
    /// vref-median centres the reporter channels of one PSM, which share a run;
    /// a label-free row lists one intensity per run instead.
    fn enter(&mut self, feature: &QpxFeatureRecord) -> Result<()> {
        let run = feature.run_file_name.as_str();
        if feature.row_start {
            self.current = register_id(&mut self.names, run, "run")?;
        } else if self.names.resolve(self.current) != Some(run) {
            return Err(invalid_input(
                "vref-median needs isobaric rows whose channels share one run; the input has \
                 rows with intensities from several runs",
            ));
        }
        Ok(())
    }
}
