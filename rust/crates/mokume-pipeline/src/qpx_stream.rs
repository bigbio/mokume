use crate::aggregation::FeatureAggregation;
use crate::{
    FeatureToProteinsConfig, InputConfig, IntoParallelIterator, MemoryPlan, MsstatsReader,
    NamedScoreFilterConfig, ParallelIterator, Path, ProteinGroupOrders, QpxFeatureRecord,
    QpxParquetReader, QpxScoreValue, Result, SdrfRawTable, SdrfTable, TransferredFeatures, info,
    invalid_input, tmt, warn,
};
use mokume_io::{GroupSpecificPeptides, GroupSpecificity, ListedChannels};

/// Streams QPX features through `consume`, overlapping the parallelizable
/// decode + flatten work with the serial consumer.
///
/// A background thread reads raw Arrow batches serially (a single Parquet
/// reader cannot be shared) while the calling thread flattens each window with
/// the invocation-scoped Rayon pool. Batches and rows keep reader order, so the
/// floating-point accumulation order is identical to a fully serial pass and
/// the protein matrix stays cell-for-cell identical. The consumer mutates
/// shared state and therefore stays serial on the calling thread.
/// Stream QPX features in file order. With `score`, only rows that pass the
/// named `additional_scores` threshold reach `consume`, and a file without that
/// score is rejected.
pub(crate) fn stream_qpx_features<F>(
    parquet: &Path,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    consume: F,
) -> Result<()>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    stream_selected_qpx_features(parquet, None, memory, score, false, consume)
}

/// [`stream_qpx_features`] without the channels that the SDRF does not list, for
/// a pass before the one that gives the result.
pub(crate) fn stream_prepass_qpx_features<F>(
    parquet: &Path,
    sdrf: Option<&SdrfTable>,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    consume: F,
) -> Result<()>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    stream_listed_features(parquet, sdrf, memory, score, false, consume)?.check(sdrf)
}

pub(crate) fn stream_selected_qpx_features<F>(
    parquet: &Path,
    sdrf: Option<&SdrfTable>,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    with_modifications: bool,
    consume: F,
) -> Result<()>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    stream_listed_features(parquet, sdrf, memory, score, with_modifications, consume)?.finish(sdrf)
}

fn stream_listed_features<F>(
    parquet: &Path,
    sdrf: Option<&SdrfTable>,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    with_modifications: bool,
    mut consume: F,
) -> Result<ListedChannels>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    let mut reader = QpxParquetReader::open(
        parquet,
        memory.qpx_batch_size(),
        score.map(|score| score.name.as_str()),
        false,
        with_modifications,
    )?;
    let mut fixes = QpxFeatureFixes::open(parquet)?;
    let mut channels = ListedChannels::default();
    // Channels are listed before the score filter, so that a listed channel
    // whose features all fail the filter still counts as present.
    stream_qpx_reader(
        &mut reader,
        memory,
        score,
        &mut |feature| channels.keep(feature, sdrf),
        &mut |mut feature| {
            fixes.apply(&mut feature);
            consume(feature)
        },
    )?;
    fixes.log();
    Ok(channels)
}

/// The per-file corrections a QPX feature gets before it reaches a consumer:
/// group specificity (on the stored accessions), then the preferred member
/// order of its protein group.
struct QpxFeatureFixes {
    groups: ProteinGroupOrders,
    specificity: GroupSpecificPeptides,
    by_column: usize,
    by_pepmap: usize,
    without_pepmap: usize,
    shared: usize,
    not_one_group: usize,
    no_mapping: usize,
}

impl QpxFeatureFixes {
    fn open(parquet: &Path) -> Result<Self> {
        Ok(Self {
            groups: ProteinGroupOrders::from_path(parquet)?,
            specificity: GroupSpecificPeptides::from_path(parquet)?,
            by_column: 0,
            by_pepmap: 0,
            without_pepmap: 0,
            shared: 0,
            not_one_group: 0,
            no_mapping: 0,
        })
    }

    fn apply(&mut self, feature: &mut QpxFeatureRecord) {
        let rows = usize::from(feature.row_start);
        match self.specificity.classify(feature, &self.groups) {
            GroupSpecificity::Unchanged => {}
            GroupSpecificity::ByColumn => self.by_column += rows,
            GroupSpecificity::ByPepmap => self.by_pepmap += rows,
            GroupSpecificity::WithoutPepmap => self.without_pepmap += rows,
            GroupSpecificity::Shared => self.shared += rows,
            GroupSpecificity::NotOneGroup => self.not_one_group += rows,
            GroupSpecificity::NoMapping => self.no_mapping += rows,
        }
        if !self.groups.is_identity() {
            feature.protein_accessions = self.groups.resolve(&feature.protein_accessions);
        }
    }

    fn log(&self) {
        if !self.specificity.applies() {
            return;
        }
        let pepmap = self.specificity.pepmap_path();
        info!(
            creator = self.specificity.creator().unwrap_or("none"),
            pepmap = %pepmap.map_or_else(|| "none".to_owned(), |path| path.display().to_string()),
            group_specific_by_column = self.by_column,
            group_specific_by_pepmap = self.by_pepmap,
            group_specific_without_pepmap = self.without_pepmap,
            shared = self.shared,
            not_one_group = self.not_one_group,
            no_mapping = self.no_mapping,
            "QPX feature rows decided by group specificity (QPX unique is true only for a peptide of a one-protein group)"
        );
        if self.no_mapping > 0 {
            warn!(
                rows = self.no_mapping,
                "QPX feature rows of multi-protein groups stay shared: they have no is_group_unique (QPX specification 1.5) and no <prefix>.pepmap.parquet beside the feature file maps their peptides to their group (QPX 1.4.0 writes one for MaxQuant, DIA-NN, FragPipe and Proteome Discoverer)"
            );
        }
    }
}

/// [`stream_qpx_features`] for quantification input: `TransferredFeatures::Drop`
/// skips features without an identification in their run, and a transferred
/// weight keeps them marked as transferred.
fn stream_quant_qpx_features<F>(
    parquet: &Path,
    input: &InputConfig,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    mut consume: F,
) -> Result<()>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    let drop = input.transferred_features == TransferredFeatures::Drop;
    if !drop && input.transferred_weight.is_none() {
        return stream_qpx_features(parquet, memory, score, consume);
    }
    let mut reader = QpxParquetReader::open(
        parquet,
        memory.qpx_batch_size(),
        score.map(|score| score.name.as_str()),
        true,
        false,
    )?;
    let mut fixes = QpxFeatureFixes::open(parquet)?;
    if drop {
        stream_direct_qpx_features(&mut reader, &mut fixes, memory, score, consume)?;
    } else {
        stream_qpx_reader(
            &mut reader,
            memory,
            score,
            &mut |_| true,
            &mut |mut feature| {
                fixes.apply(&mut feature);
                consume(feature)
            },
        )?;
    }
    fixes.log();
    Ok(())
}

fn stream_direct_qpx_features<F>(
    reader: &mut QpxParquetReader,
    fixes: &mut QpxFeatureFixes,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    mut consume: F,
) -> Result<()>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    let mut dropped = 0usize;
    let mut kept = 0usize;
    stream_qpx_reader(
        reader,
        memory,
        score,
        &mut |_| true,
        &mut |mut feature: QpxFeatureRecord| {
            if feature.transferred {
                dropped += 1;
                return Ok(());
            }
            kept += 1;
            fixes.apply(&mut feature);
            consume(feature)
        },
    )?;
    info!(dropped, "dropped transferred QPX features");
    if dropped > 0 && kept == 0 {
        return Err(invalid_input(
            "--transferred-features drop removed all QPX features; check identification_type and id_run_file_name, or use keep",
        ));
    }
    Ok(())
}

/// Streams the features that `keep` accepts and, with `score`, that pass the
/// score filter. `keep` sees every feature, before the filter.
fn stream_qpx_reader<K, F>(
    reader: &mut QpxParquetReader,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    keep: &mut K,
    consume: &mut F,
) -> Result<()>
where
    K: FnMut(&mut QpxFeatureRecord) -> bool,
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    let Some(score) = score else {
        return read_qpx_features(reader, memory, None, &mut |mut feature| {
            if keep(&mut feature) {
                consume(feature)?;
            }
            Ok(())
        })
        .map(|_| ());
    };
    let mut filter = ScoreFilter {
        score,
        seen: 0,
        higher_better: None,
        missing: 0,
        missing_transferred: 0,
    };
    let scored_rows = read_qpx_features(
        reader,
        memory,
        Some(score.name.as_str()),
        &mut |mut feature| {
            if !keep(&mut feature) {
                return Ok(());
            }
            let Some(value) = feature.selected_score else {
                filter.record_missing(&feature);
                return Ok(());
            };
            if filter.passes(value)? {
                consume(feature)?;
            }
            Ok(())
        },
    )?;
    filter.log_missing();
    if filter.seen == 0 {
        return Err(invalid_input(if scored_rows == 0 {
            format!(
                "--filter-score found no non-null values for QPX score `{}`",
                score.name
            )
        } else {
            format!(
                "--filter-score found {scored_rows} rows with QPX score `{}`, but none of them has a measured intensity to filter",
                score.name
            )
        }));
    }
    Ok(())
}

/// `--filter-score` state for one pass: every row carrying the score must agree
/// on its direction.
struct ScoreFilter<'a> {
    score: &'a NamedScoreFilterConfig,
    seen: usize,
    higher_better: Option<bool>,
    missing: usize,
    missing_transferred: usize,
}

impl ScoreFilter<'_> {
    fn record_missing(&mut self, feature: &QpxFeatureRecord) {
        self.missing += usize::from(feature.row_start);
        self.missing_transferred += usize::from(feature.row_start && feature.transferred);
    }

    fn log_missing(&self) {
        if self.missing > 0 {
            info!(
                score = %self.score.name,
                dropped_rows = self.missing,
                transferred_rows = self.missing_transferred,
                "dropped QPX feature rows because the filter score is null"
            );
        }
    }

    fn passes(&mut self, value: QpxScoreValue) -> Result<bool> {
        self.seen += 1;
        if *self.higher_better.get_or_insert(value.higher_better) != value.higher_better {
            return Err(invalid_input(format!(
                "QPX score `{}` has inconsistent higher_better values",
                self.score.name
            )));
        }
        Ok(if value.higher_better {
            value.value >= self.score.threshold
        } else {
            value.value <= self.score.threshold
        })
    }
}

/// Stream the reader's features into `consume`. Returns how many rows carry a
/// non-null `score_name` value (0 without a score).
fn read_qpx_features<F>(
    reader: &mut QpxParquetReader,
    memory: &MemoryPlan,
    score_name: Option<&str>,
    consume: &mut F,
) -> Result<usize>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    if memory.channel_capacity() == 0 {
        stream_qpx_features_synchronously(reader, memory, score_name, consume)
    } else {
        stream_qpx_features_buffered(reader, memory, score_name, consume)
    }
}

fn stream_qpx_features_synchronously<F>(
    reader: &mut QpxParquetReader,
    memory: &MemoryPlan,
    score_name: Option<&str>,
    consume: &mut F,
) -> Result<usize>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    let mut scored_rows = 0;
    while let Some(batch) = reader.next_raw_batch() {
        let (features, scored) = flatten_qpx_batch(&batch?, score_name)?;
        scored_rows += scored;
        for feature in features {
            consume(feature)?;
        }
        memory.check("QPX streaming")?;
    }
    Ok(scored_rows)
}

fn flatten_qpx_batch(
    batch: &mokume_io::RecordBatch,
    score_name: Option<&str>,
) -> Result<(Vec<QpxFeatureRecord>, usize)> {
    match score_name {
        Some(name) => mokume_io::flatten_qpx_batch_with_score(batch, name),
        None => mokume_io::flatten_qpx_batch(batch).map(|records| (records, 0)),
    }
}

fn stream_qpx_features_buffered<F>(
    reader: &mut QpxParquetReader,
    memory: &MemoryPlan,
    score_name: Option<&str>,
    consume: &mut F,
) -> Result<usize>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    let window_size = memory.qpx_window();
    let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Vec<mokume_io::RecordBatch>>>(
        memory.channel_capacity(),
    );

    std::thread::scope(|scope| -> Result<usize> {
        scope.spawn(move || {
            loop {
                let mut window: Vec<mokume_io::RecordBatch> = Vec::with_capacity(window_size);
                for _ in 0..window_size {
                    match reader.next_raw_batch() {
                        Some(Ok(batch)) => window.push(batch),
                        Some(Err(error)) => {
                            let _ = tx.send(Err(error));
                            return;
                        }
                        None => break,
                    }
                }
                if window.is_empty() {
                    return;
                }
                if tx.send(Ok(window)).is_err() {
                    return;
                }
            }
        });

        let result = consume_qpx_windows(&rx, memory, score_name, consume);
        // A consumer or RSS-budget error must drop the receiver before the
        // scoped reader thread is joined. This wakes a sender blocked by the
        // bounded channel instead of deadlocking on scope exit.
        drop(rx);
        result
    })
}

fn consume_qpx_windows<F>(
    receiver: &std::sync::mpsc::Receiver<Result<Vec<mokume_io::RecordBatch>>>,
    memory: &MemoryPlan,
    score_name: Option<&str>,
    consume: &mut F,
) -> Result<usize>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    let mut scored_rows = 0;
    for message in receiver {
        let flattened: Result<Vec<(Vec<QpxFeatureRecord>, usize)>> = message?
            .into_par_iter()
            .map(|batch| flatten_qpx_batch(&batch, score_name))
            .collect();
        for (features, scored) in flattened? {
            scored_rows += scored;
            for feature in features {
                consume(feature)?;
            }
            memory.check("QPX streaming")?;
        }
    }
    Ok(scored_rows)
}

/// Stream input features grouped by source row: all reporter channels of one
/// row, those that the SDRF does not list included.
fn stream_feature_rows<F>(
    input: &InputConfig,
    sdrf: Option<&SdrfTable>,
    memory: &MemoryPlan,
    mut consume_row: F,
) -> Result<()>
where
    F: FnMut(Vec<QpxFeatureRecord>) -> Result<()>,
{
    let mut row = Vec::new();
    stream_every_channel(input, sdrf, memory, None, |feature| {
        if feature.row_start && !row.is_empty() {
            consume_row(std::mem::take(&mut row))?;
        }
        row.push(feature);
        Ok(())
    })?;
    if !row.is_empty() {
        consume_row(row)?;
    }
    Ok(())
}

/// Stream input features through the TMT row corrections, one source row at a
/// time. The processor keeps the skipped channels for the caller to report.
pub(crate) fn stream_tmt_features<F>(
    input: &InputConfig,
    sdrf: Option<&SdrfTable>,
    memory: &MemoryPlan,
    processor: &mut tmt::TmtRowProcessor,
    pass: &str,
    mut consume: F,
) -> Result<()>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    stream_feature_rows(input, sdrf, memory, |row| {
        processor
            .process(row, sdrf)
            .into_iter()
            .try_for_each(&mut consume)
    })?;
    processor.log_pass(pass);
    processor.channels.check(sdrf)
}

/// Stream the normalization pre-pass features, through the TMT row corrections
/// when they are active.
pub(crate) fn stream_prepass_features<F>(
    input: &InputConfig,
    sdrf: Option<&SdrfTable>,
    memory: &MemoryPlan,
    named_score: Option<&NamedScoreFilterConfig>,
    tmt: Option<&mut tmt::TmtRowProcessor>,
    consume: F,
) -> Result<()>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    match tmt {
        Some(processor) => stream_tmt_features(
            input,
            sdrf,
            memory,
            processor,
            "normalization pre-pass",
            consume,
        ),
        None => stream_listed_input(input, sdrf, memory, named_score, consume)?.check(sdrf),
    }
}

/// Build the TMT row processor (and run its pre-pass) when any TMT option is set.
pub(crate) fn build_tmt_processor(
    config: &FeatureToProteinsConfig,
    sdrf: Option<&SdrfTable>,
    raw_sdrf: Option<&SdrfRawTable>,
    memory: &MemoryPlan,
    aggregation: &FeatureAggregation,
) -> Result<Option<tmt::TmtRowProcessor>> {
    if !config.tmt.is_active() {
        return Ok(None);
    }
    let plexes = tmt::TmtPlexes::for_aggregation(
        aggregation,
        sdrf,
        raw_sdrf,
        config.irs.plex_column.as_deref(),
    )?;
    let mut processor =
        tmt::TmtRowProcessor::new(&config.tmt, plexes, config.input.parquet.as_deref())?;
    if processor.needs_prepass() {
        stream_feature_rows(&config.input, sdrf, memory, |row| {
            processor.observe(row, sdrf);
            Ok(())
        })?;
        processor.finish_prepass();
        memory.check("TMT pre-pass")?;
    }
    Ok(Some(processor))
}

/// Stream the channels of the input that the SDRF lists.
pub(crate) fn stream_input_features<F>(
    input: &InputConfig,
    sdrf: Option<&SdrfTable>,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    consume: F,
) -> Result<()>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    stream_listed_input(input, sdrf, memory, score, consume)?.finish(sdrf)
}

fn stream_listed_input<F>(
    input: &InputConfig,
    sdrf: Option<&SdrfTable>,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    mut consume: F,
) -> Result<ListedChannels>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    let mut channels = ListedChannels::default();
    stream_every_channel(input, sdrf, memory, score, |mut feature| {
        if channels.keep(&mut feature, sdrf) {
            consume(feature)?;
        }
        Ok(())
    })?;
    Ok(channels)
}

fn stream_every_channel<F>(
    input: &InputConfig,
    sdrf: Option<&SdrfTable>,
    memory: &MemoryPlan,
    score: Option<&NamedScoreFilterConfig>,
    mut consume: F,
) -> Result<()>
where
    F: FnMut(QpxFeatureRecord) -> Result<()>,
{
    match (&input.parquet, &input.msstats) {
        (Some(parquet), None) => stream_quant_qpx_features(parquet, input, memory, score, consume),
        (None, Some(msstats)) => {
            let sdrf = sdrf.ok_or_else(|| invalid_input("MSstats input requires --sdrf option"))?;
            for (index, feature) in MsstatsReader::open(msstats, sdrf)?.enumerate() {
                consume(feature?)?;
                if index % 4096 == 0 {
                    memory.check("MSstats streaming")?;
                }
            }
            Ok(())
        }
        _ => Err(invalid_input(
            "provide exactly one feature input: --parquet or --msstats",
        )),
    }
}
