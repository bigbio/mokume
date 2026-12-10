use crate::{
    BTreeMap, BTreeSet, HashMap, HashSet, IrsConfig, Result, SdrfRawTable, SdrfTable, info,
    invalid_input, warn,
};

pub(crate) fn sample_plex(sample_name: &str) -> String {
    if let Some(mixture) = sample_name.split('_').find(|part| {
        part.to_ascii_lowercase()
            .strip_prefix("mixture")
            .is_some_and(|suffix| {
                !suffix.is_empty() && suffix.chars().all(|character| character.is_ascii_digit())
            })
    }) {
        return mixture.to_ascii_lowercase();
    }
    let Some((prefix, suffix)) = sample_name.rsplit_once('_') else {
        return "plex1".to_owned();
    };
    let channel = suffix.strip_suffix(['N', 'C', 'n', 'c']).unwrap_or(suffix);
    if !channel.is_empty()
        && channel.chars().all(|character| character.is_ascii_digit())
        && !prefix.is_empty()
    {
        prefix.to_owned()
    } else {
        "plex1".to_owned()
    }
}

pub(crate) fn sample_to_plex(sdrf: &SdrfTable) -> HashMap<String, String> {
    sdrf.records()
        .iter()
        .map(|record| {
            (
                record.sample_accession.clone(),
                sample_plex(&record.sample_accession),
            )
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlexSource {
    Column,
    DataFiles,
    SourceName,
}

/// Sample -> plex map and the sorted distinct plexes used by IRS.
pub(crate) fn resolve_irs_plexes(
    sdrf: &SdrfTable,
    raw_sdrf: &SdrfRawTable,
    config: &IrsConfig,
) -> Result<(HashMap<String, String>, Vec<String>)> {
    let (sample_to_plex, plex_source) =
        derive_sample_plexes(sdrf, Some(raw_sdrf), config.plex_column.as_deref())?;
    let mut plexes = sample_to_plex.values().cloned().collect::<Vec<_>>();
    plexes.sort();
    plexes.dedup();
    if plexes.is_empty() {
        return Err(invalid_input(
            "IRS normalization found no plex assignments in the SDRF",
        ));
    }
    if plexes.len() == 1 {
        let partitions = data_file_partitions(sdrf);
        if partitions > 1 {
            return Err(invalid_input(format!(
                "IRS found one plex ({plex_source:?}) but the SDRF data files split the channels into {partitions} groups"
            )));
        }
        warn!("IRS found a single plex: scaling factors are 1, only reference removal applies");
    }
    Ok((sample_to_plex, plexes))
}

/// Sample -> plex: SDRF column, else shared data files, else legacy source-name rule.
pub(crate) fn derive_sample_plexes(
    sdrf: &SdrfTable,
    raw_sdrf: Option<&SdrfRawTable>,
    plex_column: Option<&str>,
) -> Result<(HashMap<String, String>, PlexSource)> {
    let (plexes, source) = if let Some(column) = plex_column {
        let raw = raw_sdrf.ok_or_else(|| {
            invalid_input("--irs-plex-column requires readable raw SDRF metadata")
        })?;
        (plexes_from_column(raw, column)?, PlexSource::Column)
    } else if let Some(plexes) = plexes_from_data_files(sdrf) {
        (plexes, PlexSource::DataFiles)
    } else {
        (sample_to_plex(sdrf), PlexSource::SourceName)
    };
    let mut channels = BTreeMap::<&str, usize>::new();
    for plex in plexes.values() {
        *channels.entry(plex.as_str()).or_default() += 1;
    }
    info!(
        plexes = channels.len(),
        source = ?source,
        channels_per_plex = ?channels,
        "TMT plex assignment"
    );
    Ok((plexes, source))
}

fn plexes_from_column(raw: &SdrfRawTable, column: &str) -> Result<HashMap<String, String>> {
    let requested = column.trim().to_ascii_lowercase();
    let value_col = raw.column_index(&requested).ok_or_else(|| {
        invalid_input(format!(
            "IRS plex column `{column}` was not found; available columns: {}",
            raw.headers().join(", ")
        ))
    })?;
    let sample_col = raw
        .column_index("source name")
        .ok_or_else(|| invalid_input("--irs-plex-column requires a `source name` column"))?;
    let mut plexes = HashMap::<String, String>::new();
    for row in 0..raw.row_count() {
        let sample = raw.cell(row, sample_col).trim();
        let plex = raw.cell(row, value_col).trim();
        if sample.is_empty() || plex.is_empty() {
            continue;
        }
        if let Some(previous) = plexes.insert(sample.to_owned(), plex.to_owned())
            && previous != plex
        {
            return Err(invalid_input(format!(
                "sample `{sample}` has more than one value in plex column `{column}`"
            )));
        }
    }
    if plexes.is_empty() {
        return Err(invalid_input(format!(
            "IRS plex column `{column}` is empty"
        )));
    }
    Ok(plexes)
}

/// Samples with the same data-file set share a plex; `None` if not multiplexed.
fn plexes_from_data_files(sdrf: &SdrfTable) -> Option<HashMap<String, String>> {
    let mut files_by_sample = BTreeMap::<&str, BTreeSet<String>>::new();
    let mut samples_by_file = HashMap::<String, HashSet<&str>>::new();
    for record in sdrf.records() {
        let file = mokume_io::normalize_file_key(&record.data_file);
        if file.is_empty() {
            continue;
        }
        files_by_sample
            .entry(record.sample_accession.as_str())
            .or_default()
            .insert(file.clone());
        samples_by_file
            .entry(file)
            .or_default()
            .insert(record.sample_accession.as_str());
    }
    if !samples_by_file.values().any(|samples| samples.len() > 1) {
        return None;
    }
    let mut members = BTreeMap::<&BTreeSet<String>, Vec<&str>>::new();
    for (sample, files) in &files_by_sample {
        members.entry(files).or_default().push(sample);
    }
    // Keep the legacy source-name prefix as the plex id when it is unambiguous.
    let legacy = members
        .values()
        .map(|samples| {
            let prefixes = samples
                .iter()
                .map(|sample| sample_plex(sample))
                .collect::<BTreeSet<_>>();
            (prefixes.len() == 1).then(|| prefixes.into_iter().next().unwrap_or_default())
        })
        .collect::<Option<Vec<_>>>()
        .filter(|names| names.iter().collect::<HashSet<_>>().len() == names.len());
    let mut plexes = HashMap::new();
    for (index, samples) in members.values().enumerate() {
        let plex = legacy.as_ref().map_or_else(
            || format!("plex{}", index + 1),
            |names| names[index].clone(),
        );
        for sample in samples {
            plexes.insert((*sample).to_owned(), plex.clone());
        }
    }
    Some(plexes)
}

/// The plex of each channel for ratio quantification, keyed by data file and
/// `source name`: a name reused in several plexes, such as the samples of a
/// label swap or a reference shared by several experiments, gets the plex of
/// each of its runs.
#[derive(Debug, Default)]
pub(crate) struct RunPlexes {
    names: Vec<String>,
    by_file: HashMap<String, HashMap<String, u32>>,
}

impl RunPlexes {
    pub(crate) fn new(assignments: HashMap<(String, String), String>) -> Self {
        let mut names = assignments.values().cloned().collect::<Vec<_>>();
        names.sort();
        names.dedup();
        let ids = names
            .iter()
            .enumerate()
            .map(|(id, name)| (name.as_str(), id as u32))
            .collect::<HashMap<_, _>>();
        let mut by_file = HashMap::<String, HashMap<String, u32>>::new();
        for ((file, sample), plex) in &assignments {
            by_file
                .entry(file.clone())
                .or_default()
                .insert(sample.clone(), ids[plex.as_str()]);
        }
        Self { names, by_file }
    }

    /// The plex of `sample` in the data file whose
    /// [`mokume_io::normalize_file_key`] is `file_key`.
    pub(crate) fn plex(&self, file_key: &str, sample: &str) -> Option<u32> {
        self.by_file.get(file_key)?.get(sample).copied()
    }

    pub(crate) fn name(&self, plex: u32) -> &str {
        &self.names[plex as usize]
    }
}

/// Channel -> plex for ratio quantification: SDRF column, else data files
/// with the same channels, else the legacy source-name rule.
pub(crate) fn derive_run_plexes(
    sdrf: &SdrfTable,
    raw_sdrf: &SdrfRawTable,
    plex_column: Option<&str>,
) -> Result<RunPlexes> {
    let (assignments, source) = if let Some(column) = plex_column {
        (
            run_plexes_from_column(raw_sdrf, column)?,
            PlexSource::Column,
        )
    } else if let Some(assignments) = run_plexes_from_data_files(sdrf) {
        (assignments, PlexSource::DataFiles)
    } else {
        (run_plexes_from_source_names(sdrf), PlexSource::SourceName)
    };
    let mut samples = BTreeMap::<&str, BTreeSet<&str>>::new();
    for ((_, sample), plex) in &assignments {
        samples
            .entry(plex.as_str())
            .or_default()
            .insert(sample.as_str());
    }
    let channels = samples
        .iter()
        .map(|(plex, samples)| (*plex, samples.len()))
        .collect::<BTreeMap<_, _>>();
    info!(
        plexes = channels.len(),
        source = ?source,
        channels_per_plex = ?channels,
        "Ratio plex assignment"
    );
    Ok(RunPlexes::new(assignments))
}

/// SDRF columns that name a row's data file, in the order the SDRF reader
/// prefers them.
const DATA_FILE_COLUMNS: [&str; 5] = [
    "comment[data file]",
    "comment[raw file]",
    "data file",
    "comment[file uri]",
    "comment[associated file uri]",
];

/// Each row's value in `column`; rows with an empty value get no plex.
fn run_plexes_from_column(
    raw: &SdrfRawTable,
    column: &str,
) -> Result<HashMap<(String, String), String>> {
    let requested = column.trim().to_ascii_lowercase();
    let value_col = raw.column_index(&requested).ok_or_else(|| {
        invalid_input(format!(
            "IRS plex column `{column}` was not found; available columns: {}",
            raw.headers().join(", ")
        ))
    })?;
    let sample_col = raw
        .column_index("source name")
        .ok_or_else(|| invalid_input("--irs-plex-column requires a `source name` column"))?;
    let file_col = DATA_FILE_COLUMNS
        .iter()
        .find_map(|name| raw.column_index(name))
        .ok_or_else(|| invalid_input("--irs-plex-column requires a `comment[data file]` column"))?;
    let mut plexes = HashMap::<(String, String), String>::new();
    for row in 0..raw.row_count() {
        let sample = raw.cell(row, sample_col).trim();
        let file = raw.cell(row, file_col).trim();
        let plex = raw.cell(row, value_col).trim();
        if sample.is_empty() || plex.is_empty() {
            continue;
        }
        let key = (mokume_io::normalize_file_key(file), sample.to_owned());
        if let Some(previous) = plexes.insert(key, plex.to_owned())
            && previous != plex
        {
            return Err(invalid_input(format!(
                "sample `{sample}` in data file `{file}` has more than one value in plex column `{column}`"
            )));
        }
    }
    if plexes.is_empty() {
        return Err(invalid_input(format!(
            "IRS plex column `{column}` is empty"
        )));
    }
    Ok(plexes)
}

/// The channels, (`source name`, label) pairs, of each data file.
type FileChannels<'a> = BTreeMap<String, BTreeSet<(&'a str, String)>>;

fn channels_by_file(sdrf: &SdrfTable) -> FileChannels<'_> {
    let mut channels = FileChannels::new();
    for record in sdrf.records() {
        let file = mokume_io::normalize_file_key(&record.data_file);
        if file.is_empty() {
            continue;
        }
        let label = record
            .label
            .as_deref()
            .map(mokume_io::normalize_label_key)
            .unwrap_or_default();
        channels
            .entry(file)
            .or_default()
            .insert((record.sample_accession.as_str(), label));
    }
    channels
}

/// Data files with the same channels form one plex, so fractions of one
/// experiment share it while the runs of a label swap, and experiments that
/// share only a reference name, do not. `None` if no data file holds more
/// than one sample.
fn run_plexes_from_data_files(sdrf: &SdrfTable) -> Option<HashMap<(String, String), String>> {
    let channels_by_file = channels_by_file(sdrf);
    let multiplexed = channels_by_file.values().any(|channels| {
        channels
            .iter()
            .map(|(sample, _)| sample)
            .collect::<HashSet<_>>()
            .len()
            > 1
    });
    if !multiplexed {
        return None;
    }
    let mut files_by_channels = BTreeMap::<&BTreeSet<(&str, String)>, Vec<&str>>::new();
    for (file, channels) in &channels_by_file {
        files_by_channels.entry(channels).or_default().push(file);
    }
    let names = plex_names(files_by_channels.keys().copied());
    let mut plexes = HashMap::new();
    for ((channels, files), plex) in files_by_channels.iter().zip(names) {
        for file in files {
            for (sample, _) in channels.iter() {
                plexes.insert(((*file).to_owned(), (*sample).to_owned()), plex.clone());
            }
        }
    }
    Some(plexes)
}

/// One name per plex: the legacy source-name prefix of its samples when every
/// plex has one and they differ, else `plex1`, `plex2`, ... in order.
fn plex_names<'a>(plexes: impl Iterator<Item = &'a BTreeSet<(&'a str, String)>>) -> Vec<String> {
    let channels = plexes.collect::<Vec<_>>();
    let legacy = channels
        .iter()
        .map(|channels| {
            let prefixes = channels
                .iter()
                .map(|(sample, _)| sample_plex(sample))
                .collect::<BTreeSet<_>>();
            (prefixes.len() == 1).then(|| prefixes.into_iter().next().unwrap_or_default())
        })
        .collect::<Option<Vec<_>>>()
        .filter(|names| names.iter().collect::<HashSet<_>>().len() == names.len());
    legacy.unwrap_or_else(|| {
        (1..=channels.len())
            .map(|index| format!("plex{index}"))
            .collect()
    })
}

/// The legacy rule: each channel's plex comes from its source name.
fn run_plexes_from_source_names(sdrf: &SdrfTable) -> HashMap<(String, String), String> {
    sdrf.records()
        .iter()
        .map(|record| {
            (
                (
                    mokume_io::normalize_file_key(&record.data_file),
                    record.sample_accession.clone(),
                ),
                sample_plex(&record.sample_accession),
            )
        })
        .collect()
}

/// Number of distinct data-file sets across samples (an upper bound on plexes).
fn data_file_partitions(sdrf: &SdrfTable) -> usize {
    plexes_from_data_files(sdrf).map_or(1, |plexes| plexes.values().collect::<HashSet<_>>().len())
}

pub(crate) fn condition_by_sample(sdrf: &SdrfTable) -> HashMap<String, String> {
    sdrf.records()
        .iter()
        .filter_map(|record| {
            record
                .condition
                .as_ref()
                .map(|condition| (record.sample_accession.clone(), condition.clone()))
        })
        .collect()
}

pub(crate) fn is_reference_condition(condition: &str) -> bool {
    let condition = condition.to_ascii_lowercase();
    condition.contains("powder") || condition.contains("pool")
}
