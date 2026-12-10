//! The check that the samples with data can each get a ratio in their plex.

use crate::plex::RunPlexes;
use crate::{BTreeMap, BTreeSet, HashMap, HashSet, Result, SampleId, invalid_input, warn};

/// The samples with data, grouped by plex.
#[derive(Default)]
pub(super) struct MeasuredPlexes<'a> {
    /// Plexes that hold a reference sample with data.
    referenced: HashSet<&'a str>,
    /// Reference samples with data.
    references: Vec<&'a str>,
    /// The other samples with data, by plex.
    samples: BTreeMap<&'a str, Vec<&'a str>>,
    /// Samples with data that have no plex.
    without_plex: Vec<&'a str>,
}

impl<'a> MeasuredPlexes<'a> {
    /// From the (sample, plex) pairs with data and the (`source name`, data
    /// file) channels with data but no plex.
    pub(super) fn new(
        plexes: &'a RunPlexes,
        sample_names: &'a HashMap<SampleId, String>,
        reference_samples: &HashSet<String>,
        measured: &HashSet<(SampleId, u32)>,
        without_plex: &'a BTreeSet<(String, String)>,
    ) -> Self {
        let mut grouped = Self {
            without_plex: without_plex
                .iter()
                .map(|(sample, _)| sample.as_str())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            ..Self::default()
        };
        let mut references = BTreeSet::new();
        for (sample, plex) in measured {
            let Some(sample) = sample_names.get(sample).map(String::as_str) else {
                continue;
            };
            let plex = plexes.name(*plex);
            if reference_samples.contains(sample) {
                grouped.referenced.insert(plex);
                references.insert(sample);
            } else {
                grouped.samples.entry(plex).or_default().push(sample);
            }
        }
        grouped.references = references.into_iter().collect();
        grouped
    }

    /// The plexes without a measured reference sample, each with its samples.
    fn plexes_without_reference(&self) -> String {
        self.samples
            .iter()
            .filter(|(plex, _)| !self.referenced.contains(*plex))
            .map(|(plex, samples)| {
                let mut samples = samples.clone();
                samples.sort_unstable();
                format!("`{plex}` ({})", samples.join(", "))
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Whether a plex holds a sample and a reference sample with data.
    fn has_ratio(&self) -> bool {
        self.samples
            .keys()
            .any(|plex| self.referenced.contains(plex))
    }
}

/// Every measured sample must have a plex, at least one measured sample must
/// not be a reference, and every plex with measured samples must hold a
/// measured reference sample; otherwise samples would be divided by another
/// plex's reference, get no ratio, or leave an empty matrix.
///
/// With `drop_without_reference`, the samples of a plex without a measured
/// reference are left out with a warning, as long as another plex has a ratio.
/// Plexes of SDRF rows without data are not checked.
pub(super) fn validate_plex_references(
    mut measured: MeasuredPlexes<'_>,
    reference_source: &str,
    drop_without_reference: bool,
) -> Result<()> {
    if !measured.without_plex.is_empty() {
        return Err(invalid_input(format!(
            "Ratio sample {} has data but no plex; give it a value in the --irs-plex-column column",
            quoted_samples(&mut measured.without_plex)
        )));
    }
    if measured.samples.is_empty() {
        if measured.references.is_empty() {
            return Ok(());
        }
        return Err(invalid_input(format!(
            "Ratio quantification has no sample to quantify: every sample with data is a reference sample ({}), selected by {reference_source}",
            quoted_samples(&mut measured.references)
        )));
    }
    let without_reference = measured.plexes_without_reference();
    if without_reference.is_empty() {
        return Ok(());
    }
    if !drop_without_reference {
        return Err(invalid_input(format!(
            "Ratio quantification needs a reference sample with data in every plex; none in {without_reference}; --irs-missing-reference drop leaves these samples out"
        )));
    }
    if !measured.has_ratio() {
        return Err(invalid_input(format!(
            "Ratio quantification has no sample to quantify: no plex has a sample and a reference sample with data; plexes without reference: {without_reference}"
        )));
    }
    warn!(
        plexes = %without_reference,
        "Ratio left out the samples of plexes without a reference sample with data"
    );
    Ok(())
}

/// How many sample names an error message lists before it gives a count.
const LISTED_SAMPLES: usize = 10;

/// The sorted sample names in backticks, the first `LISTED_SAMPLES` of them.
fn quoted_samples(samples: &mut [&str]) -> String {
    samples.sort_unstable();
    let mut names = samples
        .iter()
        .take(LISTED_SAMPLES)
        .map(|sample| format!("`{sample}`"))
        .collect::<Vec<_>>();
    if samples.len() > LISTED_SAMPLES {
        names.push(format!("and {} more", samples.len() - LISTED_SAMPLES));
    }
    names.join(", ")
}
