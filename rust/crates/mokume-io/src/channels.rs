use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mokume_core::Result;
use tracing::warn;

use crate::qpx::QpxFeatureRecord;
use crate::sdrf::{SdrfTable, normalize_label_key};

/// Skips the reporter channels that the SDRF does not list for their run.
#[derive(Debug, Default)]
pub struct ListedChannels {
    known: HashMap<String, Vec<(String, bool)>>,
    skipped_row_start: bool,
}

impl ListedChannels {
    /// Whether the SDRF lists the channel. The next kept channel takes over the
    /// row start of a skipped one.
    pub fn keep(&mut self, feature: &mut QpxFeatureRecord, sdrf: Option<&SdrfTable>) -> bool {
        let listed = match (sdrf, feature.label.as_deref()) {
            (Some(sdrf), Some(label)) => self.is_listed(&feature.run_file_name, label, sdrf),
            _ => true,
        };
        let row_start = feature.row_start || self.skipped_row_start;
        self.skipped_row_start = row_start && !listed;
        feature.row_start = row_start && listed;
        listed
    }

    /// Runs are kept under their SDRF key, so `plex` and `plex.raw` share one
    /// entry.
    fn is_listed(&mut self, run: &str, label: &str, sdrf: &SdrfTable) -> bool {
        let run = sdrf.file_key(run);
        let known = self.known.get(&run).and_then(|labels| {
            labels
                .iter()
                .find_map(|(known, listed)| (known == label).then_some(*listed))
        });
        known.unwrap_or_else(|| {
            let listed = !sdrf.omits_channel(&run, label);
            self.known
                .entry(run)
                .or_default()
                .push((label.to_owned(), listed));
            listed
        })
    }

    /// Rejects the skipped channels when the SDRF lists a channel of their run
    /// that no feature has: it may name the same channel.
    pub fn check(&self, sdrf: Option<&SdrfTable>) -> Result<()> {
        let Some(sdrf) = sdrf else {
            return Ok(());
        };
        for (run, labels) in self.known.iter().collect::<BTreeMap<_, _>>() {
            let found = labels
                .iter()
                .filter(|(_, listed)| *listed)
                .map(|(label, _)| normalize_label_key(label))
                .collect::<HashSet<_>>();
            for (label, _) in labels.iter().filter(|(_, listed)| !listed) {
                sdrf.check_omitted_channel(run, label, &found)?;
            }
        }
        Ok(())
    }

    /// [`Self::check`], then a warning for each skipped channel. For the last
    /// pass over an input, so that earlier ones do not repeat the warnings.
    pub fn finish(&self, sdrf: Option<&SdrfTable>) -> Result<()> {
        self.check(sdrf)?;
        let mut skipped: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for (run, labels) in &self.known {
            for (label, _) in labels.iter().filter(|(_, listed)| !listed) {
                skipped.entry(label).or_default().insert(run);
            }
        }
        for (label, runs) in &skipped {
            warn!(
                channel = label,
                runs = runs.len(),
                first_run = runs.first().copied().unwrap_or_default(),
                "skipped a reporter channel that the SDRF does not list"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHEET: &str = concat!(
        "source name\tcomment[data file]\tcomment[label]\n",
        "A\tplex.raw\tTMT127N\n",
        "B\tplex.raw\tTMT128N\n",
    );

    fn row(run: &str, labels: &[&str]) -> Vec<QpxFeatureRecord> {
        labels
            .iter()
            .enumerate()
            .map(|(index, label)| QpxFeatureRecord {
                run_file_name: run.to_owned(),
                label: Some((*label).to_owned()),
                row_start: index == 0,
                ..QpxFeatureRecord::default()
            })
            .collect()
    }

    fn keep(
        channels: &mut ListedChannels,
        mut row: Vec<QpxFeatureRecord>,
        sdrf: &SdrfTable,
    ) -> Vec<(String, bool)> {
        row.retain_mut(|feature| channels.keep(feature, Some(sdrf)));
        row.into_iter()
            .map(|feature| (feature.label.unwrap_or_default(), feature.row_start))
            .collect()
    }

    #[test]
    fn a_kept_channel_takes_over_the_row_start_of_a_skipped_one() -> Result<()> {
        let sdrf = SdrfTable::from_reader(SHEET.as_bytes())?;
        let mut channels = ListedChannels::default();
        let labels = ["TMT126", "TMT127N", "TMT127C", "TMT128N", "TMT131"];
        for _ in 0..2 {
            assert_eq!(
                keep(&mut channels, row("plex", &labels), &sdrf),
                [("TMT127N".to_owned(), true), ("TMT128N".to_owned(), false)]
            );
        }
        channels.finish(Some(&sdrf))
    }

    #[test]
    fn spellings_of_one_run_share_its_channels() -> Result<()> {
        let sdrf = SdrfTable::from_reader(SHEET.as_bytes())?;
        let mut channels = ListedChannels::default();
        keep(&mut channels, row("plex", &["TMT126", "TMT127N"]), &sdrf);
        keep(&mut channels, row("plex.raw", &["TMT128N"]), &sdrf);
        channels.finish(Some(&sdrf))
    }

    #[test]
    fn a_listed_channel_without_features_rejects_the_unlisted_ones() -> Result<()> {
        let sdrf = SdrfTable::from_reader(SHEET.as_bytes())?;
        let mut channels = ListedChannels::default();
        keep(&mut channels, row("plex", &["TMT127N", "TMT128"]), &sdrf);
        let error = channels.finish(Some(&sdrf)).err().map(|e| e.to_string());
        let error = error.unwrap_or_default();
        assert!(error.contains("run `plex` and label `TMT128`"), "{error}");
        assert!(error.contains("no feature has `tmt128n`"), "{error}");
        Ok(())
    }

    #[test]
    fn a_channel_of_another_run_does_not_stand_in_for_a_missing_one() -> Result<()> {
        let sheet = concat!(
            "source name\tcomment[data file]\tcomment[label]\n",
            "A\tplex.raw\tTMT127N\n",
            "B\tplex.raw\tTMT131\n",
            "C\tother.raw\tTMT127N\n",
            "D\tother.raw\tTMT131\n",
        );
        let sdrf = SdrfTable::from_reader(sheet.as_bytes())?;
        let mut channels = ListedChannels::default();
        keep(&mut channels, row("plex", &["TMT127N", "TMT131N"]), &sdrf);
        keep(&mut channels, row("other", &["TMT127N", "TMT131"]), &sdrf);
        let error = channels.finish(Some(&sdrf)).err().map(|e| e.to_string());
        let error = error.unwrap_or_default();
        assert!(error.contains("run `plex` and label `TMT131N`"), "{error}");
        assert!(error.contains("no feature has `tmt131`"), "{error}");
        Ok(())
    }

    #[test]
    fn a_sheet_without_labels_rejects_every_channel() -> Result<()> {
        let sheet = "source name\tcomment[data file]\nA\tplex.raw\n";
        let sdrf = SdrfTable::from_reader(sheet.as_bytes())?;
        let mut channels = ListedChannels::default();
        keep(&mut channels, row("plex", &["TMT126", "TMT127N"]), &sdrf);
        assert!(channels.finish(Some(&sdrf)).is_err());
        Ok(())
    }

    #[test]
    fn a_run_that_the_sheet_does_not_have_is_left_to_the_lookup() -> Result<()> {
        let sdrf = SdrfTable::from_reader(SHEET.as_bytes())?;
        let mut channels = ListedChannels::default();
        let kept = keep(&mut channels, row("other", &["TMT126", "TMT127N"]), &sdrf);
        assert_eq!(kept.len(), 2);
        assert!(sdrf.lookup("other", Some("TMT126")).is_err());
        Ok(())
    }
}
