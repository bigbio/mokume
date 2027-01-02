use super::*;
use crate::aggregation::vref::ProteinRows;
use crate::aggregation::weights::{Plexes, RowWeights};

mod cases {
    use super::*;

    /// Rows of one protein in one run whose samples start at `first`; `shares`
    /// are the added signal of each row that follows its interference and its
    /// impurity.
    fn add_rows(
        rows: &mut ProteinRows,
        run: u32,
        first: u32,
        (own, added): (&[f64], &[f64]),
        shares: &[(f64, f64)],
    ) {
        for &(interference, impurity) in shares {
            let share = interference + impurity;
            let channels = (first..)
                .map(SampleId)
                .zip(own.iter().zip(added))
                .map(|(sample, (own, added))| {
                    (sample, ((1.0 - share) * own + share * added).log2())
                })
                .collect::<Vec<_>>();
            let measures = ScanMeasures {
                interference: Some(interference),
                purity: Some(1.0 - impurity),
                explained: None,
            };
            rows.push(RunId(run), measures, 0.0, channels);
        }
    }

    const SHARES: [(f64, f64); 5] = [(0.0, 0.0), (0.1, 0.3), (0.4, 0.1), (0.2, 0.0), (0.0, 0.5)];

    fn assert_learned(proteins: Vec<ProteinRows>, expected: [f64; 3]) {
        let proteins = (0..).map(ProteinId).zip(proteins).collect::<Vec<_>>();
        let learned = RowWeights::learn(&proteins, &Plexes::new(&proteins)).coefficients;
        for (actual, expected) in learned.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-3, "{learned:?}");
        }
    }

    #[test]
    fn the_added_share_is_learned_from_the_rows() {
        let flat = [0.25; 4];
        let mut proteins = vec![ProteinRows::default(), ProteinRows::default()];
        let profiles = [[0.1, 0.1, 0.4, 0.4], [0.4, 0.4, 0.1, 0.1]];
        for (rows, own) in proteins.iter_mut().zip(&profiles) {
            add_rows(rows, 0, 0, (own, &flat), &SHARES);
        }
        assert_learned(proteins, [1.0, 1.0, 0.0]);
    }

    /// Runs 0 and 1 are fractions of one plex; run 2 has other samples, whose
    /// mean profile is another.
    #[test]
    fn each_plex_adds_its_own_mean_profile() {
        let flat = [0.25; 4];
        let sloped = [0.1, 0.3, 0.2, 0.4];
        let mut proteins = vec![ProteinRows::default(), ProteinRows::default()];
        let profiles = [
            ([0.1, 0.1, 0.4, 0.4], [0.1, 0.2, 0.3, 0.4]),
            ([0.4, 0.4, 0.1, 0.1], [0.1, 0.4, 0.1, 0.4]),
        ];
        for (rows, (first, second)) in proteins.iter_mut().zip(&profiles) {
            add_rows(rows, 0, 0, (first, &flat), &SHARES[..2]);
            add_rows(rows, 1, 0, (first, &flat), &SHARES[2..]);
            add_rows(rows, 2, 4, (second, &sloped), &SHARES);
        }
        assert_learned(proteins, [1.0, 1.0, 0.0]);
    }

    /// A row that misses a channel shares its signal among the others, which
    /// is no deviation towards the plex mean.
    #[test]
    fn rows_that_miss_a_channel_stay_out_of_the_fit() {
        let flat = [0.25; 4];
        let mut proteins = vec![ProteinRows::default(), ProteinRows::default()];
        let profiles = [[0.1, 0.1, 0.4, 0.4], [0.4, 0.4, 0.1, 0.1]];
        for (rows, own) in proteins.iter_mut().zip(&profiles) {
            let mut complete = ProteinRows::default();
            add_rows(&mut complete, 0, 0, (own, &flat), &SHARES);
            for row in complete.iter() {
                rows.push(
                    row.run,
                    row.measures,
                    0.0,
                    row.samples.iter().copied().zip(row.centred.iter().copied()),
                );
                rows.push(
                    row.run,
                    row.measures,
                    0.0,
                    row.samples
                        .iter()
                        .copied()
                        .zip(row.centred.iter().copied())
                        .skip(1),
                );
            }
        }
        assert_learned(proteins, [1.0, 1.0, 0.0]);
    }

    /// Run 1 has no row with the last channel, so its rows compare only with
    /// each other.
    #[test]
    fn a_run_without_a_channel_teaches_by_itself() {
        let flat = [0.25; 4];
        let mut proteins = vec![ProteinRows::default(), ProteinRows::default()];
        let profiles = [[0.1, 0.25, 0.4, 0.25], [0.4, 0.25, 0.1, 0.25]];
        for (rows, own) in proteins.iter_mut().zip(&profiles) {
            add_rows(rows, 0, 0, (own, &flat), &SHARES[..1]);
            add_rows(rows, 1, 0, (&own[..3], &flat[..3]), &SHARES);
        }
        assert_learned(proteins, [1.0, 1.0, 0.0]);
    }

    #[test]
    fn single_rows_teach_nothing() {
        let mut rows = ProteinRows::default();
        add_rows(&mut rows, 0, 0, (&[0.2, 0.8], &[0.5, 0.5]), &[(0.3, 0.3)]);
        assert_learned(vec![rows], [0.0; 3]);
    }
}
