use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use mokume_core::{MokumeError, Result};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};
use rayon::prelude::*;

use crate::qpx::{PROTEIN_GROUP_COLUMNS, PROTEIN_GROUP_FIELDS, list_string_values};

/// Preferred observed member order for each unordered protein group.
#[derive(Default, Clone)]
pub struct ProteinGroupOrders {
    orders: HashMap<Vec<String>, Vec<String>>,
    /// Member sets that share a member with another member set of the file.
    /// Protein groups partition the proteins, so such a list is not one group:
    /// a MaxQuant conversion without proteinGroups.txt lists, for a peptide
    /// shared by several groups, the leading protein of each.
    overlapping: HashSet<Vec<String>>,
    /// Every member of the lists of the file.
    members: HashSet<String>,
}

impl ProteinGroupOrders {
    pub fn from_path(path: &Path) -> Result<Self> {
        let metadata = ArrowReaderMetadata::load(&open_file(path)?, Default::default())
            .map_err(|error| invalid_input(error.to_string()))?;
        // Read the column the feature reader takes: the first one present.
        let Some(root) = PROTEIN_GROUP_COLUMNS
            .iter()
            .find_map(|name| metadata.schema().index_of(name).ok())
        else {
            return Ok(Self::default());
        };
        let projection = ProjectionMask::roots(metadata.parquet_schema(), [root]);
        let observed = (0..metadata.metadata().num_row_groups())
            .into_par_iter()
            .map(|index| ObservedOrders::from_row_group(path, &metadata, projection.clone(), index))
            .try_reduce(ObservedOrders::default, |left, right| Ok(left.merge(right)))?;
        Ok(observed.finish())
    }

    pub fn is_identity(&self) -> bool {
        self.orders.is_empty()
    }

    pub fn resolve(&self, accessions: &[String]) -> Vec<String> {
        self.orders
            .get(accessions)
            .map_or_else(|| accessions.to_vec(), Clone::clone)
    }

    /// Whether the stored list `accessions` shares a member with another
    /// list of the file, so it is not one protein group.
    pub fn overlaps_another_list(&self, accessions: &[String]) -> bool {
        !self.overlapping.is_empty()
            && self
                .overlapping
                .contains(&member_set(&distinct_members(accessions)))
    }

    /// Whether `accession` is a member of a list of the file.
    pub fn is_grouped(&self, accession: &str) -> bool {
        self.members.contains(accession.trim())
    }
}

#[derive(Default)]
struct ObservedOrders {
    raw_lists: HashMap<Vec<String>, Vec<String>>,
    orders: HashMap<Vec<String>, (String, Vec<String>)>,
}

impl ObservedOrders {
    fn from_row_group(
        path: &Path,
        metadata: &ArrowReaderMetadata,
        projection: ProjectionMask,
        row_group: usize,
    ) -> Result<Self> {
        let reader =
            ParquetRecordBatchReaderBuilder::new_with_metadata(open_file(path)?, metadata.clone())
                .with_row_groups(vec![row_group])
                .with_projection(projection)
                .build()
                .map_err(|error| invalid_input(error.to_string()))?;
        let mut groups = Self::default();
        for batch in reader {
            let batch = batch.map_err(|error| invalid_input(error.to_string()))?;
            let column = batch.column(0);
            let name = batch.schema_ref().field(0).name();
            for row in 0..batch.num_rows() {
                groups.observe(list_string_values(
                    column.as_ref(),
                    row,
                    name,
                    PROTEIN_GROUP_FIELDS,
                )?);
            }
        }
        Ok(groups)
    }

    fn observe(&mut self, accessions: Vec<String>) {
        if self.raw_lists.contains_key(&accessions) {
            return;
        }
        let members = distinct_members(&accessions);
        let key = member_set(&members);
        let name = members
            .iter()
            .map(|value| parse_protein_accession(value))
            .collect::<Vec<_>>()
            .join(";");
        self.insert_min(key.clone(), (name, members));
        self.raw_lists.insert(accessions, key);
    }

    fn insert_min(&mut self, key: Vec<String>, candidate: (String, Vec<String>)) {
        let known = self.orders.entry(key).or_insert_with(|| candidate.clone());
        if candidate < *known {
            *known = candidate;
        }
    }

    fn merge(mut self, other: Self) -> Self {
        self.raw_lists.extend(other.raw_lists);
        for (key, candidate) in other.orders {
            self.insert_min(key, candidate);
        }
        self
    }

    fn finish(self) -> ProteinGroupOrders {
        let overlapping = self.overlapping();
        let members = self.orders.keys().flatten().cloned().collect();
        let orders = if self
            .raw_lists
            .iter()
            .all(|(raw, key)| *raw == self.orders[key].1)
        {
            HashMap::new()
        } else {
            self.raw_lists
                .into_iter()
                .map(|(raw, key)| (raw, self.orders[&key].1.clone()))
                .collect()
        };
        ProteinGroupOrders {
            orders,
            overlapping,
            members,
        }
    }

    fn overlapping(&self) -> HashSet<Vec<String>> {
        let mut lists = HashMap::<&str, usize>::new();
        for member in self.orders.keys().flatten() {
            *lists.entry(member.as_str()).or_default() += 1;
        }
        self.orders
            .keys()
            .filter(|key| key.iter().any(|member| lists[member.as_str()] > 1))
            .cloned()
            .collect()
    }
}

fn open_file(path: &Path) -> Result<File> {
    File::open(path).map_err(|source| MokumeError::Io {
        path: path.to_owned(),
        source,
    })
}

fn distinct_members(accessions: &[String]) -> Vec<String> {
    let mut seen = BTreeMap::new();
    accessions
        .iter()
        .filter(|accession| {
            !parse_protein_accession(accession).is_empty()
                && seen.insert(accession.trim(), ()).is_none()
        })
        .cloned()
        .collect()
}

/// Members compare by stored accession, not by matrix name: the matrix names
/// every `DECOY_sp|...` accession `DECOY_sp`, so names would merge members.
fn member_set(accessions: &[String]) -> Vec<String> {
    let mut members = accessions
        .iter()
        .map(|value| value.trim().to_owned())
        .collect::<Vec<_>>();
    members.sort();
    members
}

/// The protein name a matrix shows for a stored accession.
pub fn parse_protein_accession(accession: &str) -> &str {
    let accession = accession.trim();
    let Some((database, rest)) = accession.split_once('|') else {
        return accession;
    };
    if ["sp", "tr", "sw", "nxp", "ups"]
        .iter()
        .any(|prefix| database.eq_ignore_ascii_case(prefix))
    {
        rest.split_once('|')
            .map_or(rest, |(accession, _)| accession)
    } else {
        database
    }
}

fn invalid_input(message: String) -> MokumeError {
    MokumeError::InvalidInput { message }
}

#[cfg(test)]
mod tests {
    use super::{ObservedOrders, ProteinGroupOrders};
    use arrow::array::{
        Array, ArrayRef, ListArray, ListBuilder, StringArray, StringBuilder, StructArray,
    };
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;
    use std::error::Error;
    use std::fs::File;
    use std::path::Path;
    use std::sync::Arc;

    fn write_group_rows(path: &Path, rows: &[Vec<String>]) -> Result<(), Box<dyn Error>> {
        let mut values = ListBuilder::new(StringBuilder::new());
        for row in rows {
            for value in row {
                values.values().append_value(value);
            }
            values.append(true);
        }
        let values = values.finish();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "pg_accessions",
            values.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values) as ArrayRef])?;
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1))
            .build();
        let mut writer = ArrowWriter::try_new(File::create(path)?, schema, Some(properties))?;
        writer.write(&batch)?;
        writer.close()?;
        Ok(())
    }

    #[test]
    fn parallel_row_groups_merge_observed_orders_independently_of_file_order()
    -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("groups.parquet");
        let mut rows = [
            vec!["P2", "P1", "P2"],
            vec!["P1", "P2"],
            vec!["P4", "P3"],
            vec!["P2", "P1"],
        ]
        .map(|row| row.into_iter().map(str::to_owned).collect::<Vec<_>>());
        for _ in 0..2 {
            write_group_rows(&path, &rows)?;
            let groups = ProteinGroupOrders::from_path(&path)?;
            assert!(!groups.is_identity());
            assert_eq!(
                groups.resolve(&["P2", "P1"].map(str::to_owned)),
                vec!["P1", "P2"]
            );
            assert_eq!(
                groups.resolve(&["P4", "P3"].map(str::to_owned)),
                vec!["P4", "P3"]
            );
            rows.reverse();
        }
        Ok(())
    }

    #[test]
    fn preferred_order_is_observed_deduplicated_and_independent_of_read_order() {
        let a = vec!["P2".to_owned(), "P1".to_owned(), "P2".to_owned()];
        let b = vec!["P1".to_owned(), "P2".to_owned()];
        let mut groups = ObservedOrders::default();
        groups.observe(a.clone());
        assert_eq!(groups.orders[&b].1, vec!["P2", "P1"]);
        groups.observe(b.clone());
        assert_eq!(groups.finish().resolve(&a), b);
        let mut reversed = ObservedOrders::default();
        reversed.observe(b.clone());
        reversed.observe(a.clone());
        assert_eq!(reversed.finish().resolve(&a), b);
    }

    #[test]
    fn unchanged_lists_use_identity_path_across_row_groups() -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("groups.parquet");
        let rows = [vec!["P2", "P1"], vec!["P3"], vec!["P2", "P1"], vec![]]
            .map(|row| row.into_iter().map(str::to_owned).collect::<Vec<_>>());
        write_group_rows(&path, &rows)?;
        let groups = ProteinGroupOrders::from_path(&path)?;
        assert!(groups.is_identity());
        assert_eq!(groups.resolve(&rows[0]), rows[0]);
        Ok(())
    }

    #[test]
    fn repeated_members_require_lookup_even_without_order_conflicts() -> Result<(), Box<dyn Error>>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("groups.parquet");
        let rows = [vec!["P1", "P1"], vec!["P3", "P2"], vec!["P1", "P1"], vec![]]
            .map(|row| row.into_iter().map(str::to_owned).collect::<Vec<_>>());
        write_group_rows(&path, &rows)?;
        let groups = ProteinGroupOrders::from_path(&path)?;
        assert!(!groups.is_identity());
        assert_eq!(groups.resolve(&rows[0]), vec!["P1"]);
        assert_eq!(groups.resolve(&rows[1]), rows[1]);
        assert!(groups.resolve(&rows[3]).is_empty());
        Ok(())
    }

    #[test]
    fn decoy_and_target_sharing_an_accession_stay_apart() {
        let target = vec!["sp|P00001|ENTRY_HUMAN".to_owned()];
        let decoy = vec!["DECOY_sp|P00001|ENTRY_HUMAN".to_owned()];
        let mut groups = ObservedOrders::default();
        groups.observe(target.clone());
        groups.observe(decoy.clone());
        let groups = groups.finish();
        assert_eq!(groups.resolve(&target), target);
        assert_eq!(groups.resolve(&decoy), decoy);
    }

    #[test]
    fn a_row_listing_a_target_and_its_decoy_keeps_both_in_either_order() {
        let target = "sp|A0A000|ENTRY_HUMAN".to_owned();
        let decoy = "DECOY_sp|A0A000|ENTRY_HUMAN".to_owned();
        let mut groups = ObservedOrders::default();
        groups.observe(vec![target.clone(), decoy.clone()]);
        groups.observe(vec![decoy.clone(), target.clone()]);
        let groups = groups.finish();
        // The matrix names them A0A000 and DECOY_sp; A0A000;DECOY_sp is smaller.
        let both = vec![target.clone(), decoy.clone()];
        assert_eq!(groups.resolve(&[target.clone(), decoy.clone()]), both);
        assert_eq!(groups.resolve(&[decoy, target]), both);
    }

    #[test]
    fn prescan_reads_the_group_column_the_reader_prefers() -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("groups.parquet");
        let mut values = ListBuilder::new(StringBuilder::new());
        for row in [["P2", "P1"], ["P1", "P2"]] {
            for value in row {
                values.values().append_value(value);
            }
            values.append(true);
        }
        let values = values.finish();
        let text = StringArray::from(vec!["P2;P1", "P1;P2"]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("protein_accessions", DataType::Utf8, true),
            Field::new("pg_accessions", values.data_type().clone(), true),
        ]));
        let columns = vec![Arc::new(text) as ArrayRef, Arc::new(values) as ArrayRef];
        let batch = RecordBatch::try_new(schema.clone(), columns)?;
        let mut writer = ArrowWriter::try_new(File::create(&path)?, schema, None)?;
        writer.write(&batch)?;
        writer.close()?;
        let groups = ProteinGroupOrders::from_path(&path)?;
        let ordered = vec!["P1", "P2"];
        assert_eq!(groups.resolve(&["P2", "P1"].map(str::to_owned)), ordered);
        assert_eq!(groups.resolve(&["P1", "P2"].map(str::to_owned)), ordered);
        Ok(())
    }

    #[test]
    fn prescan_reads_the_member_fields_the_reader_accepts() -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("groups.parquet");
        let names = StringArray::from(vec!["P2", "P1", "P1", "P2"]);
        let members = StructArray::from(vec![(
            Arc::new(Field::new("protein", DataType::Utf8, true)),
            Arc::new(names) as ArrayRef,
        )]);
        let values = ListArray::new(
            Arc::new(Field::new_list_field(members.data_type().clone(), true)),
            OffsetBuffer::from_lengths([2, 2]),
            Arc::new(members),
            None,
        );
        let schema = Arc::new(Schema::new(vec![Field::new(
            "pg_accessions",
            values.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values) as ArrayRef])?;
        let mut writer = ArrowWriter::try_new(File::create(&path)?, schema, None)?;
        writer.write(&batch)?;
        writer.close()?;
        let groups = ProteinGroupOrders::from_path(&path)?;
        assert_eq!(
            groups.resolve(&["P2", "P1"].map(str::to_owned)),
            vec!["P1", "P2"]
        );
        Ok(())
    }
}
