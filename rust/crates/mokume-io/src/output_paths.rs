//! Refuse outputs that would overwrite an input file or another output.

use std::{
    collections::HashMap,
    fs, io,
    path::{Path, PathBuf},
};

use mokume_core::{MokumeError, Result};

/// The file a path reaches. On Unix an existing file is its device and inode,
/// so symbolic and hard links to one file compare equal; a file that does not
/// exist yet is its resolved directory plus its name.
#[derive(Debug, PartialEq, Eq, Hash)]
enum FileIdentity {
    #[cfg(unix)]
    Inode {
        device: u64,
        inode: u64,
    },
    Path(PathBuf),
}

/// Fail before anything is written when an output path reaches one of the
/// input files or the same file as another output.
pub fn check_output_paths<'a>(
    inputs: impl IntoIterator<Item = &'a Path>,
    outputs: impl IntoIterator<Item = &'a Path>,
) -> Result<()> {
    let mut input_files = HashMap::new();
    for input in inputs {
        if let Some(identity) = existing_identity(input)? {
            input_files.entry(identity).or_insert(input);
        }
    }
    let mut output_files = HashMap::<FileIdentity, &Path>::new();
    for output in outputs {
        let identity = output_identity(output)?;
        if let Some(input) = input_files.get(&identity) {
            return Err(MokumeError::InvalidInput {
                message: format!(
                    "output `{}` would overwrite the input file `{}`; choose another output path",
                    output.display(),
                    input.display()
                ),
            });
        }
        if let Some(previous) = output_files.insert(identity, output) {
            return Err(MokumeError::InvalidInput {
                message: format!(
                    "outputs `{}` and `{}` are the same file; give each output its own path",
                    previous.display(),
                    output.display()
                ),
            });
        }
    }
    Ok(())
}

fn existing_identity(path: &Path) -> Result<Option<FileIdentity>> {
    match fs::metadata(path) {
        Ok(metadata) => file_identity(path, &metadata).map(Some),
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(io_error(path, source)),
    }
}

#[cfg(unix)]
fn file_identity(_path: &Path, metadata: &fs::Metadata) -> Result<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    Ok(FileIdentity::Inode {
        device: metadata.dev(),
        inode: metadata.ino(),
    })
}

#[cfg(not(unix))]
fn file_identity(path: &Path, _metadata: &fs::Metadata) -> Result<FileIdentity> {
    fs::canonicalize(path)
        .map(FileIdentity::Path)
        .map_err(|source| io_error(path, source))
}

fn output_identity(path: &Path) -> Result<FileIdentity> {
    if let Some(identity) = existing_identity(path)? {
        return Ok(identity);
    }
    let Some(name) = path.file_name() else {
        return Ok(FileIdentity::Path(path.to_path_buf()));
    };
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    // The writers create a missing output directory, so it may not exist yet.
    let directory = match fs::canonicalize(parent) {
        Ok(directory) => directory,
        Err(source) if source.kind() == io::ErrorKind::NotFound => {
            std::path::absolute(parent).map_err(|source| io_error(parent, source))?
        }
        Err(source) => return Err(io_error(parent, source)),
    };
    Ok(FileIdentity::Path(directory.join(name)))
}

fn io_error(path: &Path, source: io::Error) -> MokumeError {
    MokumeError::Io {
        path: path.to_path_buf(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    fn message(result: Result<()>) -> String {
        result
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default()
    }

    #[test]
    fn output_naming_an_input_through_another_path_is_rejected() -> TestResult {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("features.parquet");
        fs::write(&input, b"PAR1")?;
        let dotted = dir.path().join(".").join("features.parquet");

        let error = message(check_output_paths([input.as_path()], [dotted.as_path()]));
        assert!(error.contains("would overwrite the input file"), "{error}");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn output_reaching_an_input_by_a_link_is_rejected() -> TestResult {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("features.parquet");
        fs::write(&input, b"PAR1")?;
        let symlink = dir.path().join("symlink.csv");
        std::os::unix::fs::symlink(&input, &symlink)?;
        let hard_link = dir.path().join("hard.csv");
        fs::hard_link(&input, &hard_link)?;

        for output in [&symlink, &hard_link] {
            let error = message(check_output_paths([input.as_path()], [output.as_path()]));
            assert!(error.contains("would overwrite the input file"), "{error}");
        }
        Ok(())
    }

    #[test]
    fn two_outputs_naming_one_new_file_are_rejected() -> TestResult {
        let dir = tempfile::tempdir()?;
        let first = dir.path().join("new").join("proteins.csv");

        let error = message(check_output_paths([], [first.as_path(), first.as_path()]));
        assert!(error.contains("are the same file"), "{error}");
        let distinct = dir.path().join("new").join("de.csv");
        check_output_paths([], [first.as_path(), distinct.as_path()])?;
        Ok(())
    }
}
