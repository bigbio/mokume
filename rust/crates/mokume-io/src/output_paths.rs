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
    future_path(path).map(FileIdentity::Path)
}

/// The most symbolic links followed from an output that does not exist yet,
/// as the Linux limit.
const MAX_LINKS: usize = 40;

/// Where a file that does not exist yet will be written: a dangling link is
/// followed to its missing referent, and the nearest existing directory is
/// resolved, so that every spelling of one future file compares equal.
fn future_path(path: &Path) -> Result<PathBuf> {
    let mut target = std::path::absolute(path).map_err(|source| io_error(path, source))?;
    let mut links = 0;
    while fs::symlink_metadata(&target).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
        links += 1;
        if links > MAX_LINKS {
            let source = io::Error::other("too many levels of symbolic links");
            return Err(io_error(path, source));
        }
        let link = fs::read_link(&target).map_err(|source| io_error(path, source))?;
        target = match target.parent() {
            Some(parent) => parent.join(link),
            None => link,
        };
    }
    let mut missing = Vec::new();
    let mut existing = target.as_path();
    loop {
        match fs::canonicalize(existing) {
            Ok(resolved) => {
                return Ok(missing
                    .iter()
                    .rev()
                    .fold(resolved, |path, name| path.join(name)));
            }
            Err(source) if source.kind() == io::ErrorKind::NotFound => {}
            Err(source) => return Err(io_error(existing, source)),
        }
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                missing.push(name.to_os_string());
                existing = parent;
            }
            _ => return Ok(target),
        }
    }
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

    #[cfg(unix)]
    #[test]
    fn an_output_by_a_dangling_link_is_its_missing_referent() -> TestResult {
        let dir = tempfile::tempdir()?;
        let referent = dir.path().join("proteins.csv");
        let symlink = dir.path().join("symlink.csv");
        std::os::unix::fs::symlink("proteins.csv", &symlink)?;

        let error = message(check_output_paths(
            [],
            [symlink.as_path(), referent.as_path()],
        ));
        assert!(error.contains("are the same file"), "{error}");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn new_outputs_through_a_directory_link_and_its_target_are_one_file() -> TestResult {
        let dir = tempfile::tempdir()?;
        let real = dir.path().join("real");
        fs::create_dir(&real)?;
        let symlink = dir.path().join("symlink");
        std::os::unix::fs::symlink(&real, &symlink)?;
        let by_link = symlink.join("new").join("proteins.csv");
        let by_target = real.join("new").join("proteins.csv");

        let error = message(check_output_paths(
            [],
            [by_link.as_path(), by_target.as_path()],
        ));
        assert!(error.contains("are the same file"), "{error}");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn a_link_loop_as_output_is_an_error() -> TestResult {
        let dir = tempfile::tempdir()?;
        let first = dir.path().join("first.csv");
        let second = dir.path().join("second.csv");
        std::os::unix::fs::symlink(&second, &first)?;
        std::os::unix::fs::symlink(&first, &second)?;

        assert!(check_output_paths([], [first.as_path()]).is_err());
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
