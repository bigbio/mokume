//! Replace each result file after its writer has finished.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use mokume_core::{MokumeError, Result};

static NEXT_OUTPUT: AtomicU64 = AtomicU64::new(0);

/// A result file that is replaced on commit.
///
/// Special files, such as FIFOs and device files, are written directly.
pub struct PendingOutput {
    target: PathBuf,
    temporary: Option<PathBuf>,
}

impl PendingOutput {
    /// Prepare a sibling temporary file for a regular output.
    pub fn new(path: &Path) -> Result<Self> {
        let Some(target) = regular_target(path)? else {
            return Ok(Self {
                target: path.to_path_buf(),
                temporary: None,
            });
        };
        if let Some(parent) = target
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|source| io_error(parent, source))?;
        }
        let temporary = create_temporary(&target)?;
        Ok(Self {
            target,
            temporary: Some(temporary),
        })
    }

    /// Path to open for writing.
    pub fn path(&self) -> &Path {
        self.temporary.as_deref().unwrap_or(&self.target)
    }

    /// Replace the target after the writer has flushed and closed.
    pub fn commit(mut self) -> Result<()> {
        if let Some(temporary) = &self.temporary {
            fs::rename(temporary, &self.target).map_err(|source| io_error(&self.target, source))?;
            self.temporary = None;
        }
        Ok(())
    }
}

impl Drop for PendingOutput {
    fn drop(&mut self) {
        if let Some(temporary) = &self.temporary {
            let _ = fs::remove_file(temporary);
        }
    }
}

fn regular_target(path: &Path) -> Result<Option<PathBuf>> {
    let mut target = path.to_path_buf();
    loop {
        #[cfg(unix)]
        if is_descriptor_path(&target) {
            return Ok(None);
        }
        match fs::symlink_metadata(&target) {
            Ok(metadata) if metadata.is_symlink() => {
                // Let the OS detect symlink loops while still allowing dangling links.
                if let Err(source) = fs::metadata(&target)
                    && source.kind() != io::ErrorKind::NotFound
                {
                    return Err(io_error(path, source));
                }
                let link = fs::read_link(&target).map_err(|source| io_error(path, source))?;
                target.set_file_name(link);
            }
            Ok(metadata) => return Ok(metadata.is_file().then_some(target)),
            Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(Some(target)),
            Err(source) => return Err(io_error(path, source)),
        }
    }
}

#[cfg(unix)]
fn is_descriptor_path(path: &Path) -> bool {
    // A descriptor can point to a regular file when the shell redirects it.
    ["/dev/stdin", "/dev/stdout", "/dev/stderr"]
        .iter()
        .any(|name| path == Path::new(name))
        || path.starts_with("/dev/fd")
        || path.starts_with("/proc/self/fd")
}

fn create_temporary(target: &Path) -> Result<PathBuf> {
    let basename = target.file_name().ok_or_else(|| {
        io_error(
            target,
            io::Error::new(io::ErrorKind::InvalidInput, "output path has no file name"),
        )
    })?;
    let pid = std::process::id();
    loop {
        let sequence = NEXT_OUTPUT.fetch_add(1, Ordering::Relaxed);
        let mut name = OsString::from(".");
        name.push(basename);
        name.push(format!(".{pid}.{sequence}.tmp"));
        let temporary = target.with_file_name(name);
        // A terminated process can leave a file with a PID that has since been reused.
        match File::create_new(&temporary) {
            Ok(_) => return Ok(temporary),
            Err(source) if source.kind() == io::ErrorKind::AlreadyExists => {}
            Err(source) => return Err(io_error(target, source)),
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

    #[test]
    fn commit_replaces_existing_output() -> TestResult {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("result.csv");
        fs::write(&path, b"previous result")?;

        let pending = PendingOutput::new(&path)?;
        let temporary = pending.path().to_path_buf();
        assert_eq!(temporary.parent(), path.parent());
        fs::write(&temporary, b"new result")?;
        assert_eq!(fs::read(&path)?, b"previous result");
        pending.commit()?;

        assert_eq!(fs::read(&path)?, b"new result");
        assert!(!temporary.exists());
        Ok(())
    }

    #[test]
    fn incomplete_write_leaves_the_previous_result_and_no_temporary_file() -> TestResult {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("result.csv");
        fs::write(&path, b"previous result")?;

        let pending = PendingOutput::new(&path)?;
        fs::write(pending.path(), b"partial result")?;
        drop(pending);

        assert_eq!(fs::read(&path)?, b"previous result");
        assert_eq!(fs::read_dir(directory.path())?.count(), 1);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn commit_updates_the_referent_without_replacing_the_symlink() -> TestResult {
        let directory = tempfile::tempdir()?;
        let results = directory.path().join("results");
        fs::create_dir(&results)?;
        let referent = results.join("result.csv");
        fs::write(&referent, b"previous result")?;
        let path = directory.path().join("link.csv");
        let relative_referent = Path::new("results/result.csv");
        std::os::unix::fs::symlink(relative_referent, &path)?;

        let pending = PendingOutput::new(&path)?;
        assert_eq!(pending.path().parent(), Some(results.as_path()));
        fs::write(pending.path(), b"new result")?;
        pending.commit()?;

        assert_eq!(fs::read_link(&path)?, relative_referent);
        assert_eq!(fs::read(&referent)?, b"new result");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn dangling_symlink_keeps_its_link_and_creates_the_referent() -> TestResult {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("link.csv");
        let relative_referent = Path::new("results/result.csv");
        std::os::unix::fs::symlink(relative_referent, &path)?;

        let pending = PendingOutput::new(&path)?;
        fs::write(pending.path(), b"new result")?;
        pending.commit()?;

        assert_eq!(fs::read_link(&path)?, relative_referent);
        assert_eq!(
            fs::read(directory.path().join(relative_referent))?,
            b"new result"
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn special_file_is_written_directly() -> TestResult {
        for path in [Path::new("/dev/null"), Path::new("/dev/stdout")] {
            let pending = PendingOutput::new(path)?;
            assert_eq!(pending.path(), path);
            pending.commit()?;
        }
        Ok(())
    }
}
