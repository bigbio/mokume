.PHONY: lint fmt test test-py test-rs build clean pre-commit docs

lint: lint-py lint-rs  ## Run all linters

lint-py:
	ruff check rust/python rust/tests

lint-rs:
	cd rust && cargo clippy --workspace --all-targets -- -D warnings

fmt: fmt-py fmt-rs  ## Format all code

fmt-py:
	ruff format rust/python rust/tests

fmt-rs:
	cd rust && cargo fmt --all

test: test-py test-rs  ## Run all tests

test-py:  ## Needs the extension installed (make build-py)
	pytest rust/tests -v --tb=short

test-rs:
	cd rust && cargo test --workspace --all-targets

build: build-py build-rs  ## Build all packages

build-py:
	cd rust && pip install -e ".[all]"

build-rs:
	cd rust && cargo build --workspace

pre-commit:  ## Run pre-commit on all files
	pre-commit run --all-files

docs:  ## Build documentation locally
	mkdocs build

clean:  ## Remove build artifacts
	cd rust && cargo clean
	find rust/python -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf site/
