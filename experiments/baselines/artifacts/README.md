# Released tokenizer artifacts

This directory is populated by `python -m src.fetch_release_assets` from the
versioned GitHub release described in `../release-manifest.json`. Large
tokenizer serializations are intentionally excluded from Git history.

The release archive contains the two pinned base tokenizers, the donor
serialization, every paper-facing fixed-budget or expansion artifact, and the
direct-transfer diagnostic tokenizers. Every file is covered by the release
asset SHA-256 and by the per-file inventory stored alongside the archive.
