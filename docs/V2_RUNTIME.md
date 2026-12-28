# V2 Normalization Runtime

This document records the currently approved development runtime for Schema
V2 normalization. It documents the runtime contract; it does not implement
normalization.

## Verified runtime

- Python: `3.14.5` (currently verified development runtime).
- Unicode database: `16.0.0`, provided by Python's standard-library
  `unicodedata` module.
- Normalization version: `scnlu-norm-v2;ucd=16.0.0;whitespace=ws-set-v1`.
- Other Python patch versions have not yet been verified.

## Runtime requirements

At startup, the V2 normalization runtime must verify that
`unicodedata.unidata_version` equals `16.0.0`. If it does not match, the
runtime must fail closed and must not produce normalized text or offset
mappings under the declared normalization version.

## Compatibility boundary

V2 normalization must remain isolated. Its implementation must not modify V1
normalization, dependencies, models, tokenizer configuration or behavior, or
API contracts. This runtime record does not authorize changes to those
components.

## Store schema compatibility

The SQLite store uses `user_version` 3; this is separate from annotation schema
version 2.0. Compatibility tests exercise rejection of a database marked
`user_version` 2 by the version 3 implementation; the original version 2 DDL
and its provenance are not available in the repository history or index, and
no migration DDL is present. The version-2-marked test databases use synthetic
schemas, not an authenticated historical schema; compatibility therefore
cannot be established. Opening or initializing an older or unknown store fails
without upgrading it. No in-place migration can be justified without verifying
the older store's exact DDL and all final payloads, split memberships, and
provenance.
Keep an untouched backup and use the original compatible software for any
operator-controlled export. A future explicit migration must validate every
record and membership against the current rules and commit atomically; changing
`user_version` alone is not a migration.

## Normalization file provenance

`src/data/v2_normalization.py` is absent from the Git index and available Git
history, so the baseline provenance of its existing EOF blank line cannot be
established. Its 32,773 bytes contain 883 CRLF line endings and no standalone
CR or LF bytes. It ends in `return candidate\r\n\r\n`: the file has a final
newline followed by one empty line. This whitespace is preserved unchanged.
