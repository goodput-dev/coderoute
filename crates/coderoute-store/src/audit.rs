//! Append-only audit log for administrative actions.
//!
//! Records the things that change who can do what: a key issued, rotated or revoked, a tenant
//! created or removed, a policy changed. Not request traffic — that is the decision trace, which
//! is far larger and answers a different question.
//!
//! ## What hash chaining does and does not give you
//!
//! Each entry carries a hash over its own contents **and its predecessor's hash**, so altering or
//! removing any historical entry breaks every hash after it. [`AuditLog::verify`] finds the first
//! break.
//!
//! It is worth being exact about what that buys, because "tamper-proof audit log" is a claim this
//! is not:
//!
//! * **Detectable, not prevented.** The service can write the log, so it can also rewrite an
//!   entry — and then recompute every subsequent hash, leaving a perfectly valid chain. Chaining
//!   defeats *casual* tampering (editing a row, deleting a line) and nothing more.
//! * **Only external anchoring makes it evidence.** The chain becomes meaningful when its tip is
//!   periodically copied somewhere the service cannot reach — another system's log, an operator's
//!   inbox, a git commit. Then a rewritten history contradicts an anchor it cannot alter.
//!   [`AuditLog::tip`] exists for exactly that, and anchoring is an operational practice this
//!   module cannot enforce.
//!
//! Claiming more would be worse than claiming nothing, because an audit log believed to be
//! tamper-proof is one nobody bothers to anchor.

use std::io::{BufRead, BufWriter, Write};

use serde::{Deserialize, Serialize};

use crate::trace::{Error, Result};

/// A recorded administrative action.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Entry {
    /// Position in the chain, from 1.
    pub seq: u64,
    /// RFC 3339.
    pub at: String,
    /// What happened, as a stable slug: `key.issued`, `key.rotated`, `key.revoked`,
    /// `tenant.created`, `tenant.removed`, `config.changed`.
    pub action: String,
    /// Who performed it, if known.
    pub actor: String,
    /// What it applied to — a tenant id, a key's public id.
    pub subject: String,
    /// Free-form context. Must never contain a secret: this file is read by operators and shipped
    /// to log aggregators, so anything here is effectively published.
    #[serde(default)]
    pub detail: String,
    /// Hash over this entry's fields and the previous entry's hash.
    pub hash: String,
}

/// Compute an entry's hash. Field-separated so two different splits cannot collide.
///
/// The separator matters: without it, `subject="ab", detail="c"` and `subject="a", detail="bc"`
/// would hash identically, and an attacker could shift a boundary while preserving the chain.
fn hash_entry(
    prev: &str,
    seq: u64,
    at: &str,
    action: &str,
    actor: &str,
    subject: &str,
    detail: &str,
) -> String {
    let mut hasher = blake3::Hasher::new();
    for field in [prev, &seq.to_string(), at, action, actor, subject, detail] {
        hasher.update(field.as_bytes());
        hasher.update(b"\x1f");
    }
    hasher.finalize().to_hex().to_string()
}

/// The hash the first entry chains from.
///
/// A fixed non-empty value rather than `""`, so an empty log and a log whose first entry chained
/// from nothing are distinguishable.
const GENESIS: &str = "coderoute-audit-genesis-v1";

/// A JSON-lines audit log on disk.
///
/// One entry per line, appended and flushed immediately. Line-oriented so a partially written
/// final line is a recognisable truncation rather than a corrupt file, and so an operator can read
/// it with `tail`.
pub struct AuditLog {
    path: std::path::PathBuf,
}

impl AuditLog {
    pub fn at(path: impl Into<std::path::PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Every entry, in order.
    ///
    /// A malformed line is an error rather than a skip. Silently ignoring one would let an
    /// attacker corrupt an entry into unparseability and have it vanish from every read — which is
    /// deletion with extra steps.
    pub fn entries(&self) -> Result<Vec<Entry>> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let file = std::fs::File::open(&self.path)?;
        let mut out = Vec::new();
        for (i, line) in std::io::BufReader::new(file).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let entry: Entry = serde_json::from_str(&line).map_err(|e| {
                Error::Json(serde_json::Error::io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("audit line {}: {e}", i + 1),
                )))
            })?;
            out.push(entry);
        }
        Ok(out)
    }

    /// The current chain tip, or [`GENESIS`] for an empty log.
    ///
    /// Copy this somewhere the service cannot reach. That external anchor is what turns the chain
    /// from an integrity check into evidence — without it, a rewritten history recomputes cleanly.
    pub fn tip(&self) -> Result<String> {
        Ok(self
            .entries()?
            .last()
            .map(|e| e.hash.clone())
            .unwrap_or_else(|| GENESIS.to_owned()))
    }

    /// Append an action, chaining it to the current tip.
    pub fn append(
        &self,
        at: &str,
        action: &str,
        actor: &str,
        subject: &str,
        detail: &str,
    ) -> Result<Entry> {
        let existing = self.entries()?;
        let prev = existing.last().map(|e| e.hash.as_str()).unwrap_or(GENESIS);
        let seq = existing.len() as u64 + 1;

        let entry = Entry {
            seq,
            at: at.to_owned(),
            action: action.to_owned(),
            actor: actor.to_owned(),
            subject: subject.to_owned(),
            detail: detail.to_owned(),
            hash: hash_entry(prev, seq, at, action, actor, subject, detail),
        };

        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        let mut writer = BufWriter::new(file);
        writeln!(writer, "{}", serde_json::to_string(&entry)?)?;
        // Flushed before returning. An audit entry buffered when the process dies is an action
        // that happened with no record of it.
        writer.flush()?;
        Ok(entry)
    }

    /// Verify the chain. `Ok(None)` when intact, `Ok(Some(seq))` at the first broken entry.
    ///
    /// Reports the *first* break rather than every mismatch, because one altered entry invalidates
    /// every hash after it — listing them all would bury the one that matters.
    pub fn verify(&self) -> Result<Option<u64>> {
        let mut prev = GENESIS.to_owned();
        for (i, entry) in self.entries()?.iter().enumerate() {
            let expected_seq = i as u64 + 1;
            if entry.seq != expected_seq {
                // A gap or reorder is tampering even if each surviving hash is self-consistent.
                return Ok(Some(expected_seq));
            }
            let expected = hash_entry(
                &prev,
                entry.seq,
                &entry.at,
                &entry.action,
                &entry.actor,
                &entry.subject,
                &entry.detail,
            );
            if expected != entry.hash {
                return Ok(Some(entry.seq));
            }
            prev = entry.hash.clone();
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("coderoute-audit-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join(name);
        let _ = std::fs::remove_file(&p);
        p
    }

    fn seeded(p: &std::path::Path) -> AuditLog {
        let log = AuditLog::at(p);
        log.append("2026-08-04T00:00:00Z", "tenant.created", "root", "acme", "")
            .unwrap();
        log.append(
            "2026-08-04T00:01:00Z",
            "key.issued",
            "root",
            "a1b2c3d4",
            "label=prod",
        )
        .unwrap();
        log.append(
            "2026-08-04T00:02:00Z",
            "key.revoked",
            "root",
            "a1b2c3d4",
            "leaked",
        )
        .unwrap();
        log
    }

    #[test]
    fn entries_round_trip_in_order() {
        let p = path("order.jsonl");
        let log = seeded(&p);
        let entries = log.entries().unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].action, "tenant.created");
        assert_eq!(entries[2].detail, "leaked");
        assert_eq!(
            entries.iter().map(|e| e.seq).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn an_intact_chain_verifies() {
        let p = path("intact.jsonl");
        let log = seeded(&p);
        assert_eq!(log.verify().unwrap(), None);
    }

    #[test]
    fn an_empty_log_verifies_and_reports_genesis() {
        // Distinguishable from a log whose first entry chained from nothing.
        let log = AuditLog::at(path("empty.jsonl"));
        assert_eq!(log.verify().unwrap(), None);
        assert_eq!(log.tip().unwrap(), GENESIS);
        assert!(log.entries().unwrap().is_empty());
    }

    #[test]
    fn editing_an_entry_is_detected_at_that_entry() {
        // The casual tampering this defeats: opening the file and changing a field.
        let p = path("edited.jsonl");
        let log = seeded(&p);

        let mut lines: Vec<String> = std::fs::read_to_string(&p)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        let mut second: Entry = serde_json::from_str(&lines[1]).unwrap();
        second.detail = "label=innocuous".into();
        lines[1] = serde_json::to_string(&second).unwrap();
        std::fs::write(&p, lines.join("\n") + "\n").unwrap();

        assert_eq!(
            log.verify().unwrap(),
            Some(2),
            "the altered entry's own hash no longer matches its contents"
        );
    }

    #[test]
    fn deleting_a_middle_entry_is_detected() {
        // Removal is the tampering that matters most — hiding an action rather than changing one.
        let p = path("deleted.jsonl");
        let log = seeded(&p);

        let lines: Vec<String> = std::fs::read_to_string(&p)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        std::fs::write(&p, format!("{}\n{}\n", lines[0], lines[2])).unwrap();

        assert_eq!(
            log.verify().unwrap(),
            Some(2),
            "the surviving entry's seq no longer matches its position"
        );
    }

    #[test]
    fn truncating_the_tail_is_not_detected_by_the_chain_alone() {
        // The honest limit, pinned so nobody mistakes this for tamper-proof. Dropping the LAST
        // entries leaves a shorter but internally consistent chain. Only an external anchor
        // catches it — which is what `tip()` is for, and why anchoring is an operational practice
        // this module cannot enforce.
        let p = path("truncated.jsonl");
        let log = seeded(&p);
        let tip_before = log.tip().unwrap();

        let lines: Vec<String> = std::fs::read_to_string(&p)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        std::fs::write(&p, format!("{}\n", lines[0])).unwrap();

        assert_eq!(
            log.verify().unwrap(),
            None,
            "a truncated chain is self-consistent — the chain alone cannot see this"
        );
        assert_ne!(
            log.tip().unwrap(),
            tip_before,
            "but the tip changed, which is exactly what an external anchor would catch"
        );
    }

    #[test]
    fn a_malformed_line_is_an_error_rather_than_a_skip() {
        // Skipping it would let an attacker corrupt an entry into unparseability and have it
        // vanish from every read — deletion with extra steps.
        let p = path("malformed.jsonl");
        let log = seeded(&p);
        let mut content = std::fs::read_to_string(&p).unwrap();
        content.push_str("{ not valid json\n");
        std::fs::write(&p, content).unwrap();

        assert!(log.entries().is_err());
        assert!(
            log.verify().is_err(),
            "verification must not silently pass over it"
        );
    }

    #[test]
    fn field_boundaries_cannot_be_shifted() {
        // Without a separator, subject="ab",detail="" and subject="a",detail="b" would hash
        // identically, letting an attacker move a boundary while keeping the chain valid.
        let a = hash_entry(GENESIS, 1, "t", "act", "actor", "ab", "");
        let b = hash_entry(GENESIS, 1, "t", "act", "actor", "a", "b");
        assert_ne!(a, b);
    }

    #[test]
    fn the_hash_covers_the_predecessor() {
        // Otherwise each entry is only self-consistent and reordering would go unnoticed.
        let with_genesis = hash_entry(GENESIS, 2, "t", "a", "b", "c", "d");
        let with_other = hash_entry("someotherhash", 2, "t", "a", "b", "c", "d");
        assert_ne!(with_genesis, with_other);
    }

    #[test]
    fn appending_after_a_restart_continues_the_chain() {
        // The log is reopened by path each time, so a restart must not fork the chain.
        let p = path("restart.jsonl");
        let first = AuditLog::at(&p);
        first
            .append("2026-08-04T00:00:00Z", "tenant.created", "root", "acme", "")
            .unwrap();
        let tip = first.tip().unwrap();

        let second = AuditLog::at(&p);
        let entry = second
            .append("2026-08-04T00:05:00Z", "key.issued", "root", "k1", "")
            .unwrap();
        assert_eq!(entry.seq, 2);
        assert_eq!(second.verify().unwrap(), None);
        assert_ne!(second.tip().unwrap(), tip);
    }
}
