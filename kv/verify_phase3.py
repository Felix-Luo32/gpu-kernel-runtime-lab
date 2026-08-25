"""Independent checksum and artifact-layout verifier for Phase 3."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED_FILES = {
    "command.txt",
    "environment.txt",
    "preflight.txt",
    "postflight.txt",
    "status.txt",
    "checksum.txt",
    "checksum_verification.txt",
}
REQUIRED_DIRS = {"raw_logs", "results"}
ALLOWED_STATUS = {"VALID", "EXPLORATORY", "BLOCKED", "INVALID"}


def trailing_whitespace_files() -> list[str]:
    offenders: list[str] = []
    for path in sorted(p for p in ROOT.rglob("*") if p.is_file()):
        data = path.read_bytes()
        for line_number, raw in enumerate(data.splitlines(keepends=True), 1):
            body = raw.rstrip(b"\r\n")
            if body.endswith((b" ", b"\t", b"\r")):
                offenders.append(f"{path.relative_to(ROOT).as_posix()}:{line_number}")
                break
    return offenders


def verify(exp: Path) -> tuple[bool, list[str]]:
    problems: list[str] = []
    missing = sorted(name for name in REQUIRED_FILES if not (exp / name).is_file())
    problems.extend(f"missing_file:{name}" for name in missing)
    missing_dirs = sorted(name for name in REQUIRED_DIRS if not (exp / name).is_dir())
    problems.extend(f"missing_dir:{name}" for name in missing_dirs)
    status = (exp / "status.txt").read_text(encoding="utf-8").strip() if (exp / "status.txt").exists() else ""
    if status not in ALLOWED_STATUS:
        problems.append(f"invalid_status:{status!r}")
    checksum = exp / "checksum.txt"
    if checksum.exists():
        expected: dict[str, str] = {}
        for line in checksum.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, relative = line.split("  ", 1)
                expected[relative] = digest
        if "checksum.txt" in expected or "checksum_verification.txt" in expected:
            problems.append("manifest_self_reference")
        actual: dict[str, str] = {}
        for path in sorted(
            p
            for p in exp.rglob("*")
            if p.is_file() and p.name not in {"checksum.txt", "checksum_verification.txt"}
        ):
            actual[path.relative_to(exp).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected != actual:
            problems.append("checksum_mismatch")
        verification_path = exp / "checksum_verification.txt"
        if verification_path.exists():
            verification: dict[str, str] = {}
            for line in verification_path.read_text(encoding="utf-8").splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    verification[key] = value
            if verification.get("verified") != "True":
                problems.append("checksum_verification_not_true")
            expected_detail = f"verified_files={len(expected)}"
            if verification.get("detail") != expected_detail:
                problems.append(
                    f"checksum_verification_detail:{verification.get('detail')!r}!={expected_detail!r}"
                )
    summary_files = sorted((exp / "results").glob("summary.json"))
    for path in summary_files:
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("gpu_metrics_collected") is not False:
            problems.append("gpu_metric_claim_present")
    return not problems, problems


def main() -> int:
    if not (ROOT / "preflight_smi.txt").is_file() or not (ROOT / "preflight_topo.txt").is_file():
        print("FAIL top-level preflight_smi.txt/preflight_topo.txt missing")
        return 1
    whitespace = trailing_whitespace_files()
    if whitespace:
        print(f"FAIL trailing_whitespace={whitespace}")
        return 1
    experiments = sorted(path for path in (ROOT / "experiments").iterdir() if path.is_dir())
    if not experiments:
        print("FAIL no experiments")
        return 1
    failed = False
    for exp in experiments:
        ok, problems = verify(exp)
        if not ok:
            failed = True
        print(f"{'OK' if ok else 'FAIL'} {exp.name} status={(exp / 'status.txt').read_text(encoding='utf-8').strip() if (exp / 'status.txt').exists() else '<missing>'} problems={problems}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())