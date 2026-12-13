"""The keys of the store. This is the one place that knows the layout of datasets, runs, judgements, verdicts and jobs.

::

    datasets/<name>/<version>/dataset.json, cases.jsonl, facts.jsonl, changes.jsonl
    datasets/<name>/<version>/source/<file name>   the workbook the version was imported from
    runs/<run id>/manifest.json
    runs/<run id>/trajectories/<case id>.json
    judgements/<judge run id>/manifest.json
    judgements/<judge run id>/cases/<run id>/<case id>.json
    verdicts/<first 2 hex>/<hash>.json
    jobs/<job id>/status.json
    locks/<resource>.json   a lease marker, the fallback for the run slot when there is no Redis
"""

from __future__ import annotations

import re

_ID: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_HASH: re.Pattern[str] = re.compile(r"^[0-9a-f]{16,64}$")

DATASET_JSON: str = "dataset.json"
CASES_JSONL: str = "cases.jsonl"
FACTS_JSONL: str = "facts.jsonl"
CHANGES_JSONL: str = "changes.jsonl"


def check_id(kind: str, value: str) -> str:
    """An identifier that is safe in a key. The message names the kind and never echoes the value."""

    if not _ID.fullmatch(value) or ".." in value:
        raise ValueError(f"{kind} is not a valid identifier (letters, digits, '.', '_' and '-', at most 80 characters)")
    return value


def dataset_prefix(name: str, version: str) -> str:
    return f"datasets/{check_id('dataset name', name)}/{check_id('dataset version', version)}/"


_FILE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,119}$")


def check_file_name(value: str) -> str:
    """A file name that is safe in a key: no folders. The message never echoes the value."""

    if not _FILE.fullmatch(value) or ".." in value:
        raise ValueError("file name is not valid (letters, digits, '.', '_', '-' and spaces, at most 120 characters)")
    return value


def dataset_source_prefix(name: str, version: str) -> str:
    return f"{dataset_prefix(name, version)}source/"


def dataset_source_key(name: str, version: str, file_name: str) -> str:
    return f"{dataset_source_prefix(name, version)}{check_file_name(file_name)}"


def dataset_versions_prefix(name: str) -> str:
    return f"datasets/{check_id('dataset name', name)}/"


def lock_key(resource: str) -> str:
    return f"locks/{check_id('lock resource', resource)}.json"


def run_prefix(run_id: str) -> str:
    return f"runs/{check_id('run id', run_id)}/"


def run_manifest_key(run_id: str) -> str:
    return f"{run_prefix(run_id)}manifest.json"


def trajectories_prefix(run_id: str) -> str:
    return f"{run_prefix(run_id)}trajectories/"


def trajectory_key(run_id: str, case_id: str) -> str:
    return f"{trajectories_prefix(run_id)}{check_id('case id', case_id)}.json"


def judgement_prefix(judge_run_id: str) -> str:
    return f"judgements/{check_id('judge run id', judge_run_id)}/"


def judge_manifest_key(judge_run_id: str) -> str:
    return f"{judgement_prefix(judge_run_id)}manifest.json"


def judge_summary_key(judge_run_id: str) -> str:
    return f"{judgement_prefix(judge_run_id)}summary.json"


def calibration_key(calibration_id: str) -> str:
    return f"calibrations/{check_id('calibration id', calibration_id)}.json"


def calibration_labels_key(calibration_id: str) -> str:
    return f"calibrations/{check_id('calibration id', calibration_id)}/labels.json"


def calibrations_prefix() -> str:
    return "calibrations/"


def trace_index_key(judge_run_id: str) -> str:
    return f"{judgement_prefix(judge_run_id)}traces.json"


def score_export_key(judge_run_id: str) -> str:
    return f"{judgement_prefix(judge_run_id)}langfuse-scores.json"


def judge_profile_key(judge_run_id: str) -> str:
    return f"{judgement_prefix(judge_run_id)}profile.json"


def reports_prefix(judge_run_id: str) -> str:
    return f"{judgement_prefix(judge_run_id)}reports/"


def report_key(judge_run_id: str, file_name: str) -> str:
    return f"{reports_prefix(judge_run_id)}{check_file_name(file_name)}"


def case_results_prefix(judge_run_id: str, run_id: str) -> str:
    return f"{judgement_prefix(judge_run_id)}cases/{check_id('run id', run_id)}/"


def case_result_key(judge_run_id: str, run_id: str, case_id: str) -> str:
    return f"{case_results_prefix(judge_run_id, run_id)}{check_id('case id', case_id)}.json"


def verdict_cache_key(key_hash: str) -> str:
    if not _HASH.fullmatch(key_hash):
        raise ValueError("a verdict cache key is a lowercase hex hash of 16 to 64 characters")
    return f"verdicts/{key_hash[:2]}/{key_hash}.json"


def job_status_key(job_id: str) -> str:
    return f"jobs/{check_id('job id', job_id)}/status.json"
