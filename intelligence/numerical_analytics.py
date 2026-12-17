"""Evidence-grounded numerical analytics engine for LEDIS."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from core.models import FactRecord
from intelligence.config import IntelligenceConfig
from intelligence.contradictions import (
    _extract_basis_profile,
    _extract_comparable_numeric,
    _extract_iso_date,
    _fact_state_digest_entry,
    _norm_condition,
    _norm_entity,
    _norm_metric,
    _norm_period,
)
from intelligence.schemas import (
    NumericalAnalyticsReport,
    NumericalCoverageStats,
    NumericalMetricSummary,
    NumericalObservation,
    NumericalOutlier,
    NumericalTrend,
)
from intelligence.store import IntelligenceStore
from intelligence.vector_index import compute_corpus_fingerprint
from repository.contracts import CollectionReader

_NON_ADDITIVE_UNITS = frozenset({"percent", "ratio", "bps", "multiple"})
_NON_ADDITIVE_METRIC_RE = re.compile(
    r"\b(?:margin|rate|ratio|percent|percentage|yield|roe|roa|roic|eps|multiple|bps)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"^(?:fy)?(\d{4})$")
_QUARTER_RE = re.compile(r"^q([1-4])(\d{4})$")
_YEAR_QUARTER_RE = re.compile(r"^(\d{4})q([1-4])$")
_YM_RE = re.compile(r"^(\d{4})-(\d{2})$")
_YMD_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def _decimal_str(val: Decimal) -> str:
    normalized = val.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _median_decimal(sorted_vals: list[Decimal]) -> Decimal:
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / Decimal("2")


def _period_sort_key(period: str | None) -> tuple[int, int, int] | None:
    """Return an unambiguous chronological sort key (year, month, day) or None if ambiguous."""
    if not period:
        return None
    p = period.strip().lower()
    m = _YMD_RE.match(p)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _YM_RE.match(p)
    if m:
        return (int(m.group(1)), int(m.group(2)), 1)
    m = _QUARTER_RE.match(p)
    if m:
        return (int(m.group(2)), int(m.group(1)) * 3, 1)
    m = _YEAR_QUARTER_RE.match(p)
    if m:
        return (int(m.group(1)), int(m.group(2)) * 3, 1)
    m = _YEAR_RE.match(p)
    if m:
        return (int(m.group(1)), 12, 31)
    return None


def _group_verification_status(
    statuses: set[str],
) -> Literal["verified", "unverified", "mixed"]:
    if statuses == {"verified"}:
        return "verified"
    if "verified" in statuses:
        return "mixed"
    return "unverified"


def _is_summable(unit_family: str, metric: str) -> tuple[bool, str | None]:
    if unit_family in _NON_ADDITIVE_UNITS:
        return False, f"Sum omitted: unit '{unit_family}' is non-additive."
    if _NON_ADDITIVE_METRIC_RE.search(metric):
        return False, f"Sum omitted: metric '{metric}' is a ratio, rate, or margin."
    return True, None


def _cache_path(store: IntelligenceStore, collection_id: str, include_unverified: bool) -> Path:
    safe_col = re.sub(r"[^A-Za-z0-9_.-]+", "_", collection_id)
    suffix = "all" if include_unverified else "verified"
    return store.config.core.processed_dir / "numerical_analytics" / f"{safe_col}_{suffix}.json"


def analyze_numerical_facts(
    reader: CollectionReader,
    store: IntelligenceStore,
    config: IntelligenceConfig | None = None,
    *,
    document_id: str | None = None,
    include_unverified: bool = True,
    force_rebuild: bool = False,
    max_facts: int = 50_000,
) -> NumericalAnalyticsReport:
    """Compute evidence-grounded numerical summaries, trends, and outliers for a collection."""
    collection_id = reader.collection_id
    if not isinstance(collection_id, str) or not collection_id.strip():
        raise ValueError("reader.collection_id must be a nonblank string")
    if document_id is not None and (not isinstance(document_id, str) or not document_id.strip()):
        raise ValueError("document_id must be nonblank when provided")
    if config is not None and store.config.core.processed_dir != config.core.processed_dir:
        raise ValueError("store and config must point to the same processed_dir")
    if type(max_facts) is not int or max_facts < 1:
        raise ValueError("max_facts must be a positive integer")

    corpus_fingerprint = compute_corpus_fingerprint(reader)
    warnings: list[str] = []

    with tempfile.TemporaryDirectory(prefix="ledis_num_") as tmp_dir:
        staging_path = Path(tmp_dir) / "num_staging.sqlite3"
        conn = sqlite3.connect(str(staging_path))
        try:
            conn.execute(
                """
                CREATE TABLE num_facts (
                    fact_id TEXT PRIMARY KEY,
                    group_key TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    entity TEXT,
                    period TEXT,
                    unit_family TEXT NOT NULL,
                    basis_sig TEXT NOT NULL,
                    condition TEXT NOT NULL,
                    val_str TEXT NOT NULL,
                    obs_json TEXT NOT NULL,
                    verification_status TEXT NOT NULL
                ) STRICT
                """
            )
            conn.execute("CREATE INDEX idx_num_group ON num_facts(group_key)")

            state_entries: list[str] = []
            facts_considered = 0
            rejected_excluded = 0
            unverified_count = 0
            non_comparable_excluded = 0
            seen_fact_ids: set[str] = set()
            limit_reached = False

            with conn:
                for fact in store.iter_merged_facts(reader, document_id=document_id, include_rejected=True):
                    if fact.collection_id != collection_id:
                        raise ValueError(
                            f"Fact {fact.fact_id} belongs to {fact.collection_id!r}, expected {collection_id!r}"
                        )
                    state_entries.append(_fact_state_digest_entry(fact))

                    if fact.verification_status == "rejected":
                        rejected_excluded += 1
                        continue
                    if not include_unverified and fact.verification_status != "verified":
                        unverified_count += 1
                        continue
                    if fact.fact_id in seen_fact_ids:
                        continue
                    seen_fact_ids.add(fact.fact_id)

                    if facts_considered >= max_facts:
                        limit_reached = True
                        continue

                    if _extract_iso_date(fact) is not None:
                        continue

                    metric = _norm_metric(fact.metric)
                    parsed = _extract_comparable_numeric(fact)
                    if metric is None or parsed is None:
                        if fact.normalized_value is not None or fact.unit is not None:
                            non_comparable_excluded += 1
                        continue

                    unit_family, endpoints = parsed
                    if len(endpoints) != 1:
                        non_comparable_excluded += 1
                        continue
                    val = endpoints[0]
                    if not val.is_finite():
                        non_comparable_excluded += 1
                        continue

                    facts_considered += 1
                    if fact.verification_status != "verified":
                        unverified_count += 1

                    entity = _norm_entity(fact.entity)
                    period = _norm_period(fact)
                    basis_profile = _extract_basis_profile(fact)
                    basis_sig = json.dumps(basis_profile, sort_keys=True) if basis_profile else ""
                    condition = _norm_condition(fact.condition)

                    group_key = json.dumps(
                        [metric, entity or "", period or "", unit_family, basis_sig, condition],
                        ensure_ascii=False,
                    )
                    obs = NumericalObservation(
                        fact_id=fact.fact_id,
                        document_id=fact.document_id,
                        page_number=fact.page_number,
                        raw_value=fact.raw_value,
                        normalized_value=_decimal_str(val),
                        unit=fact.unit,
                        evidence_text=fact.evidence_text,
                        verification_status=fact.verification_status,
                    )
                    conn.execute(
                        """
                        INSERT INTO num_facts (
                            fact_id, group_key, metric, entity, period, unit_family,
                            basis_sig, condition, val_str, obs_json, verification_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            fact.fact_id,
                            group_key,
                            metric,
                            entity,
                            period,
                            unit_family,
                            basis_sig,
                            condition,
                            _decimal_str(val),
                            obs.model_dump_json(),
                            fact.verification_status,
                        ),
                    )

            state_hasher = hashlib.sha256()
            for entry_json in sorted(state_entries):
                state_hasher.update(entry_json.encode("utf-8"))
                state_hasher.update(b"\n")
            fact_state_digest = state_hasher.hexdigest()

            cache_file = _cache_path(store, collection_id, include_unverified)
            if document_id is None and not force_rebuild and cache_file.exists():
                try:
                    cached = NumericalAnalyticsReport.model_validate_json(cache_file.read_text(encoding="utf-8"))
                    if (
                        cached.collection_id == collection_id
                        and cached.corpus_fingerprint == corpus_fingerprint
                        and cached.fact_state_digest == fact_state_digest
                        and cached.include_unverified == include_unverified
                    ):
                        return cached
                except Exception:
                    pass

            if rejected_excluded:
                warnings.append(f"Excluded {rejected_excluded} rejected fact(s) from numerical analytics.")
            if limit_reached:
                warnings.append(f"Fact limit ({max_facts}) reached; numerical analytics may be incomplete.")

            summaries: list[NumericalMetricSummary] = []
            outliers: list[NumericalOutlier] = []
            insufficient_data_groups = 0

            # Series map for trends: (metric, entity, unit_family, basis_sig, condition) -> list[(period, sort_key, mean_val, obs_tuple, status)]
            series_map: dict[
                tuple[str, str | None, str, str, str],
                list[tuple[str, tuple[int, int, int], Decimal, tuple[NumericalObservation, ...], Literal["verified", "unverified", "mixed"]]],
            ] = {}

            group_keys = [
                r[0]
                for r in conn.execute("SELECT DISTINCT group_key FROM num_facts ORDER BY group_key").fetchall()
            ]

            for gkey in group_keys:
                rows = conn.execute(
                    """
                    SELECT metric, entity, period, unit_family, basis_sig, condition, val_str, obs_json, verification_status
                    FROM num_facts
                    WHERE group_key = ?
                    ORDER BY fact_id
                    """,
                    (gkey,),
                ).fetchall()
                if not rows:
                    continue

                metric, entity, period, unit_family, basis_sig, condition = rows[0][:6]
                vals: list[Decimal] = []
                observations: list[NumericalObservation] = []
                statuses: set[str] = set()

                for row in rows:
                    try:
                        vals.append(Decimal(row[6]))
                    except InvalidOperation:
                        continue
                    observations.append(NumericalObservation.model_validate_json(row[7]))
                    statuses.add(row[8])

                if not vals:
                    continue

                sorted_vals = sorted(vals)
                min_v = sorted_vals[0]
                max_v = sorted_vals[-1]
                total_v = sum(vals, Decimal("0"))
                mean_v = total_v / Decimal(len(vals))
                median_v = _median_decimal(sorted_vals)
                v_status = _group_verification_status(statuses)

                summable, omit_reason = _is_summable(unit_family, metric)
                sum_v_str = _decimal_str(total_v) if summable else None

                sort_key = _period_sort_key(period)
                latest_v_str = _decimal_str(mean_v) if sort_key is not None else None

                summaries.append(
                    NumericalMetricSummary(
                        collection_id=collection_id,
                        metric=metric,
                        entity=entity,
                        period=period,
                        unit=unit_family,
                        basis_signature=basis_sig,
                        condition=condition,
                        observation_count=len(vals),
                        min_value=_decimal_str(min_v),
                        max_value=_decimal_str(max_v),
                        mean_value=_decimal_str(mean_v),
                        median_value=_decimal_str(median_v),
                        sum_value=sum_v_str,
                        sum_omitted_reason=omit_reason,
                        latest_value=latest_v_str,
                        verification_status=v_status,
                        observations=tuple(observations),
                    )
                )

                if len(vals) < 2:
                    insufficient_data_groups += 1

                if period is not None and sort_key is not None:
                    s_key = (metric, entity, unit_family, basis_sig, condition)
                    series_map.setdefault(s_key, []).append(
                        (period, sort_key, mean_v, tuple(observations), v_status)
                    )

                # Conservative outlier detection: Modified Z-score via MAD, requiring n >= 4.
                if len(vals) >= 4:
                    abs_devs = sorted(abs(v - median_v) for v in vals)
                    mad = _median_decimal(abs_devs)
                    if mad > Decimal("0"):
                        for val, obs in zip(vals, observations):
                            mod_z = (Decimal("0.6745") * abs(val - median_v)) / mad
                            if mod_z > Decimal("3.5"):
                                outliers.append(
                                    NumericalOutlier(
                                        collection_id=collection_id,
                                        metric=metric,
                                        entity=entity,
                                        period=period,
                                        unit=unit_family,
                                        method="modified_z_score_mad",
                                        observation=obs,
                                        group_median=_decimal_str(median_v),
                                        group_observation_count=len(vals),
                                        note=(
                                            f"Statistical outlier (modified Z-score { _decimal_str(mod_z) } > 3.5); "
                                            "observational only, not proof of error."
                                        ),
                                    )
                                )

            trends: list[NumericalTrend] = []
            trend_groups = 0
            for (metric, entity, unit_family, basis_sig, condition), pts in sorted(
                series_map.items(), key=lambda x: (x[0][0], x[0][1] or "", x[0][2])
            ):
                if len(pts) < 2:
                    continue
                pts_sorted = sorted(pts, key=lambda p: p[1])
                trend_groups += 1
                for idx in range(len(pts_sorted) - 1):
                    p_from, _, v_from, obs_from, st_from = pts_sorted[idx]
                    p_to, _, v_to, obs_to, st_to = pts_sorted[idx + 1]
                    abs_chg = v_to - v_from
                    if abs_chg > Decimal("0"):
                        direction: Literal["increase", "decrease", "stable"] = "increase"
                    elif abs_chg < Decimal("0"):
                        direction = "decrease"
                    else:
                        direction = "stable"

                    pct_chg_str: str | None = None
                    pct_note: str | None = None
                    if v_from != Decimal("0"):
                        pct = (abs_chg / abs(v_from)) * Decimal("100")
                        pct_chg_str = _decimal_str(pct)
                    else:
                        pct_note = "Percentage change undefined because baseline value is zero."

                    combined_st = _group_verification_status({st_from, st_to})
                    trends.append(
                        NumericalTrend(
                            collection_id=collection_id,
                            metric=metric,
                            entity=entity,
                            unit=unit_family,
                            basis_signature=basis_sig,
                            condition=condition,
                            from_period=p_from,
                            to_period=p_to,
                            from_value=_decimal_str(v_from),
                            to_value=_decimal_str(v_to),
                            absolute_change=_decimal_str(abs_chg),
                            percentage_change=pct_chg_str,
                            percentage_change_note=pct_note,
                            direction=direction,
                            verification_status=combined_st,
                            supporting_observations=obs_from + obs_to,
                        )
                    )

            coverage = NumericalCoverageStats(
                facts_considered=facts_considered,
                rejected_excluded=rejected_excluded,
                unverified_count=unverified_count,
                non_comparable_excluded=non_comparable_excluded,
                comparable_groups=len(summaries),
                insufficient_data_groups=insufficient_data_groups,
                trend_groups=trend_groups,
                outliers_detected=len(outliers),
            )

            report = NumericalAnalyticsReport(
                collection_id=collection_id,
                corpus_fingerprint=corpus_fingerprint,
                fact_state_digest=fact_state_digest,
                include_unverified=include_unverified,
                metric_summaries=tuple(summaries),
                trends=tuple(trends),
                outliers=tuple(outliers),
                coverage=coverage,
                warnings=tuple(dict.fromkeys(warnings)),
            )

            if document_id is None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_cache = cache_file.with_suffix(".tmp")
                tmp_cache.write_text(report.model_dump_json(indent=2), encoding="utf-8")
                os.replace(tmp_cache, cache_file)

            return report
        finally:
            conn.close()
