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
_COMPONENT_QUALIFIER_RE = re.compile(
    r"\b(?:segment|region|division|tranche|installment|facility|component|subsidiary|line\s+item|category|department|branch)\b[^0-9\n.;:]{0,40}",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"^(?:fy)?(\d{4})$")
_QUARTER_RE = re.compile(r"^q([1-4])(\d{4})$")
_YEAR_QUARTER_RE = re.compile(r"^(\d{4})q([1-4])$")
_YM_RE = re.compile(r"^(\d{4})-(\d{2})$")
_YMD_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_SQL_BATCH_SIZE = 256


def _decimal_str(val: Decimal) -> str:
    normalized = val.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _compare_decimal_strings(a: str, b: str) -> int:
    """Exact Decimal comparator for SQLite custom collation (no float conversion)."""
    da = Decimal(a)
    db = Decimal(b)
    if da < db:
        return -1
    if da > db:
        return 1
    return 0


def _decimal_sort_key(val: Decimal) -> str:
    """Encode any finite Decimal into a string whose lexicographical order matches numeric order."""
    norm = val.normalize()
    if norm == 0:
        return "1"
    tup = norm.as_tuple()
    assert isinstance(tup.exponent, int)
    digits_str = "".join(str(d) for d in tup.digits)
    exp = len(tup.digits) + tup.exponent - 1
    if tup.sign == 0:
        return f"2{exp + 1_000_000_000_000:013d}{digits_str}"
    inv_exp = f"{1_000_000_000_000 - exp:013d}"
    inv_digits = "".join(str(9 - d) for d in tup.digits)
    return f"0{inv_exp}{inv_digits}:"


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
    has_verified: bool,
    has_unverified: bool,
) -> Literal["verified", "unverified", "mixed"]:
    if has_verified and not has_unverified:
        return "verified"
    if has_verified and has_unverified:
        return "mixed"
    return "unverified"


def _is_metric_additive(unit_family: str, metric: str) -> tuple[bool, str | None]:
    if unit_family in _NON_ADDITIVE_UNITS:
        return False, f"Sum omitted: unit '{unit_family}' is non-additive."
    if _NON_ADDITIVE_METRIC_RE.search(metric):
        return False, f"Sum omitted: metric '{metric}' is a ratio, rate, or margin."
    return True, None


def _component_label(evidence_text: str) -> str | None:
    m = _COMPONENT_QUALIFIER_RE.search(evidence_text)
    if not m:
        return None
    cleaned = re.sub(r"\s+", " ", m.group(0).strip().lower())
    return cleaned or None


def _can_sum_group(
    *,
    unit_family: str,
    metric: str,
    entity: str | None,
    count: int,
    same_page: bool,
    distinct_component_count: int,
    all_have_component_labels: bool,
    observations_truncated: bool,
) -> tuple[bool, str | None]:
    metric_ok, metric_reason = _is_metric_additive(unit_family, metric)
    if not metric_ok:
        return False, metric_reason
    if entity is None:
        return False, "Sum omitted: entity identity is missing and additive relationship is unestablished."
    if count == 1:
        return True, None
    if observations_truncated:
        return False, "Sum omitted: group exceeded observation provenance cap to verify non-overlapping components."
    if same_page and all_have_component_labels and distinct_component_count == count:
        return True, None
    return (
        False,
        "Sum omitted: multiple observations may be repeated or overlapping reports rather than distinct non-overlapping components.",
    )


def _median_from_sorted_table(
    read_conn: sqlite3.Connection,
    group_key: str,
    count: int,
) -> Decimal:
    mid = count // 2
    if count % 2 == 1:
        row = read_conn.execute(
            "SELECT val_str FROM num_facts WHERE group_key = ? ORDER BY val_str COLLATE DECIMAL_NUM ASC, fact_id ASC LIMIT 1 OFFSET ?",
            (group_key, mid),
        ).fetchone()
        assert row is not None
        return Decimal(row[0])
    rows = read_conn.execute(
        "SELECT val_str FROM num_facts WHERE group_key = ? ORDER BY val_str COLLATE DECIMAL_NUM ASC, fact_id ASC LIMIT 2 OFFSET ?",
        (group_key, mid - 1),
    ).fetchall()
    assert len(rows) == 2
    return (Decimal(rows[0][0]) + Decimal(rows[1][0])) / Decimal("2")


def _mad_from_sorted_table(
    read_conn: sqlite3.Connection,
    group_key: str,
    median_v: Decimal,
    count: int,
) -> Decimal:
    """Compute MAD without holding all group values in Python memory."""
    read_conn.execute("DELETE FROM temp_devs")
    cur = read_conn.execute(
        "SELECT val_str FROM num_facts WHERE group_key = ?",
        (group_key,),
    )
    while True:
        batch = cur.fetchmany(_SQL_BATCH_SIZE)
        if not batch:
            break
        dev_rows = []
        for (v_str,) in batch:
            dev = abs(Decimal(v_str) - median_v)
            dev_rows.append((_decimal_sort_key(dev), _decimal_str(dev)))
        read_conn.executemany("INSERT INTO temp_devs (dev_sort_key, dev_str) VALUES (?, ?)", dev_rows)

    mid = count // 2
    if count % 2 == 1:
        row = read_conn.execute(
            "SELECT dev_str FROM temp_devs ORDER BY dev_str COLLATE DECIMAL_NUM ASC LIMIT 1 OFFSET ?",
            (mid,),
        ).fetchone()
        assert row is not None
        return Decimal(row[0])
    rows = read_conn.execute(
        "SELECT dev_str FROM temp_devs ORDER BY dev_str COLLATE DECIMAL_NUM ASC LIMIT 2 OFFSET ?",
        (mid - 1,),
    ).fetchall()
    assert len(rows) == 2
    return (Decimal(rows[0][0]) + Decimal(rows[1][0])) / Decimal("2")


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
    max_groups: int = 10_000,
    max_observations_per_group: int = 500,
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
    if type(max_groups) is not int or max_groups < 1:
        raise ValueError("max_groups must be a positive integer")
    if type(max_observations_per_group) is not int or max_observations_per_group < 1:
        raise ValueError("max_observations_per_group must be a positive integer")

    corpus_fingerprint = compute_corpus_fingerprint(reader)
    warnings: list[str] = []

    with tempfile.TemporaryDirectory(prefix="ledis_num_") as tmp_dir:
        staging_path = Path(tmp_dir) / "num_staging.sqlite3"
        conn = sqlite3.connect(str(staging_path))
        read_conn = sqlite3.connect(str(staging_path))
        conn.create_collation("DECIMAL_NUM", _compare_decimal_strings)
        read_conn.create_collation("DECIMAL_NUM", _compare_decimal_strings)
        try:
            conn.execute(
                """
                CREATE TABLE state_entries (
                    entry TEXT NOT NULL
                ) STRICT
                """
            )
            conn.execute("CREATE INDEX idx_state_entry ON state_entries(entry)")
            conn.execute(
                """
                CREATE TABLE seen_facts (
                    fact_id TEXT PRIMARY KEY
                ) STRICT
                """
            )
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
                    val_sort_key TEXT NOT NULL,
                    obs_json TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    comp_label TEXT,
                    verification_status TEXT NOT NULL
                ) STRICT
                """
            )
            conn.execute("CREATE INDEX idx_num_group_val ON num_facts(group_key, val_sort_key, fact_id)")
            conn.execute(
                """
                CREATE TABLE trend_points (
                    series_key TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    entity TEXT NOT NULL,
                    unit_family TEXT NOT NULL,
                    basis_sig TEXT NOT NULL,
                    condition TEXT NOT NULL,
                    period TEXT NOT NULL,
                    sort_year INTEGER NOT NULL,
                    sort_month INTEGER NOT NULL,
                    sort_day INTEGER NOT NULL,
                    mean_str TEXT NOT NULL,
                    obs_json_list TEXT NOT NULL,
                    has_verified INTEGER NOT NULL,
                    has_unverified INTEGER NOT NULL
                ) STRICT
                """
            )
            conn.execute(
                "CREATE INDEX idx_trend_series ON trend_points(series_key, sort_year, sort_month, sort_day)"
            )
            read_conn.execute(
                """
                CREATE TEMP TABLE temp_devs (
                    dev_sort_key TEXT NOT NULL,
                    dev_str TEXT NOT NULL
                ) STRICT
                """
            )
            read_conn.execute("CREATE INDEX idx_temp_devs ON temp_devs(dev_sort_key)")

            facts_considered = 0
            rejected_excluded = 0
            unverified_count = 0
            non_comparable_excluded = 0
            unknown_entity_count = 0
            limit_reached = False
            groups_limit_reached = False
            obs_cap_truncated = False

            with conn:
                for fact in store.iter_merged_facts(reader, document_id=document_id, include_rejected=True):
                    if fact.collection_id != collection_id:
                        raise ValueError(
                            f"Fact {fact.fact_id} belongs to {fact.collection_id!r}, expected {collection_id!r}"
                        )
                    conn.execute(
                        "INSERT INTO state_entries (entry) VALUES (?)",
                        (_fact_state_digest_entry(fact),),
                    )

                    if fact.verification_status == "rejected":
                        rejected_excluded += 1
                        continue
                    if not include_unverified and fact.verification_status != "verified":
                        unverified_count += 1
                        continue

                    cur = conn.execute(
                        "INSERT OR IGNORE INTO seen_facts (fact_id) VALUES (?)",
                        (fact.fact_id,),
                    )
                    if cur.rowcount == 0:
                        continue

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
                    if entity is None:
                        unknown_entity_count += 1
                        # Isolate missing-entity facts so unrelated entities are never averaged or trended together.
                        entity_group_token = f"__unknown__:{fact.fact_id}"
                    else:
                        entity_group_token = entity

                    period = _norm_period(fact)
                    basis_profile = _extract_basis_profile(fact)
                    basis_sig = json.dumps(basis_profile, sort_keys=True) if basis_profile else ""
                    condition = _norm_condition(fact.condition)

                    group_key = json.dumps(
                        [metric, entity_group_token, period or "", unit_family, basis_sig, condition],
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
                            basis_sig, condition, val_str, val_sort_key, obs_json,
                            document_id, page_number, comp_label, verification_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                            _decimal_sort_key(val),
                            obs.model_dump_json(),
                            fact.document_id,
                            fact.page_number,
                            _component_label(fact.evidence_text),
                            fact.verification_status,
                        ),
                    )

            # Incremental SHA-256 over deterministically ordered entries without Python list materialization.
            state_hasher = hashlib.sha256()
            state_cur = conn.execute("SELECT entry FROM state_entries ORDER BY entry ASC")
            while True:
                batch = state_cur.fetchmany(_SQL_BATCH_SIZE)
                if not batch:
                    break
                for (entry_json,) in batch:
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
            if unknown_entity_count:
                warnings.append(
                    f"{unknown_entity_count} numerical fact(s) lacked an explicit entity; kept separate and excluded from cross-fact entity aggregation and trend analysis."
                )
            if limit_reached:
                warnings.append(f"Fact limit ({max_facts}) reached; numerical analytics may be incomplete.")

            summaries: list[NumericalMetricSummary] = []
            outliers: list[NumericalOutlier] = []
            insufficient_data_groups = 0
            processed_groups = 0

            group_cur = conn.execute("SELECT DISTINCT group_key FROM num_facts ORDER BY group_key ASC")
            while True:
                group_batch = group_cur.fetchmany(_SQL_BATCH_SIZE)
                if not group_batch:
                    break
                for (gkey,) in group_batch:
                    if processed_groups >= max_groups:
                        groups_limit_reached = True
                        break
                    processed_groups += 1

                    # Stream rows within this group using read_conn without loading the full group at once.
                    row_cur = read_conn.execute(
                        """
                        SELECT metric, entity, period, unit_family, basis_sig, condition,
                               val_str, obs_json, document_id, page_number, comp_label, verification_status
                        FROM num_facts
                        WHERE group_key = ?
                        ORDER BY val_str COLLATE DECIMAL_NUM ASC, fact_id ASC
                        """,
                        (gkey,),
                    )

                    count = 0
                    metric = entity = period = unit_family = basis_sig = condition = ""
                    total_v = Decimal("0")
                    min_v: Decimal | None = None
                    max_v: Decimal | None = None
                    has_verified = False
                    has_unverified = False
                    first_doc_page: tuple[str, int] | None = None
                    same_page = True
                    comp_labels: set[str] = set()
                    all_have_comp = True
                    kept_observations: list[NumericalObservation] = []
                    group_obs_truncated = False

                    while True:
                        rows = row_cur.fetchmany(_SQL_BATCH_SIZE)
                        if not rows:
                            break
                        for row in rows:
                            if count == 0:
                                metric, entity, period, unit_family, basis_sig, condition = row[:6]
                            try:
                                val = Decimal(row[6])
                            except InvalidOperation:
                                continue
                            count += 1
                            total_v += val
                            if min_v is None or val < min_v:
                                min_v = val
                            if max_v is None or val > max_v:
                                max_v = val
                            if row[11] == "verified":
                                has_verified = True
                            else:
                                has_unverified = True

                            dp = (row[8], row[9])
                            if first_doc_page is None:
                                first_doc_page = dp
                            elif first_doc_page != dp:
                                same_page = False

                            clabel = row[10]
                            if clabel is None:
                                all_have_comp = False
                            else:
                                comp_labels.add(clabel)

                            if len(kept_observations) < max_observations_per_group:
                                kept_observations.append(NumericalObservation.model_validate_json(row[7]))
                            else:
                                group_obs_truncated = True
                                obs_cap_truncated = True

                    if count == 0 or min_v is None or max_v is None:
                        continue

                    mean_v = total_v / Decimal(count)
                    median_v = _median_from_sorted_table(read_conn, gkey, count)
                    v_status = _group_verification_status(has_verified, has_unverified)

                    summable, omit_reason = _can_sum_group(
                        unit_family=unit_family,
                        metric=metric,
                        entity=entity,
                        count=count,
                        same_page=same_page,
                        distinct_component_count=len(comp_labels),
                        all_have_component_labels=all_have_comp,
                        observations_truncated=group_obs_truncated,
                    )
                    sum_v_str = _decimal_str(total_v) if summable else None

                    sort_key = _period_sort_key(period)
                    # Only populate latest_value when a single actual observed value exists for an ordered period.
                    latest_v_str = _decimal_str(min_v) if (sort_key is not None and count == 1) else None

                    summaries.append(
                        NumericalMetricSummary(
                            collection_id=collection_id,
                            metric=metric,
                            entity=entity,
                            period=period,
                            unit=unit_family,
                            basis_signature=basis_sig,
                            condition=condition,
                            observation_count=count,
                            min_value=_decimal_str(min_v),
                            max_value=_decimal_str(max_v),
                            mean_value=_decimal_str(mean_v),
                            median_value=_decimal_str(median_v),
                            sum_value=sum_v_str,
                            sum_omitted_reason=omit_reason,
                            latest_value=latest_v_str,
                            verification_status=v_status,
                            observations=tuple(kept_observations),
                        )
                    )

                    if count < 2:
                        insufficient_data_groups += 1

                    # Never generate trends across unknown entities, ambiguous periods, or multi-observation periods.
                    if entity is not None and period is not None and sort_key is not None:
                        if count == 1:
                            s_key = json.dumps([metric, entity, unit_family, basis_sig, condition], ensure_ascii=False)
                            obs_json_list = json.dumps([o.model_dump() for o in kept_observations], ensure_ascii=False)
                            with conn:
                                conn.execute(
                                    """
                                    INSERT INTO trend_points (
                                        series_key, metric, entity, unit_family, basis_sig, condition,
                                        period, sort_year, sort_month, sort_day, mean_str, obs_json_list,
                                        has_verified, has_unverified
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        s_key,
                                        metric,
                                        entity,
                                        unit_family,
                                        basis_sig,
                                        condition,
                                        period,
                                        sort_key[0],
                                        sort_key[1],
                                        sort_key[2],
                                        _decimal_str(min_v),
                                        obs_json_list,
                                        1 if has_verified else 0,
                                        1 if has_unverified else 0,
                                    ),
                                )
                        else:
                            warnings.append(
                                f"Omitted period '{period}' for {metric} ({entity}, {unit_family}) from trend generation because it contains {count} observations requiring reconciliation."
                            )

                    # Conservative outlier detection: Modified Z-score via MAD, requiring count >= 4.
                    if count >= 4:
                        mad = _mad_from_sorted_table(read_conn, gkey, median_v, count)
                        if mad > Decimal("0"):
                            out_cur = read_conn.execute(
                                "SELECT val_str, obs_json FROM num_facts WHERE group_key = ? ORDER BY fact_id ASC",
                                (gkey,),
                            )
                            while True:
                                obatch = out_cur.fetchmany(_SQL_BATCH_SIZE)
                                if not obatch:
                                    break
                                for v_str, obs_json in obatch:
                                    val = Decimal(v_str)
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
                                                observation=NumericalObservation.model_validate_json(obs_json),
                                                group_median=_decimal_str(median_v),
                                                group_observation_count=count,
                                                note=(
                                                    f"Statistical outlier (modified Z-score {_decimal_str(mod_z)} > 3.5); "
                                                    "observational only, not proof of error."
                                                ),
                                            )
                                        )
                if groups_limit_reached:
                    break

            if groups_limit_reached:
                warnings.append(f"Group limit ({max_groups}) reached; numerical analytics may be incomplete.")
            if obs_cap_truncated:
                warnings.append(
                    f"Per-group provenance observation cap ({max_observations_per_group}) reached; some observation lists were truncated."
                )

            trends: list[NumericalTrend] = []
            trend_groups = 0
            series_cur = conn.execute("SELECT DISTINCT series_key FROM trend_points ORDER BY series_key ASC")
            while True:
                s_batch = series_cur.fetchmany(_SQL_BATCH_SIZE)
                if not s_batch:
                    break
                for (s_key,) in s_batch:
                    pts = read_conn.execute(
                        """
                        SELECT metric, entity, unit_family, basis_sig, condition,
                               period, mean_str, obs_json_list, has_verified, has_unverified
                        FROM trend_points
                        WHERE series_key = ?
                        ORDER BY sort_year ASC, sort_month ASC, sort_day ASC, period ASC
                        """,
                        (s_key,),
                    ).fetchall()
                    if len(pts) < 2:
                        continue
                    trend_groups += 1
                    for idx in range(len(pts) - 1):
                        pt_a = pts[idx]
                        pt_b = pts[idx + 1]
                        t_metric, t_entity, t_unit, t_basis, t_cond = pt_a[:5]
                        p_from, v_from_str, obs_from_json, hv_a, hu_a = pt_a[5:]
                        p_to, v_to_str, obs_to_json, hv_b, hu_b = pt_b[5:]
                        v_from = Decimal(v_from_str)
                        v_to = Decimal(v_to_str)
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

                        combined_st = _group_verification_status(bool(hv_a or hv_b), bool(hu_a or hu_b))
                        obs_from = tuple(NumericalObservation.model_validate(x) for x in json.loads(obs_from_json))
                        obs_to = tuple(NumericalObservation.model_validate(x) for x in json.loads(obs_to_json))
                        trends.append(
                            NumericalTrend(
                                collection_id=collection_id,
                                metric=t_metric,
                                entity=t_entity,
                                unit=t_unit,
                                basis_signature=t_basis,
                                condition=t_cond,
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
            read_conn.close()
            conn.close()
