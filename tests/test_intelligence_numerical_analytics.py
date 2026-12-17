"""Tests for B4.3 Numerical Analytics Engine."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from core.config import Config
from core.models import DocumentRecord, FactRecord, PageRecord
from intelligence.config import IntelligenceConfig
from intelligence.numerical_analytics import analyze_numerical_facts
from intelligence.schemas import VerificationOutcome
from intelligence.store import IntelligenceStore
from intelligence.verification import compute_page_hash
from repository.sqlite import PageBundle, SqliteCollectionReader, SqliteRepository


def _make_config(tmp_path: Path) -> IntelligenceConfig:
    core = Config(
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        index_dir=tmp_path / "indexes",
        openai_api_key="test-key",
        openai_model="gpt-4o-mini",
    )
    return IntelligenceConfig.from_core(core)


def _seed_doc_page(
    repo: SqliteRepository,
    collection_id: str,
    document_id: str,
    page_number: int,
    text: str,
    facts: tuple[FactRecord, ...],
) -> None:
    repo.register_collection(
        collection_id,
        documents=[
            DocumentRecord(
                collection_id=collection_id,
                document_id=document_id,
                source_path=f"/docs/{document_id}.pdf",
                page_count=max(page_number, 1),
            )
        ],
    )
    repo.replace_page_bundle(
        PageBundle(
            page=PageRecord(
                collection_id=collection_id,
                document_id=document_id,
                page_number=page_number,
                text=text,
                status="processed",
                extraction_method="pymupdf",
            ),
            facts=facts,
        )
    )


def _fact(
    col: str,
    doc: str,
    page: int,
    fid: str,
    *,
    metric: str | None = "revenue",
    entity: str | None = "Acme Corp",
    period: str | None = "2024",
    raw: str = "$100 million",
    norm: str | None = "100000000",
    unit: str | None = "USD",
    condition: str | None = None,
    evidence: str | None = None,
) -> FactRecord:
    return FactRecord(
        collection_id=col,
        document_id=doc,
        page_number=page,
        fact_id=fid,
        evidence_text=evidence or f"{entity or 'Entity'} {metric or 'metric'} was {raw} in {period or 'period'}.",
        raw_value=raw,
        normalized_value=norm,
        unit=unit,
        metric=metric,
        entity=entity,
        period=period,
        condition=condition,
        extraction_method="deterministic",
    )


def test_b43_empty_collection(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    repo.register_collection("col-empty", documents=[])
    store = IntelligenceStore(config)
    reader = SqliteCollectionReader("col-empty", config=config.core)
    report = analyze_numerical_facts(reader, store, config)
    assert report.collection_id == "col-empty"
    assert report.metric_summaries == ()
    assert report.trends == ()
    assert report.outliers == ()
    assert report.coverage.facts_considered == 0


def test_b43_single_fact_and_summary_stats(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-stats"

    f1 = _fact(col, "doc-1", 1, "f1", raw="$100", norm="100", unit="USD")
    f2 = _fact(col, "doc-1", 2, "f2", raw="$200", norm="200", unit="USD")
    f3 = _fact(col, "doc-2", 1, "f3", raw="$300", norm="300", unit="USD")
    f4 = _fact(col, "doc-2", 2, "f4", raw="$400", norm="400", unit="USD")
    _seed_doc_page(repo, col, "doc-1", 1, f1.evidence_text, (f1,))
    _seed_doc_page(repo, col, "doc-1", 2, f2.evidence_text, (f2,))
    _seed_doc_page(repo, col, "doc-2", 1, f3.evidence_text, (f3,))
    _seed_doc_page(repo, col, "doc-2", 2, f4.evidence_text, (f4,))

    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)
    assert len(report.metric_summaries) == 1
    s = report.metric_summaries[0]
    assert s.observation_count == 4
    assert s.min_value == "100"
    assert s.max_value == "400"
    assert s.mean_value == "250"
    assert s.median_value == "250"
    # Repeated cross-document revenue observations must not be summed; mean must never be latest_value.
    assert s.sum_value is None
    assert s.sum_omitted_reason is not None
    assert s.latest_value is None
    assert s.verification_status == "unverified"


def test_b43_invalid_sum_for_ratios_and_percentages(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-ratio"

    f1 = _fact(col, "doc-1", 1, "f1", metric="operating margin", raw="12%", norm="12", unit="%")
    f2 = _fact(col, "doc-2", 1, "f2", metric="operating margin", raw="14%", norm="14", unit="%")
    _seed_doc_page(repo, col, "doc-1", 1, f1.evidence_text, (f1,))
    _seed_doc_page(repo, col, "doc-2", 1, f2.evidence_text, (f2,))

    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)
    assert len(report.metric_summaries) == 1
    s = report.metric_summaries[0]
    assert s.sum_value is None
    assert s.sum_omitted_reason is not None


def test_b43_trends_zero_baseline_and_ambiguous_periods(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-trends"

    facts = (
        _fact(col, "doc-1", 1, "f-2022", period="2022", raw="$0", norm="0", unit="USD"),
        _fact(col, "doc-1", 1, "f-2023", period="2023", raw="$100", norm="100", unit="USD"),
        _fact(col, "doc-1", 1, "f-2024", period="2024", raw="$150", norm="150", unit="USD"),
        _fact(col, "doc-1", 1, "f-2025", period="2025", raw="$150", norm="150", unit="USD"),
        _fact(col, "doc-1", 1, "f-2026", period="2026", raw="$120", norm="120", unit="USD"),
        # Ambiguous period -> must NOT enter trend series
        _fact(col, "doc-1", 1, "f-amb", period="recent quarter", raw="$999", norm="999", unit="USD"),
    )
    _seed_doc_page(repo, col, "doc-1", 1, "Trends page", facts)
    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)

    assert len(report.trends) == 4
    t0, t1, t2, t3 = report.trends
    assert (t0.from_period, t0.to_period, t0.direction, t0.percentage_change) == ("2022", "2023", "increase", None)
    assert t0.percentage_change_note is not None
    assert (t1.from_period, t1.to_period, t1.direction, t1.percentage_change) == ("2023", "2024", "increase", "50")
    assert (t2.from_period, t2.to_period, t2.direction, t2.absolute_change) == ("2024", "2025", "stable", "0")
    assert (t3.from_period, t3.to_period, t3.direction, t3.percentage_change) == ("2025", "2026", "decrease", "-20")


def test_b43_separation_of_entities_currencies_bases_and_conditions(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-sep"

    facts = (
        _fact(col, "doc-1", 1, "f1", entity="Acme Corp", raw="$100", norm="100", unit="USD"),
        _fact(col, "doc-1", 1, "f2", entity="Beta Ltd", raw="$200", norm="200", unit="USD"),
        _fact(col, "doc-1", 1, "f3", entity="Acme Corp", raw="EUR 100", norm="100", unit="EUR"),
        _fact(col, "doc-1", 1, "f4", entity="Acme Corp", raw="$110", norm="110", unit="USD", evidence="Acme Corp gross revenue was $110 in 2024."),
        _fact(col, "doc-1", 1, "f5", entity="Acme Corp", raw="$90", norm="90", unit="USD", evidence="Acme Corp net revenue was $90 in 2024."),
        _fact(col, "doc-1", 1, "f6", entity="Acme Corp", raw="$80", norm="80", unit="USD", condition="excluding one-time items"),
    )
    _seed_doc_page(repo, col, "doc-1", 1, "Separation page", facts)
    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)
    assert report.coverage.comparable_groups == 6


def test_b43_rejected_excluded_and_verified_provenance(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-ver"

    t1 = "Acme Corp revenue was $100 in 2024."
    f_ver = _fact(col, "doc-1", 1, "f-ver", raw="$100", norm="100", unit="USD", evidence=t1)
    f_unv = _fact(col, "doc-1", 1, "f-unv", raw="$200", norm="200", unit="USD", evidence=t1)
    f_rej = _fact(col, "doc-1", 1, "f-rej", raw="$9999", norm="9999", unit="USD", evidence=t1)
    _seed_doc_page(repo, col, "doc-1", 1, t1, (f_ver, f_unv, f_rej))

    h1 = compute_page_hash(t1)
    store.save_verifications(
        col,
        [
            VerificationOutcome(collection_id=col, document_id="doc-1", page_number=1, fact_id="f-ver", status="verified", method="deterministic_check", rationale="OK", page_hash=h1),
            VerificationOutcome(collection_id=col, document_id="doc-1", page_number=1, fact_id="f-rej", status="rejected", method="deterministic_check", rationale="Bad", page_hash=h1),
        ],
    )
    reader = SqliteCollectionReader(col, config=config.core)

    rep_all = analyze_numerical_facts(reader, store, config, include_unverified=True)
    assert rep_all.coverage.rejected_excluded == 1
    assert rep_all.metric_summaries[0].verification_status == "mixed"

    rep_ver = analyze_numerical_facts(reader, store, config, include_unverified=False)
    assert rep_ver.metric_summaries[0].verification_status == "verified"
    assert rep_ver.metric_summaries[0].observation_count == 1
    assert rep_ver.metric_summaries[0].mean_value == "100"


def test_b43_outliers_and_minimum_sample_size(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-out"

    # 5 normal values around 100 + 1 extreme outlier 1000
    facts = [
        _fact(col, "doc-1", 1, f"f-{i}", raw=f"${v}", norm=str(v), unit="USD")
        for i, v in enumerate((100, 101, 99, 102, 98, 1000))
    ]
    _seed_doc_page(repo, col, "doc-1", 1, "Outliers page", tuple(facts))
    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)

    assert len(report.outliers) == 1
    out = report.outliers[0]
    assert out.observation.fact_id == "f-5"
    assert out.group_observation_count == 6
    assert "observational only" in out.note.lower()


def test_b43_cache_invalidation_collection_isolation_and_limits(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)

    f_a = _fact("col-A", "doc-1", 1, "fa-1", raw="$100", norm="100", unit="USD")
    f_b = _fact("col-B", "doc-1", 1, "fb-1", raw="$500", norm="500", unit="USD")
    _seed_doc_page(repo, "col-A", "doc-1", 1, f_a.evidence_text, (f_a,))
    _seed_doc_page(repo, "col-B", "doc-1", 1, f_b.evidence_text, (f_b,))

    r_a = SqliteCollectionReader("col-A", config=config.core)
    r_b = SqliteCollectionReader("col-B", config=config.core)

    rep_a1 = analyze_numerical_facts(r_a, store, config)
    rep_b1 = analyze_numerical_facts(r_b, store, config)
    assert rep_a1.metric_summaries[0].mean_value == "100"
    assert rep_b1.metric_summaries[0].mean_value == "500"

    # Update fact content -> cache must invalidate
    f_a2 = _fact("col-A", "doc-1", 1, "fa-1", raw="$150", norm="150", unit="USD")
    _seed_doc_page(repo, "col-A", "doc-1", 1, f_a2.evidence_text, (f_a2,))
    rep_a2 = analyze_numerical_facts(r_a, store, config)
    assert rep_a2.fact_state_digest != rep_a1.fact_state_digest
    assert rep_a2.metric_summaries[0].mean_value == "150"

    # Bounded max_facts limit warning
    rep_lim = analyze_numerical_facts(r_a, store, config, max_facts=1, force_rebuild=True)
    assert rep_lim.coverage.facts_considered == 1


def test_b431_latest_value_never_uses_mean(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-b431-latest"

    # Single observation for 2024 -> latest_value is the actual observed value.
    f_single = _fact(col, "doc-1", 1, "f-single", entity="SoloCo", period="2024", raw="$75", norm="75", unit="USD")
    # Two distinct observations for 2024 -> latest_value MUST be None (never the mean 150).
    f_m1 = _fact(col, "doc-1", 1, "f-m1", entity="MultiCo", period="2024", raw="$100", norm="100", unit="USD")
    f_m2 = _fact(col, "doc-2", 1, "f-m2", entity="MultiCo", period="2024", raw="$200", norm="200", unit="USD")
    _seed_doc_page(repo, col, "doc-1", 1, "Page 1", (f_single, f_m1))
    _seed_doc_page(repo, col, "doc-2", 1, "Page 2", (f_m2,))

    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)
    by_entity = {s.entity: s for s in report.metric_summaries}
    assert by_entity["soloco"].latest_value == "75"
    assert by_entity["multico"].mean_value == "150"
    assert by_entity["multico"].latest_value is None


def test_b431_unknown_entities_never_aggregated_or_trended(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-b431-unknown-ent"

    f1 = _fact(col, "doc-1", 1, "f-u1", entity=None, period="2023", raw="$100", norm="100", unit="USD")
    f2 = _fact(col, "doc-2", 1, "f-u2", entity=None, period="2024", raw="$300", norm="300", unit="USD")
    f3 = _fact(col, "doc-3", 1, "f-u3", entity=None, period="2024", raw="$500", norm="500", unit="USD")
    _seed_doc_page(repo, col, "doc-1", 1, f1.evidence_text, (f1,))
    _seed_doc_page(repo, col, "doc-2", 1, f2.evidence_text, (f2,))
    _seed_doc_page(repo, col, "doc-3", 1, f3.evidence_text, (f3,))

    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)

    # Each unknown-entity fact stays a singleton; none are averaged together or trended.
    assert len(report.metric_summaries) == 3
    assert all(s.observation_count == 1 for s in report.metric_summaries)
    assert all(s.sum_value is None for s in report.metric_summaries)
    assert report.trends == ()
    assert any("lacked an explicit entity" in w for w in report.warnings)


def test_b431_valid_sum_for_non_overlapping_components_only(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-b431-sum"

    # Distinct non-overlapping components on the SAME document and page -> sum IS valid.
    f_seg1 = _fact(
        col, "doc-1", 1, "f-seg1", entity="Acme Corp", period="2024",
        raw="$60", norm="60", unit="USD",
        evidence="Segment North America revenue was $60 in 2024.",
    )
    f_seg2 = _fact(
        col, "doc-1", 1, "f-seg2", entity="Acme Corp", period="2024",
        raw="$40", norm="40", unit="USD",
        evidence="Segment Europe revenue was $40 in 2024.",
    )
    # Repeated Beta Corp revenue across two documents -> sum MUST be omitted.
    f_rep1 = _fact(col, "doc-1", 2, "f-rep1", entity="Beta Corp", period="2024", raw="$100", norm="100", unit="USD")
    f_rep2 = _fact(col, "doc-2", 1, "f-rep2", entity="Beta Corp", period="2024", raw="$100", norm="100", unit="USD")

    _seed_doc_page(repo, col, "doc-1", 1, "Segment North America and Segment Europe", (f_seg1, f_seg2))
    _seed_doc_page(repo, col, "doc-1", 2, f_rep1.evidence_text, (f_rep1,))
    _seed_doc_page(repo, col, "doc-2", 1, f_rep2.evidence_text, (f_rep2,))

    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)
    by_entity = {s.entity: s for s in report.metric_summaries}
    assert by_entity["acme corp"].sum_value == "100"
    assert by_entity["acme corp"].sum_omitted_reason is None
    assert by_entity["beta corp"].sum_value is None
    assert by_entity["beta corp"].sum_omitted_reason is not None


def test_b431_bounded_processing_warnings_and_large_group_streaming(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-b431-bounded"

    # 300 facts in one group + cap max_observations_per_group=50 to test SQLite streaming stats & cap warnings.
    facts = tuple(
        _fact(
            col,
            "doc-1",
            1,
            f"f-large-{i:04d}",
            entity="ScaleCo",
            period="2024",
            raw=f"${100 + (i % 5)}",
            norm=str(100 + (i % 5)),
            unit="USD",
        )
        for i in range(300)
    )
    _seed_doc_page(repo, col, "doc-1", 1, "Large page", facts)
    reader = SqliteCollectionReader(col, config=config.core)

    report = analyze_numerical_facts(
        reader,
        store,
        config,
        max_observations_per_group=50,
    )
    assert len(report.metric_summaries) == 1
    s = report.metric_summaries[0]
    assert s.observation_count == 300
    assert len(s.observations) == 50
    assert s.mean_value == "102"
    assert s.median_value == "102"
    assert any("provenance observation cap (50) reached" in w for w in report.warnings)

    rep_lim = analyze_numerical_facts(reader, store, config, max_facts=10, force_rebuild=True)
    assert rep_lim.coverage.facts_considered == 10
    assert any("Fact limit (10) reached" in w for w in rep_lim.warnings)


def test_b432_decimal_sort_key_median_and_mad_outliers(tmp_path: Path) -> None:
    from intelligence.numerical_analytics import _decimal_sort_key

    sample_strs = [
        "-1000",
        "-100.01",
        "-100",
        "-1.201",
        "-1.2",
        "-1.19",
        "-0.001",
        "0",
        "0.001",
        "1.19",
        "1.2",
        "1.21",
        "100",
        "100.01",
        "1000",
    ]
    decimals = [Decimal(s) for s in sample_strs]
    assert sorted(decimals, key=_decimal_sort_key) == sorted(decimals)

    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-b432-dec"

    # Median test for [1.19, 1.2, 1.21] -> 1.2; plus [-1.21, -1.2, -1.19] -> -1.2.
    # Plus decimal MAD outlier test: [1.19, 1.20, 1.21, 1.18, 9.99] -> outlier 9.99.
    facts = (
        _fact(col, "doc-1", 1, "f-p1", entity="PosCo", period="2024", raw="1.19", norm="1.19", unit="USD"),
        _fact(col, "doc-1", 1, "f-p2", entity="PosCo", period="2024", raw="1.20", norm="1.2", unit="USD"),
        _fact(col, "doc-1", 1, "f-p3", entity="PosCo", period="2024", raw="1.21", norm="1.21", unit="USD"),
        _fact(col, "doc-1", 1, "f-n1", entity="NegCo", period="2024", raw="-1.19", norm="-1.19", unit="USD"),
        _fact(col, "doc-1", 1, "f-n2", entity="NegCo", period="2024", raw="-1.20", norm="-1.2", unit="USD"),
        _fact(col, "doc-1", 1, "f-n3", entity="NegCo", period="2024", raw="-1.21", norm="-1.21", unit="USD"),
        _fact(col, "doc-1", 1, "f-o1", entity="OutDecCo", period="2024", raw="1.19", norm="1.19", unit="USD"),
        _fact(col, "doc-1", 1, "f-o2", entity="OutDecCo", period="2024", raw="1.20", norm="1.2", unit="USD"),
        _fact(col, "doc-1", 1, "f-o3", entity="OutDecCo", period="2024", raw="1.21", norm="1.21", unit="USD"),
        _fact(col, "doc-1", 1, "f-o4", entity="OutDecCo", period="2024", raw="1.18", norm="1.18", unit="USD"),
        _fact(col, "doc-1", 1, "f-o5", entity="OutDecCo", period="2024", raw="9.99", norm="9.99", unit="USD"),
    )
    _seed_doc_page(repo, col, "doc-1", 1, "Decimal ordering page", facts)
    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)

    by_ent = {s.entity: s for s in report.metric_summaries}
    assert by_ent["posco"].min_value == "1.19"
    assert by_ent["posco"].median_value == "1.2"
    assert by_ent["posco"].max_value == "1.21"

    assert by_ent["negco"].min_value == "-1.21"
    assert by_ent["negco"].median_value == "-1.2"
    assert by_ent["negco"].max_value == "-1.19"

    assert len(report.outliers) == 1
    assert report.outliers[0].observation.fact_id == "f-o5"


def test_b432_conservative_trends_omit_multi_observation_period(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    repo = SqliteRepository(config.core)
    store = IntelligenceStore(config)
    col = "col-b432-trends"

    facts = (
        _fact(col, "doc-1", 1, "f-2022", entity="Acme Corp", period="2022", raw="$100", norm="100", unit="USD"),
        # 2023 has TWO conflicting/multiple observations -> MUST be omitted from trend, NOT averaged!
        _fact(col, "doc-1", 1, "f-2023-a", entity="Acme Corp", period="2023", raw="$120", norm="120", unit="USD"),
        _fact(col, "doc-2", 1, "f-2023-b", entity="Acme Corp", period="2023", raw="$140", norm="140", unit="USD"),
        _fact(col, "doc-1", 1, "f-2024", entity="Acme Corp", period="2024", raw="$150", norm="150", unit="USD"),
    )
    _seed_doc_page(repo, col, "doc-1", 1, "Trends page 1", facts[:2] + (facts[3],))
    _seed_doc_page(repo, col, "doc-2", 1, "Trends page 2", (facts[2],))

    reader = SqliteCollectionReader(col, config=config.core)
    report = analyze_numerical_facts(reader, store, config)

    # All 3 period summaries (including 2023 with 2 observations) must still be present!
    by_period = {s.period: s for s in report.metric_summaries}
    assert set(by_period.keys()) == {"2022", "2023", "2024"}
    assert by_period["2023"].observation_count == 2
    assert by_period["2023"].mean_value == "130"

    # Only 2022 -> 2024 trend must be produced; 2023 must NOT be averaged into trends!
    assert len(report.trends) == 1
    tr = report.trends[0]
    assert (tr.from_period, tr.to_period, tr.from_value, tr.to_value) == ("2022", "2024", "100", "150")
    assert tr.absolute_change == "50"
    assert tr.percentage_change == "50"
    assert any("Omitted period '2023'" in w and "requiring reconciliation" in w for w in report.warnings)
