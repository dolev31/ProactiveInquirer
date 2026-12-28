"""Prometheus metrics for the service, on a dedicated `CollectorRegistry` (never the global
one, so two apps in one process, or a test, do not collide).

  seek_requests_total{tenant, stop_reason}   completed runs
  seek_latency_seconds                       a run's wall time (histogram)
  seek_questions                             questions asked per run (histogram)
  seek_tool_calls_total{status}              source calls by status (ok, error, timeout, ...);
                                             the router's pseudo calls are not counted
  seek_repeat_guard_total                    runs stopped by the repeat guard (a convenience:
                                             also seek_requests_total{stop_reason="repeat_guard"})
  seek_repeats_executed_total                repeated questions the guard let through and
                                             the loop executed (settings.repeat_allowance)
  seek_hedged_total                          runs whose answer is hedged (or not written);
                                             not the evidence format's, which has none
  seek_grounding_asks_total                  the service's context grounding asks resolved
                                             (grounding.py; also in seek_questions)
  seek_attribution_coverage                  answerer_mode "attributed": the share of the
                                             answer's sentences given >= 1 evidence label
                                             (histogram; failed attributions excluded)
  seek_attribution_claim_coverage            the same over CLAIM sentences (a bare verdict
                                             such as "No." is not one; histogram; answers
                                             with no claim sentence excluded)
  seek_attribution_failures_total            attribution calls that failed, were cut or gave
                                             no attributions (the answer went out uncited)
  seek_attribution_claim_coverage_verified   world claims cited with a quote the service
                                             found in the cited item / world claims
                                             (abstentions excluded; histogram)
  seek_attribution_supported_or_disclosed    world claims cited or declared unsupported /
                                             world claims (histogram)
  seek_attribution_abstentions_total         claim sentences that only say the evidence is
                                             silent (abstention.py; never attributed)
  seek_attribution_reasks_total              attribution re-asks sent (unresolved claims)
  seek_brief_status_total{status,complete}   answerer_mode "brief": runs by computed status
                                             (answered, partial, evidence_only, not_found)
                                             and whether the search finished
  seek_brief_findings_total{verdict}         findings proposed: verified, rejected, duplicate
  seek_brief_answer_dropped_total{why}       answers replaced by null: abstention, hedge,
                                             unsupported
  seek_brief_repairs_total{outcome}          not_needed, sent, skipped_no_time, failed
  seek_dossier_total{status,complete}        format "dossier": runs by status (ok, fallback,
                                             no_evidence) and whether every step ran
  seek_dossier_checks_total{verdict}         checks returned: applies, maybe, answers
  seek_dossier_dropped_total{why}            not returned: unquoted, repeated, over_limit; and
                                             instruction (the check was returned with its quote
                                             alone)
  seek_dossier_questions_total{asked}        dossier runs in which the Questioner asked ("true"),
                                             or was not needed or not allowed ("false")
  seek_dossier_backup_total{role}            calls of the backup model, because the planner's
                                             or the assessor's own failed or sent nothing
  seek_dossier_unverified_values_total       numbers and codes in answers that stand in no
                                             passage and not in the request
  seek_attribution_reasks_skipped_total      ... not sent: less than one turn's estimate
                                             (or the first attribution call) left
  seek_meta_opening_total                    runs whose answer opens with text about the
                                             evidence ("The evidence ...") instead of the
                                             answer (citations.opens_with_meta; raw)
  seek_meta_opening_unhedged_total           of those, the ones that are not a hedge (the
                                             prompt's one allowed opening about the
                                             evidence): the measure to watch
  seek_malformed_total                       runs whose questioner reply was malformed
  seek_questioner_reasks_total               a gateway Questioner's re-asks after a malformed
                                             reply (questioner.py; each one more call)
  seek_questioner_reasks_skipped_total       re-asks not sent: less than one turn's estimate
                                             left before the deadline
  seek_new_evidence_per_question             new evidence items per question (histogram)
  seek_citation_repairs_total                answers that needed the citation repair call
  seek_citations_dropped_total               cited ids not in the evidence + markers naming
                                             no evidence item + unparseable marker junk
                                             (all stripped from the answer)
  seek_busy_refusals_total{stage}            tool_call: refused by the shared call pool;
                                             admission: requests refused, worker pool full
  seek_errors_total{code}                    requests that ended in an error response
  seek_llm_calls_cut_total{role}             model calls sent and then cut by the deadline
  seek_llm_calls_abandoned_total             of those, the ones still running at their limit
                                             (the run stopped waiting; deadline.DeadlineLLM)
  seek_llm_calls_cost_unknown_total          cut calls whose tokens and cost are unknown
                                             (not in any cost figure; may still be billed)
  seek_llm_late_telemetry_dropped            process-wide, since start: replies of abandoned
                                             calls that came after all, dropped from every
                                             ledger (gauge, as of the last run's end)
  seek_llm_late_telemetry_usd                their cost, known once they replied (gauge, same)
  seek_llm_abandoned_inflight                abandoned calls still running in the process, as
                                             of the last run's end (gauge; at
                                             llm_max_abandoned_calls + pool_size x
                                             (dossier.sort_calls - 1) new calls are refused)
  seek_inflight                              runs executing now (gauge; the HPA signal)

Label values are bounded: `tenant` comes from the tenants file only (an authenticated
tenant's id), `stop_reason`, `status`, `code` and `role` from closed sets in the code.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from pinq_service.driver import _ROLE_NAMES  # ledger actor -> the API's role name
from pinq_service.resolver import ROUTER_SOURCE  # the router's pseudo calls
from pinq_service.settings import BACKUP_OF

if TYPE_CHECKING:
    from pinq_service.driver import SeekOutcome

LATENCY_BUCKETS = (0.5, 1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 300)
QUESTION_BUCKETS = tuple(range(0, 17))
NEW_EVIDENCE_BUCKETS = (0, 1, 2, 3, 4, 5, 8, 12, 20, 50)
COVERAGE_BUCKETS = (0.0, 0.25, 0.5, 0.75, 0.99, 1.0)


class SeekMetrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry(auto_describe=True)
        self.requests = Counter(
            "seek_requests_total", "Completed runs", ["tenant", "stop_reason"], registry=r
        )
        self.latency = Histogram(
            "seek_latency_seconds", "Run wall time", buckets=LATENCY_BUCKETS, registry=r
        )
        self.questions = Histogram(
            "seek_questions", "Questions asked per run", buckets=QUESTION_BUCKETS, registry=r
        )
        self.tool_calls = Counter(
            "seek_tool_calls_total", "Source calls by status", ["status"], registry=r
        )
        self.repeat_guard = Counter(
            "seek_repeat_guard_total", "Runs stopped by the repeat guard", registry=r
        )
        self.repeats_executed = Counter(
            "seek_repeats_executed_total",
            "Repeated questions the guard let the loop execute",
            registry=r,
        )
        self.hedged = Counter("seek_hedged_total", "Runs whose answer is hedged", registry=r)
        self.grounding_asks = Counter(
            "seek_grounding_asks_total", "Context grounding asks resolved", registry=r
        )
        self.attribution_coverage = Histogram(
            "seek_attribution_coverage",
            "Share of the answer's sentences attributed to evidence",
            buckets=COVERAGE_BUCKETS,
            registry=r,
        )
        self.attribution_claim_coverage = Histogram(
            "seek_attribution_claim_coverage",
            "Share of the answer's claim sentences attributed to evidence",
            buckets=COVERAGE_BUCKETS,
            registry=r,
        )
        self.attribution_claim_coverage_verified = Histogram(
            "seek_attribution_claim_coverage_verified",
            "Share of the answer's claim sentences cited with a verified quote",
            buckets=COVERAGE_BUCKETS,
            registry=r,
        )
        self.attribution_supported_or_disclosed = Histogram(
            "seek_attribution_supported_or_disclosed",
            "Share of the answer's claim sentences cited or declared unsupported",
            buckets=COVERAGE_BUCKETS,
            registry=r,
        )
        self.attribution_abstentions = Counter(
            "seek_attribution_abstentions_total",
            "Claim sentences that only say the evidence is silent",
            registry=r,
        )
        self.attribution_reasks = Counter(
            "seek_attribution_reasks_total", "Attribution re-asks sent", registry=r
        )
        self.attribution_reasks_skipped = Counter(
            "seek_attribution_reasks_skipped_total",
            "Attribution re-asks not sent for lack of time",
            registry=r,
        )
        self.attribution_failures = Counter(
            "seek_attribution_failures_total",
            "Attributions that failed (the answer went out uncited)",
            registry=r,
        )
        self.brief_status = Counter(
            "seek_brief_status_total",
            "Runs of answerer_mode brief, by computed status and completeness",
            ["status", "complete"],
            registry=r,
        )
        self.brief_findings = Counter(
            "seek_brief_findings_total",
            "Findings the brief answerer's model proposed, by verdict",
            ["verdict"],
            registry=r,
        )
        self.brief_answer_dropped = Counter(
            "seek_brief_answer_dropped_total",
            "Brief answers replaced by null, by why",
            ["why"],
            registry=r,
        )
        self.brief_repairs = Counter(
            "seek_brief_repairs_total", "Brief repair calls, by outcome", ["outcome"], registry=r
        )
        self.dossier = Counter(
            "seek_dossier_total",
            "Runs of the dossier format, by status and completeness",
            ["status", "complete"],
            registry=r,
        )
        self.dossier_checks = Counter(
            "seek_dossier_checks_total",
            "Dossier checks returned, by verdict",
            ["verdict"],
            registry=r,
        )
        self.dossier_dropped = Counter(
            "seek_dossier_dropped_total", "Dossier checks not returned, by why", ["why"], registry=r
        )
        self.dossier_questions = Counter(
            "seek_dossier_questions_total",
            "Runs of the dossier format, by whether the Questioner asked",
            ["asked"],
            registry=r,
        )
        self.dossier_backup = Counter(
            "seek_dossier_backup_total",
            "Calls of the dossier's backup model, by the role it stood in for",
            ["role"],
            registry=r,
        )
        self.dossier_unverified = Counter(
            "seek_dossier_unverified_values_total",
            "Values in dossier answers that stand in no passage",
            registry=r,
        )
        self.meta_opening = Counter(
            "seek_meta_opening_total",
            "Runs whose answer opens with text about the evidence",
            registry=r,
        )
        self.meta_opening_unhedged = Counter(
            "seek_meta_opening_unhedged_total",
            "Runs whose answer opens with text about the evidence and is not a hedge",
            registry=r,
        )
        self.malformed = Counter(
            "seek_malformed_total", "Runs whose questioner reply was malformed", registry=r
        )
        self.questioner_reasks_skipped = Counter(
            "seek_questioner_reasks_skipped_total",
            "Gateway questioner re-asks not sent for lack of time",
            registry=r,
        )
        self.questioner_reasks = Counter(
            "seek_questioner_reasks_total",
            "Gateway questioner re-asks after a malformed reply",
            registry=r,
        )
        self.new_evidence = Histogram(
            "seek_new_evidence_per_question",
            "New evidence items per question",
            buckets=NEW_EVIDENCE_BUCKETS,
            registry=r,
        )
        self.citation_repairs = Counter(
            "seek_citation_repairs_total", "Answers that needed the citation repair", registry=r
        )
        self.citations_dropped = Counter(
            "seek_citations_dropped_total", "Citations dropped or stripped", registry=r
        )
        self.busy = Counter(
            "seek_busy_refusals_total", "Refusals because a pool was full", ["stage"], registry=r
        )
        self.errors = Counter(
            "seek_errors_total", "Requests that ended in an error", ["code"], registry=r
        )
        self.inflight_gauge = Gauge("seek_inflight", "Runs executing now", registry=r)
        self.llm_cut = Counter(
            "seek_llm_calls_cut_total", "Model calls cut by the deadline", ["role"], registry=r
        )
        self.llm_abandoned = Counter(
            "seek_llm_calls_abandoned_total", "Model calls abandoned at the deadline", registry=r
        )
        self.llm_cost_unknown = Counter(
            "seek_llm_calls_cost_unknown_total", "Cut model calls of unknown cost", registry=r
        )
        self.llm_late_dropped = Gauge(
            "seek_llm_late_telemetry_dropped", "Late replies of abandoned calls", registry=r
        )
        self.llm_late_usd = Gauge(
            "seek_llm_late_telemetry_usd", "Cost of late replies of abandoned calls", registry=r
        )
        self.llm_abandoned_inflight = Gauge(
            "seek_llm_abandoned_inflight", "Abandoned model calls still running", registry=r
        )

    def observe(self, tenant: str, outcome: SeekOutcome, *, latency_s: float) -> None:
        r = outcome.response
        self.requests.labels(tenant=tenant, stop_reason=r.stop_reason).inc()
        self.latency.observe(latency_s)
        self.questions.observe(r.usage.questions)
        for entry in r.trail:
            self.new_evidence.observe(len(entry.new_evidence_ids))
            for call in entry.tool_calls:
                if call.source != ROUTER_SOURCE:  # a pseudo call: nothing was sent
                    self.tool_calls.labels(status=call.status).inc()
        if r.stop_reason == "repeat_guard":
            self.repeat_guard.inc()
        if outcome.repeats_executed:
            self.repeats_executed.inc(outcome.repeats_executed)
        # A run of the `evidence` format has no answer to hedge (retrieval.answer is
        # "not_requested"): counting it would fire the hedging alert on a connection that
        # chose that format (docs/SEEK_EVIDENCE_FORMAT.md). It is in seek_requests_total.
        if r.answer.hedged and r.retrieval is None:
            self.hedged.inc()
        if r.usage.grounding_asks:
            self.grounding_asks.inc(r.usage.grounding_asks)
        if outcome.attribution:
            if outcome.attribution.get("failed"):
                self.attribution_failures.inc()
            elif outcome.attribution.get("coverage") is not None:
                self.attribution_coverage.observe(float(outcome.attribution["coverage"]))
                claim = outcome.attribution.get("claim_coverage")
                if claim is not None:
                    self.attribution_claim_coverage.observe(float(claim))
                for key, hist in (
                    ("claim_coverage_verified", self.attribution_claim_coverage_verified),
                    ("claim_supported_or_disclosed", self.attribution_supported_or_disclosed),
                ):
                    if outcome.attribution.get(key) is not None:
                        hist.observe(float(outcome.attribution[key]))
            self.attribution_abstentions.inc(int(outcome.attribution.get("n_abstentions", 0)))
            self.attribution_reasks.inc(int(outcome.attribution.get("reask_sent", 0)))
            self.attribution_reasks_skipped.inc(int(outcome.attribution.get("reask_skipped", 0)))
        if outcome.brief:
            b = outcome.brief
            self.brief_status.labels(
                status=b["status"], complete="true" if r.brief and r.brief.complete else "false"
            ).inc()
            for verdict, key in (
                ("verified", "n_verified"),
                ("rejected", "n_rejected"),
                ("duplicate", "n_duplicate"),
            ):
                if b[key]:
                    self.brief_findings.labels(verdict=verdict).inc(b[key])
            if b["answer_dropped"] != "none":
                self.brief_answer_dropped.labels(why=b["answer_dropped"]).inc()
            if b["repair"] is not None:  # an answer call was made
                self.brief_repairs.labels(outcome=b["repair"]).inc()
        if outcome.dossier:
            d = outcome.dossier
            self.dossier.labels(
                status=d["status"], complete="true" if d["complete"] else "false"
            ).inc()
            for verdict, n in d.get("checks_returned", {}).items():
                self.dossier_checks.labels(verdict=verdict).inc(n)
            for why, key in (
                ("unquoted", "dropped_unquoted"),
                ("repeated", "dropped_repeated"),
                ("over_limit", "dropped_over_limit"),
                ("instruction", "instructions_dropped"),
            ):
                if d.get(key):
                    self.dossier_dropped.labels(why=why).inc(d[key])
            self.dossier_questions.labels(
                asked="true" if outcome.response.usage.questions else "false"
            ).inc()
            for role, backup in BACKUP_OF.items():
                if n := d.get("calls", {}).get(backup):
                    self.dossier_backup.labels(role=role).inc(n)
            self.dossier_unverified.inc(len(d.get("unverified_values", ())))
        if outcome.meta_opening:
            self.meta_opening.inc()
        if outcome.meta_opening_unhedged:
            self.meta_opening_unhedged.inc()
        if outcome.malformed:
            self.malformed.inc()
        if outcome.questioner_reasks:
            self.questioner_reasks.inc(outcome.questioner_reasks)
        if outcome.questioner_reasks_skipped:
            self.questioner_reasks_skipped.inc(outcome.questioner_reasks_skipped)
        if outcome.citation_repaired:
            self.citation_repairs.inc()
        if outcome.citations_dropped:
            self.citations_dropped.inc(outcome.citations_dropped)
        if outcome.busy_refusals:
            self.busy.labels(stage="tool_call").inc(outcome.busy_refusals)
        for cut in outcome.cut_calls:
            self.llm_cut.labels(role=_ROLE_NAMES.get(cut.role, cut.role)).inc()
            if cut.abandoned:
                self.llm_abandoned.inc()
            if not cut.in_ledger:
                self.llm_cost_unknown.inc()
        self.llm_abandoned_inflight.set(outcome.abandoned_inflight)
        self.llm_late_dropped.set(outcome.late_dropped_total)
        self.llm_late_usd.set(outcome.late_usd_total)

    def admission_refused(self) -> None:
        self.busy.labels(stage="admission").inc()

    def error(self, code: str) -> None:
        self.errors.labels(code=code).inc()

    @contextmanager
    def inflight(self) -> Iterator[None]:
        self.inflight_gauge.inc()
        try:
            yield
        finally:
            self.inflight_gauge.dec()

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
