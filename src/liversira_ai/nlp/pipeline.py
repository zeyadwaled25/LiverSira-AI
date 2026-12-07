"""Phase 9: the NLP pipeline, report text in, ``PipelineRecord`` out.

It runs the per-field routing that the single Phase 8 run registered
(``results/nlp/phase8/phase8_results.json``, ``docs/nlp/phase8_report.md``):

=============  ======================================================================
presence       P1: the frozen TF-IDF + LR model, on the input text
count          C5, hybrid H: parser v1.2 on the input text; where it gives no
               count, the count of C3 (ClinicalBERT, 6.2) on the same text
segments       not ready: no value is given
attenuation    not ready: no value is given
diameter_cm    not ready: no value is given
=============  ======================================================================

Nothing here is tuned or new. Each system runs the frozen code and weights Phase 8 ran
(``check_frozen`` refuses otherwise), and its values pass through unchanged. What the
pipeline adds is the composition, and every choice in it is listed in
``docs/nlp/phase9_pipeline.md``:

- **One C3 seed.** H was registered per C3 seed; the pipeline runs seed 42, the project's
  default seed (the split and P1 use it). It was not chosen on results: H's count scored the
  same in all three seeds on every Phase 8 set.
- **C3 runs only where H uses it**, i.e. where parser v1.2 gives no count. For the count this
  is the same as running it everywhere, because H ignores C3 wherever the parser has a value.
- **Presence and count are not reconciled.** They come from different systems and may disagree
  (P1 says no lesion, H counts two). Both values are kept as the systems gave them, and the
  report is flagged for review. Any rule that overrides one with the other would be a new
  system that Phase 8 never evaluated.
- **The fields that are not ready get no value**, not parser v1.2's value marked as weak.

The input is **liver-only** report text (decided 7 December 2026: the system works on liver
ultrasound reports only, and the text arrives liver-only). The frozen liver-text filter is not
run: on liver-only text it would drop sentences that never say "liver" (Amendment 10, 4.1).
The text is otherwise in the form of ``narrative_clean``. PDF ingestion, OCR and the
human-review workflow are deferred (``docs/nlp/phase9_pipeline.md``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

from liversira_ai.common.paths import ROOT
from liversira_ai.nlp.baseline import extract_liver_lesion_features_v1_2
from liversira_ai.nlp.extraction_targets import count_class
from liversira_ai.nlp.hybrid import hybrid_h
from liversira_ai.nlp.liver_text import LiverText
from liversira_ai.nlp.parser_v1_2 import PARSER_VERSION
from liversira_ai.nlp.schemas.inference_schema import (
    EvidenceSpan,
    LiverLesionsInference,
    MissingOrUnclearField,
)
from liversira_ai.nlp.schemas.pipeline_schema import (
    FLAG_SEVERITY,
    RECORD_SCHEMA_VERSION,
    ComponentVersions,
    FieldResult,
    PipelineRecord,
    ReviewFlag,
)

PIPELINE_VERSION = "1.2.0"  # 1.1: record schema 1.1 (Amendment 10); 1.2: liver-only input, the filter is not run

# The Phase 8 verdicts the pipeline implements. ``check_frozen`` compares them with the
# results file, so a pipeline built for other verdicts refuses to run.
PHASE8_VERDICTS = {
    "presence": "P1",
    "extraction": {"count": "C5", "segments": "not ready", "attenuation": "not ready", "diameter_cm": "not ready"},
}
NOT_READY = ("segments", "attenuation", "diameter_cm")
C3_SEED = 42

PHASE8_RESULTS = Path("results/nlp/phase8/phase8_results.json")
FREEZE_PATH = Path("results/nlp/phase8/candidates_freeze.json")
P1_MODEL = Path("results/nlp/final_test/learned_presence_word_logreg_final.joblib")
P1_CONFIG = Path("results/nlp/final_test/learned_presence_word_logreg_final_config.json")
C3_CONFIG = Path("scripts/nlp/transformers/extraction/config.json")
C3_WEIGHTS = Path(f"models/transformers/extraction/clinicalbert/seed{C3_SEED}")
C3_RUN_MANIFEST = Path(f"results/nlp/transformers/extraction/runs/clinicalbert/seed{C3_SEED}/run_manifest.json")

# Every frozen file the routed systems run. All are in candidates_freeze.json.
FROZEN_FILES = (
    # shared: liver-only text and the parser wrapper
    "src/liversira_ai/nlp/liver_text.py",
    "src/liversira_ai/nlp/baseline.py",
    "src/liversira_ai/nlp/extraction_targets.py",
    # C2, parser v1.2 (baseline.py also imports v1.1)
    "src/liversira_ai/nlp/parser_v1_1.py",
    "src/liversira_ai/nlp/parser_v1_2.py",
    "src/liversira_ai/nlp/parser_v1_2_rules.py",
    # C3, seed 42
    "scripts/nlp/transformers/extraction/config.json",
    "src/liversira_ai/nlp/extraction_model.py",
    "src/liversira_ai/nlp/transformer_models.py",
    f"{C3_WEIGHTS.as_posix()}/model.safetensors",
    f"{C3_WEIGHTS.as_posix()}/tokenizer.json",
    f"{C3_WEIGHTS.as_posix()}/tokenizer_config.json",
    C3_RUN_MANIFEST.as_posix(),
    # C5, hybrid H
    "src/liversira_ai/nlp/hybrid.py",
    # P1
    "src/liversira_ai/nlp/learned_presence.py",
    P1_MODEL.as_posix(),
    P1_CONFIG.as_posix(),
    "results/nlp/final_test/learned_presence_word_logreg_final_model_manifest.json",
)
_TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".txt", ".csv", ".toml", ".yaml", ".yml", ".cfg", ".ini"}


# ── provenance ───────────────────────────────────────────────────────────────
def freeze_hash(path: Path) -> str:
    """The hash candidates_freeze.json uses: LF-normalized for text files, raw bytes otherwise."""
    data = path.read_bytes()
    if path.suffix.lower() in _TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def check_frozen(root: Path = ROOT) -> list[str]:
    """Problems that stop the pipeline: a routed file changed since the freeze, or other verdicts.

    An empty list means the pipeline runs exactly what Phase 8 ran."""
    problems = []
    frozen = json.loads((root / FREEZE_PATH).read_text(encoding="utf-8"))["sha256"]
    for name in FROZEN_FILES:
        path = root / name
        if name not in frozen:
            problems.append(f"{name}: not in {FREEZE_PATH}")
        elif not path.exists():
            problems.append(f"{name}: missing")
        elif freeze_hash(path) != frozen[name]:
            problems.append(f"{name}: changed since the Phase 8 freeze")
    verdicts = json.loads((root / PHASE8_RESULTS).read_text(encoding="utf-8"))["verdicts"]
    if verdicts != PHASE8_VERDICTS:
        problems.append(f"{PHASE8_RESULTS}: verdicts {verdicts} differ from the ones this pipeline implements")
    return problems


# ── the two models ───────────────────────────────────────────────────────────
class PresenceModel(Protocol):
    threshold: float
    sha256: str

    def probabilities(self, texts: Sequence[str]) -> list[float]: ...


@dataclass
class CountFallbackResult:
    """C3's output for one text: parser field form (what H reads), target form, and the count score."""

    fields: dict[str, Any]
    target_form: dict[str, Any]
    count_score: float
    truncated: bool


class CountFallback(Protocol):
    description: str
    device: str

    def predict(self, texts: Sequence[str]) -> list[CountFallbackResult]: ...


class P1Presence:
    """P1: the frozen Phase 5 TF-IDF + LR model (as ``phase8_run.p1_predict``)."""

    def __init__(self, root: Path = ROOT):
        import joblib

        self.threshold = float(json.loads((root / P1_CONFIG).read_text(encoding="utf-8"))["threshold"])
        self.sha256 = freeze_hash(root / P1_MODEL)
        self._model = joblib.load(root / P1_MODEL)

    def probabilities(self, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [float(p) for p in self._model.predict_proba(list(texts))[:, 1]]


class C3CountFallback:
    """C3, seed 42: the 6.2 ClinicalBERT extraction model (as ``phase8_run.c3_predict``).

    Loaded on first use. Prediction mirrors ``scripts/nlp/transformers/extraction/train.predict``
    without the loss: same encoding, batch size, precision and decoding."""

    def __init__(self, root: Path = ROOT, device: str | None = None):
        import torch

        self._root = root
        self._config = json.loads((root / C3_CONFIG).read_text(encoding="utf-8"))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = freeze_hash(root / C3_WEIGHTS / "model.safetensors")
        self.description = f"clinicalbert seed {C3_SEED}, weights {weights[:12]}"
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        import torch
        from safetensors.torch import load_file

        from liversira_ai.nlp.extraction_model import ExtractionModel
        from liversira_ai.nlp.transformer_models import CHECKPOINTS, load_tokenizer

        checkpoint = CHECKPOINTS["clinicalbert"]
        model = ExtractionModel.from_checkpoint(checkpoint.repo_id, checkpoint.revision)
        model.load_state_dict(load_file(str(self._root / C3_WEIGHTS / "model.safetensors")))
        model.to(torch.device(self.device))
        model.eval()
        self._model = model
        self._tokenizer = load_tokenizer("clinicalbert")

    def predict(self, texts: Sequence[str]) -> list[CountFallbackResult]:
        if not texts:
            return []
        import torch

        from liversira_ai.nlp.extraction_model import collate, decode, encode_item, to_parser_fields

        if self._model is None:
            self._load()
        max_length = self._config["max_length"]
        batch_size = self._config["eval_batch_size"]
        device = torch.device(self.device)
        dtype = torch.bfloat16 if self._config["precision"] == "bf16" else torch.float16
        empty = {"count": None, "segments": None, "attenuation": None, "diameter_cm": None, "diameter_spans": []}
        encoded = [encode_item(self._tokenizer, t, empty, max_length) for t in texts]
        truncated = [len(self._tokenizer(t)["input_ids"]) > max_length for t in texts]
        out: list[CountFallbackResult] = []
        with torch.no_grad():
            for start in range(0, len(encoded), batch_size):
                chunk = encoded[start : start + batch_size]
                batch = {k: v.to(device) for k, v in collate(chunk, self._tokenizer.pad_token_id).items()}
                with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
                    outputs = self._model(batch["input_ids"], batch["attention_mask"])
                for j, item in enumerate(chunk):
                    single = {
                        "count": outputs["count"][j].float().cpu(),
                        "segments": outputs["segments"][j].float().cpu(),
                        "attenuation": outputs["attenuation"][j].float().cpu(),
                        "diameter": outputs["diameter"][j, : len(item["input_ids"])].float().cpu(),
                    }
                    d = decode(texts[start + j], item["offsets"], single)
                    target = {"count": d.count, "segments": d.segments, "attenuation": d.attenuation,
                              "diameter_cm": d.diameter_cm}
                    out.append(CountFallbackResult(to_parser_fields(d), target, d.confidence["count"],
                                                   truncated[start + j]))
        return out


# ── composition ──────────────────────────────────────────────────────────────
def map_span(liver: LiverText, original: str, start: int, end: int) -> tuple[int, int] | None:
    """Map a span of the liver-only text back to the input text; None if it does not map verbatim.

    The liver-only text joins its pieces with one space and may close a cut clause with an added
    period, so a span that covers inserted characters does not map."""
    if not liver.spans:
        return None
    positions, pos = [], 0
    for s, e in liver.spans:
        positions.append((pos, s, e))
        piece = original[s:e]
        pos += len(piece if piece.endswith((".", "!", "?", ":")) else piece + ".") + 1

    def to_original(offset: int, is_end: bool) -> int | None:
        for liver_start, s, e in positions:
            local = offset - liver_start
            if 0 <= local < e - s or (is_end and local == e - s):
                return s + local
        return None

    o_start, o_end = to_original(start, False), to_original(end, True)
    if o_start is None or o_end is None or o_end <= o_start:
        return None
    if original[o_start:o_end] != liver.text[start:end]:
        return None
    return o_start, o_end


def count_value(hybrid: dict[str, Any]) -> str | None:
    """H's count in Phase 8 target form (``compare.parser_targets``): "0".."9", "10+" or None."""
    if hybrid["has_lesion"] is False:
        return "0"
    return count_class(hybrid["lesion_count"])


def _count_int(value: str | None) -> int | None:
    if value is None:
        return None
    return 10 if value == "10+" else int(value)


class Pipeline:
    """Text in, ``PipelineRecord`` out. ``Pipeline.load()`` builds it from the frozen files."""

    def __init__(self, presence: PresenceModel, fallback: CountFallback, routing_sha256: str):
        self.presence = presence
        self.fallback = fallback
        self.routing_sha256 = routing_sha256

    @classmethod
    def load(cls, root: Path = ROOT, device: str | None = None, verify: bool = True) -> "Pipeline":
        if verify:
            problems = check_frozen(root)
            if problems:
                raise RuntimeError("the pipeline does not match Phase 8:\n- " + "\n- ".join(problems))
        return cls(P1Presence(root), C3CountFallback(root, device), freeze_hash(root / PHASE8_RESULTS))

    def versions(self) -> ComponentVersions:
        return ComponentVersions(
            pipeline=PIPELINE_VERSION,
            liver_text="not run (liver-only input)",
            parser=PARSER_VERSION,
            presence_model_sha256=self.presence.sha256,
            count_fallback_model=self.fallback.description,
            routing_source_sha256=self.routing_sha256,
            device=self.fallback.device,
            record_schema=RECORD_SCHEMA_VERSION,
        )

    def run_one(self, text: str, report_id: str = "report") -> PipelineRecord:
        return self.run([(report_id, text)])[0]

    def run(self, reports: Iterable[tuple[str, str]]) -> list[PipelineRecord]:
        reports = [(rid, text or "") for rid, text in reports]
        texts = [t for _, t in reports]
        probabilities = self.presence.probabilities(texts)
        # Liver-only input: the whole text is the liver text (one span, so evidence offsets are the input's).
        livers = [LiverText(t, [(0, len(t))]) if t.strip() else LiverText("", []) for t in texts]
        parsed = [extract_liver_lesion_features_v1_2(lt.text) for lt in livers]

        # H uses C3 only where parser v1.2 gives no count (hybrid.hybrid_h).
        need = [i for i, p in enumerate(parsed) if p["has_lesion"] is not False and p["lesion_count"] is None]
        fallback = dict(zip(need, self.fallback.predict([livers[i].text for i in need])))

        versions = self.versions()
        return [
            self._record(rid, text, probabilities[i], livers[i], parsed[i], fallback.get(i), versions)
            for i, (rid, text) in enumerate(reports)
        ]

    def _record(self, report_id: str, text: str, probability: float, liver: LiverText,
                parser: dict[str, Any], c3: CountFallbackResult | None, versions: ComponentVersions) -> PipelineRecord:
        has_lesion = probability >= self.presence.threshold
        hybrid = hybrid_h(parser, c3.fields if c3 else {})
        count = count_value(hybrid)
        from_parser = parser["has_lesion"] is False or parser["lesion_count"] is not None
        source = "parser_v1_2" if from_parser else ("C3" if count is not None else None)

        fields = [
            FieldResult(field="presence", status="extracted", system="P1", source="P1",
                        value=has_lesion, score=probability),
            FieldResult(field="count", status="extracted" if count is not None else "abstained", system="C5",
                        source=source, value=count, score=c3.count_score if source == "C3" else None,
                        # Amendment 10, with hybrid H: only these three reasons can occur.
                        reason="explicit" if from_parser else "c3_fallback" if source == "C3" else "unresolved"),
            *(FieldResult(field=f, status="not_ready") for f in NOT_READY),
        ]

        evidence = []
        if source == "parser_v1_2":
            wanted = "liver_lesions.has_lesion" if parser["has_lesion"] is False else "liver_lesions.lesion_count"
            for ev in parser["evidence"]:
                if ev["target_field"] != wanted:
                    continue
                mapped = map_span(liver, text, ev["start"], ev["end"])
                if mapped:
                    evidence.append(EvidenceSpan(target_field="liver_lesions.lesion_count", text=text[mapped[0]:mapped[1]],
                                                 start=mapped[0], end=mapped[1]))

        reasons = [m["reason"] for m in parser["missing_or_unclear"]
                   if m["field"] in ("liver_lesions.lesion_count", "liver_lesions.has_lesion")]
        parser_reason = reasons[0] if reasons else None
        missing = []
        if count is None:
            missing.append(MissingOrUnclearField(field="liver_lesions.lesion_count",
                                                 reason=parser_reason or "not_mentioned"))

        flags = []
        if count is not None and has_lesion != (count != "0"):
            flags.append(ReviewFlag(code="presence_count_conflict",
                                    detail=f"presence (P1) is {has_lesion} but the count (H, {source}) is {count}"))
        if count is None:
            flags.append(ReviewFlag(code="count_abstained", detail="neither parser v1.2 nor C3 gave a count"))
        if source == "C3" and parser_reason == "unquantified":
            # Phase 8 plan §9: H takes C3's count where the report states none (C3 0.43 on Challenge-A).
            flags.append(ReviewFlag(code="unquantified_count_from_c3",
                                    detail="the report states no number of lesions; the count is C3's (plan §9)"))
        if not liver.text:
            flags.append(ReviewFlag(code="empty_liver_text", detail="the liver-only input text is empty"))
        if c3 is not None and c3.truncated:
            flags.append(ReviewFlag(code="truncated_input",
                                    detail="the liver-only text exceeds C3's 512 tokens; C3 read its head only"))
        flags = [f.model_copy(update={"severity": FLAG_SEVERITY[f.code]}) for f in flags]

        return PipelineRecord(
            id=report_id,
            liver_lesions=LiverLesionsInference(has_lesion=has_lesion, lesion_count=_count_int(count),
                                                largest_lesion=None),
            fields=fields,
            evidence_spans=evidence,
            missing_or_unclear=missing,
            review_flags=flags,
            # Every flag H can raise is critical or review, so this equals the 1.0 rule bool(flags).
            needs_review=any(f.severity != "info" for f in flags),
            versions=versions,
            # Hybrid H on liver-only input: described when the input is not empty. v1.2 computes
            # neither borrowed fields nor OCR repairs, so both stay None ("not computed").
            liver_described=bool(liver.text),
        )
