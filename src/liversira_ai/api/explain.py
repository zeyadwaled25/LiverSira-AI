"""Plain-language explanations and caveats added to each model output.

They only restate what the model returned and what its model card says; they add no
new judgement. Grad-CAM is deliberately not offered: on SMC-LUD its mass falls on the
edges of the ultrasound fan, not on the lesion (``docs/cv/model_card.md``).
"""

from typing import Any

GENERAL_CAVEAT = ("Research prototype for a graduation project. It is not a medical device and must not be "
                  "used to diagnose or treat anyone.")

IMAGE_CAVEATS = [
    GENERAL_CAVEAT,
    "The model only separates HCC from Hemangioma. It has no 'normal' or 'other lesion' answer, so every "
    "accepted image gets one of the two.",
    "On its training data the model also relies on the image frame (corners, aspect ratio), not only the lesion, "
    "and it has not been tested on images from other hospitals or machines.",
    "The threshold favours finding HCC (at least 95% of HCC images on Validation), so some Hemangiomas are called HCC.",
]

REPORT_CAVEATS = [
    GENERAL_CAVEAT,
    "The text models were developed and tested on CT reports only; no ultrasound report has been tested yet.",
    "Only lesion presence and lesion count are reported. Segments, attenuation and size are not ready, "
    "so no value is given for them.",
]

COUNT_REASONS = {
    "explicit": "The report states it (a number, a list of lesions, or a stated absence).",
    "zero_rule": "No lesion is mentioned, the liver is described and the presence model finds none.",
    "unquantified": "Lesions are mentioned without a number.",
    "liver_not_described": "The report does not describe the liver.",
    "not_mentioned_p1_present": "No lesion is mentioned, but the presence model leans towards a lesion.",
    "c3_fallback": "The rule-based parser found no count, so the ClinicalBERT model estimated it.",
    "unresolved": "No system could give a count.",
}


def percent(p: float) -> str:
    if p < 0.01:
        return "under 1%"
    if p > 0.99:
        return "over 99%"
    return f"{p:.0%}"


def explain_image(result: dict[str, Any]) -> list[str]:
    if result["status"] != "ok":
        return [result.get("warning") or "The image was not classified."]
    p, t = result["p_hcc"], result["threshold"]
    side = "at or above" if p >= t else "below"
    lines = [
        f"The model gives a probability of {percent(p)} that the lesion is HCC rather than Hemangioma.",
        f"This is {side} the decision threshold of {percent(t)}, so the result is {result['decision']}.",
        "The probability is calibrated: it was adjusted on held-out images so that, on data like the training "
        "set, it matches how often that answer is right.",
    ]
    if abs(p - t) < 0.1:
        lines.append("The probability is close to the threshold, so this result is less certain than most.")
    return lines


def explain_report(record: dict[str, Any], liver_text: str) -> list[str]:
    fields = {f["field"]: f for f in record["fields"]}
    lines = []
    if not liver_text.strip():
        lines.append("No sentence about the liver was found in the report, so the models had nothing to read.")
    presence = fields.get("presence", {})
    if presence.get("value") is not None:
        score = presence.get("score")
        said = "a liver lesion is present" if presence["value"] else "no liver lesion is present"
        lines.append(f"The presence model says {said}" + (f" (score {score:.2f}, not calibrated)." if score is not None
                                                           else "."))
    count = fields.get("count", {})
    reason = count.get("reason")
    if count.get("value") is not None:
        lines.append(f"Lesion count: {count['value']}. " + COUNT_REASONS.get(reason, ""))
    elif reason:
        lines.append("No lesion count. " + COUNT_REASONS.get(reason, ""))
    if record.get("evidence_spans"):
        lines.append("The highlighted text is the evidence the parser used for the count.")
    if record.get("needs_review"):
        lines.append("Flagged for review by a person: see the review flags.")
    return lines
