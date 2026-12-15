"""Run the NLP API on this machine (release 1.0; ``liversira_ai.nlp.api``).

    python -m scripts.nlp.serve [--port 8000] [--device cuda|cpu]

It listens on 127.0.0.1 only, unless ``--host`` says otherwise. It refuses to start if any frozen
file differs from the Phase 8 freeze or the release freeze; ``--dev`` skips the release check
(not the Phase 8 one) while a next release is being built. The base ClinicalBERT checkpoint is
read from the local Hugging Face cache unless ``--allow-download`` is given.
"""

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the NLP pipeline over HTTP on this machine.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("cuda", "cpu"), help="device for C3 (default: cuda when available)")
    parser.add_argument("--allow-download", action="store_true",
                        help="let transformers fetch the pinned base checkpoint if it is not cached")
    parser.add_argument("--dev", action="store_true", help="start even if the release files differ from the freeze")
    args = parser.parse_args()
    if not args.allow_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import uvicorn

    from liversira_ai.nlp.api import create_app
    from liversira_ai.nlp.pipeline import Pipeline
    from liversira_ai.nlp.release import check_release

    problems = check_release()
    if problems and not args.dev:
        raise SystemExit("not the frozen release:\n- " + "\n- ".join(problems))
    pipeline = Pipeline.load(device=args.device)  # raises if a Phase 8 file changed
    pipeline.run_one("The liver is normal.")  # no lesion statement, so C3 runs: load it now, not on the first request
    uvicorn.run(create_app(pipeline), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
