"""Compare June Zipformer and X-ASR on the pinned runtime, one model at a time."""

from tools.benchmark_nemotron_models import main

if __name__ == "__main__":
    raise SystemExit(main(x_asr=True))
