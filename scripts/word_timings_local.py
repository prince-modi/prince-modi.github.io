#!/usr/bin/env python3
"""Write read-along word timings for post narration, locally and for free.

For each static/audio/<slug>.mp3, runs Whisper on this machine (Apple Silicon,
via mlx-whisper) with word-level timestamps and writes
static/audio/<slug>.words.json, the file the post page uses to highlight words
as the narration plays. The audio itself is not changed.

Setup (once, in any virtualenv):  pip install mlx-whisper
Usage:
  python scripts/word_timings_local.py               # posts missing a .words.json
  python scripts/word_timings_local.py --all         # redo every post
  python scripts/word_timings_local.py attention     # specific posts
  python scripts/word_timings_local.py --fix-hyphens # re-merge split hyphenated words in existing files
"""

import json
import sys
from pathlib import Path

try:
    import mlx_whisper
except ImportError:  # only needed for transcription
    mlx_whisper = None

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = REPO_ROOT / "static" / "audio"
MODEL = "mlx-community/whisper-large-v3-turbo"


def timings_for(mp3):
    result = mlx_whisper.transcribe(
        str(mp3),
        path_or_hf_repo=MODEL,
        word_timestamps=True,
        language="en",
        condition_on_previous_text=False,
    )
    words = []
    for segment in result.get("segments", []):
        for w in segment.get("words", []):
            text = w["word"].strip()
            if text:
                words.append({"w": text, "s": round(w["start"], 2), "e": round(w["end"], 2)})
    return merge_hyphen_fragments(words)


def merge_hyphen_fragments(words):
    """Whisper splits "per-head" into "per" and "-head"; join them so they match the page."""
    merged = []
    for w in words:
        if merged and w["w"].startswith("-") and len(w["w"]) > 1:
            merged[-1] = {"w": merged[-1]["w"] + w["w"], "s": merged[-1]["s"], "e": w["e"]}
        else:
            merged.append(w)
    return merged


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    redo_all = "--all" in sys.argv
    if "--fix-hyphens" in sys.argv:
        # Re-apply the hyphen merge to existing timing files without re-running Whisper.
        for f in sorted(AUDIO_DIR.glob("*.words.json")):
            words = json.loads(f.read_text(encoding="utf-8"))
            f.write_text(json.dumps(merge_hyphen_fragments(words), ensure_ascii=False), encoding="utf-8")
        return 0
    mp3s = sorted(AUDIO_DIR.glob("*.mp3"))
    if args:
        mp3s = [m for m in mp3s if m.stem in args]
    elif not redo_all:
        mp3s = [m for m in mp3s if not m.with_suffix(".words.json").exists()]
    if not mp3s:
        print("Nothing to do.")
        return 0
    for mp3 in mp3s:
        words = timings_for(mp3)
        out = mp3.with_suffix(".words.json")
        out.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
        print(f"{mp3.stem}: {len(words)} words -> {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
