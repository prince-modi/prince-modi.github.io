#!/usr/bin/env python3
"""Generate narration audio + word-level timestamps for blog posts via OpenAI.

Scans content/post/<slug>/index.md, and for any post that doesn't already
have a static/audio/<slug>.mp3, strips the markdown down to plain text
(dropping code blocks, images, and math notation -- none of which read
aloud sensibly), splits it into chunks under OpenAI's per-request character
limit, synthesizes each chunk with the TTS API, transcribes each chunk back
with Whisper to recover word-level timestamps (offset by cumulative chunk
duration), and concatenates the chunks into a single mp3 via ffmpeg. Word
timestamps are written to static/audio/<slug>.words.json for the frontend's
click-to-seek / read-along highlighting.

Requires OPENAI_API_KEY in the environment. If it's not set, exits quietly
(so local `hugo` builds without the key don't fail). Transcription failures
are non-fatal -- the mp3 is still produced, just without a .words.json.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import requests
except ImportError:  # only needed for generation, not for --check
    requests = None

REPO_ROOT = Path(__file__).resolve().parent.parent
POSTS_DIR = REPO_ROOT / "content" / "post"
AUDIO_DIR = REPO_ROOT / "static" / "audio"
TTS_MODEL = "tts-1"
TTS_VOICE = "onyx"
TRANSCRIBE_MODEL = "whisper-1"
MAX_CHARS = 3800  # OpenAI's TTS input limit is 4096 chars; leave margin
SPEECH_URL = "https://api.openai.com/v1/audio/speech"
TRANSCRIBE_URL = "https://api.openai.com/v1/audio/transcriptions"


def strip_frontmatter(text):
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:]
    return text


def is_draft(index_md):
    """True when the post's front matter has draft: true, so it isn't on the site."""
    text = index_md.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return False
    end = text.find("\n---", 3)
    front = text[3:end] if end != -1 else ""
    return re.search(r"^draft:\s*true\s*$", front, re.MULTILINE | re.IGNORECASE) is not None


def markdown_to_text(md):
    text = md
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)  # fenced code blocks
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.DOTALL)  # block math ($$...$$)
    text = re.sub(r"\\\[.*?\\\]", "", text, flags=re.DOTALL)  # block math (\[...\])
    text = re.sub(r"\$[^$\n]+\$", "", text)  # inline math ($...$)
    text = re.sub(r"\\\(.*?\\\)", "", text)  # inline math (\(...\))
    text = re.sub(r"\{\{[<%].*?[>%]\}\}", "", text, flags=re.DOTALL)  # Hugo shortcodes
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # images
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links -> link text
    text = re.sub(r"`([^`]*)`", r"\1", text)  # inline code -> content
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)  # heading markers
    text = re.sub(r"(\*\*\*|\*\*|\*|___|__|_)", "", text)  # bold/italic markers
    text = re.sub(r"^>\s?", "", text, flags=re.MULTILINE)  # blockquote markers
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)  # bullet markers
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)  # numbered list markers
    text = re.sub(r"^-{3,}$", "", text, flags=re.MULTILINE)  # horizontal rules
    text = re.sub(r"<[^>]+>", "", text)  # stray HTML tags
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text, max_chars=MAX_CHARS):
    """Greedily pack sentences into chunks under max_chars, splitting on sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(sentence), max_chars):
                chunks.append(sentence[i:i + max_chars])
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [c for c in chunks if c.strip()]


def synthesize_chunk(text, api_key):
    response = requests.post(
        SPEECH_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": TTS_MODEL, "voice": TTS_VOICE, "input": text},
        timeout=120,
    )
    response.raise_for_status()
    return response.content


def transcribe_chunk(audio_bytes, api_key):
    """Returns a list of {"word", "start", "end"} dicts (seconds, relative to this chunk)."""
    response = requests.post(
        TRANSCRIBE_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        files={"file": ("chunk.mp3", audio_bytes, "audio/mpeg")},
        data={
            "model": TRANSCRIBE_MODEL,
            "response_format": "verbose_json",
            "timestamp_granularities[]": "word",
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json().get("words", [])


def get_duration_seconds(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(result.stdout.strip())


def concat_mp3s(mp3_paths, output_path):
    if len(mp3_paths) == 1:
        mp3_paths[0].rename(output_path)
        return
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for p in mp3_paths:
            f.write(f"file '{p.resolve()}'\n")
        list_path = f.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
             "-c", "copy", str(output_path)],
            check=True, capture_output=True, text=True,
        )
    finally:
        os.unlink(list_path)


def content_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_for_post(post_dir, api_key):
    slug = post_dir.name
    index_md = post_dir / "index.md"
    if not index_md.exists():
        return False

    raw = index_md.read_text(encoding="utf-8")
    text = markdown_to_text(strip_frontmatter(raw))
    if len(text) < 50:
        print(f"  skip {slug}: not enough text content")
        return False

    output_path = AUDIO_DIR / f"{slug}.mp3"
    hash_path = AUDIO_DIR / f"{slug}.hash"
    words_path = AUDIO_DIR / f"{slug}.words.json"
    current_hash = content_hash(text)

    if (output_path.exists() and hash_path.exists()
            and hash_path.read_text(encoding="utf-8").strip() == current_hash):
        return False  # unchanged since last generation

    is_regen = output_path.exists()
    chunks = chunk_text(text)
    note = " (content changed, regenerating)" if is_regen else ""
    print(f"  {slug}: {len(text)} chars -> {len(chunks)} chunk(s){note}")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    all_words = []
    time_offset = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        part_paths = []
        for i, chunk in enumerate(chunks):
            audio_bytes = synthesize_chunk(chunk, api_key)
            part_path = tmp_path / f"part-{i:03d}.mp3"
            part_path.write_bytes(audio_bytes)
            part_paths.append(part_path)

            try:
                words = transcribe_chunk(audio_bytes, api_key)
                for w in words:
                    all_words.append({
                        "w": w["word"],
                        "s": round(w["start"] + time_offset, 2),
                        "e": round(w["end"] + time_offset, 2),
                    })
            except Exception as e:
                print(f"    WARNING: transcription failed for {slug} chunk {i}: {e}", file=sys.stderr)

            time_offset += get_duration_seconds(part_path)

        concat_mp3s(part_paths, output_path)

    hash_path.write_text(current_hash, encoding="utf-8")
    print(f"  wrote {output_path.relative_to(REPO_ROOT)}")

    if all_words:
        words_path.write_text(json.dumps(all_words), encoding="utf-8")
        print(f"  wrote {words_path.relative_to(REPO_ROOT)} ({len(all_words)} words)")
    else:
        # Don't leave a stale words file around from a previous version of this post's audio.
        words_path.unlink(missing_ok=True)
        print(f"  no word timestamps for {slug} (transcription unavailable)")

    return True


def posts_needing_audio():
    """Slugs whose narration is missing or out of date (no network or ffmpeg needed)."""
    needed = []
    for post_dir in sorted(POSTS_DIR.iterdir()) if POSTS_DIR.exists() else []:
        index_md = post_dir / "index.md"
        if not index_md.exists() or is_draft(index_md):
            continue
        text = markdown_to_text(strip_frontmatter(index_md.read_text(encoding="utf-8")))
        if len(text) < 50:
            continue
        mp3 = AUDIO_DIR / f"{post_dir.name}.mp3"
        hash_path = AUDIO_DIR / f"{post_dir.name}.hash"
        if not (mp3.exists() and hash_path.exists()
                and hash_path.read_text(encoding="utf-8").strip() == content_hash(text)):
            needed.append(post_dir.name)
    return needed


def main():
    if "--check" in sys.argv:
        # Print the posts that need audio; CI uses this to skip installing ffmpeg and calling the API.
        needed = posts_needing_audio()
        print(" ".join(needed))
        return 0

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY not set, skipping audio generation.")
        return 0

    if not POSTS_DIR.exists():
        print(f"No posts directory at {POSTS_DIR}")
        return 0

    for post_dir in sorted(POSTS_DIR.iterdir()):
        if not post_dir.is_dir() or not (post_dir / "index.md").exists():
            continue
        if is_draft(post_dir / "index.md"):
            continue
        try:
            generate_for_post(post_dir, api_key)
        except requests.HTTPError as e:
            body = e.response.text[:500] if e.response is not None else ""
            print(f"  ERROR generating audio for {post_dir.name}: {e}\n  {body}", file=sys.stderr)
        except Exception as e:
            print(f"  ERROR generating audio for {post_dir.name}: {e}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
