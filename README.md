# About

A basic video meeting to transcription service that runs locally. Uses `pyannote` and `parakeet-mlx` to transcribe videos (turned into audio with `ffmpeg`) with speaker annotations on Apple Silicon.

> 🚧 Most of this code was written by AI. It's filled with emojis and sloppy code, but it works for what I need.

## Setup

Requires a Huggingface account, API token, and accept terms and conditions of the community `pyannote` diarization model.

## Run it

```
uv run main.py -i {directory_of_videos} -o {directory_of_transcriptions}
```

## Further cleanup of transcripts

Unfortunately, `pyannote` diarization is not very good so the resulting transcript has inconsistent speaker attribution, truncated words, incorrect punctuation, lots of filler words, incorrect formatting, and some garbled numbers.

Luckily, you can greatly improve the quality of the transcript by running it through an LLM and asking it to clean it up.
