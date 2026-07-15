# 🎙️ Voice Biomarker Screening

Extracts acoustic voice biomarkers — jitter, shimmer, pause structure,
and speech rate variability — from a short voice recording. These are
real categories of measurement used in published speech science and
neurological voice research (Parkinson's disease voice studies,
depression-related psychomotor speech changes, vocal fold pathology).

> ⚠️ **Not a medical device or diagnostic tool.** Cannot detect,
> screen for, or rule out any condition. See "Important limitations"
> below before using this for anything beyond curiosity/education.

## What it measures

1. **Jitter** — cycle-to-cycle pitch (F0) instability
2. **Shimmer** — cycle-to-cycle amplitude instability
3. **Pause ratio** — fraction of a recording that's silence
4. **Speech rate variability** — consistency of speech "chunk" durations

All four are computed entirely locally via `librosa` — no external
dataset, no network dependency, no API calls.

## Important limitations (read before use)

**This implementation's numbers are not clinically calibrated, and
this was verified by testing, not assumed.** Clinical jitter/shimmer
tools (e.g. Praat) use precise pitch-synchronous glottal cycle
marking. This implementation uses windowed pitch/amplitude estimation
(`librosa.pyin` + RMS energy), which is far more practical to build
and run in a browser-deployable app, but smooths out fine cycle-to-
cycle detail.

**How this was actually measured, not just assumed:** synthetic test
audio was generated with a known, deliberate 10x difference in
injected jitter/shimmer between two conditions. This implementation
correctly detected the *direction* of that difference (higher-jitter
audio scored higher) but the *magnitude* came out far smaller than the
injected values and nowhere close to standard clinical reference
thresholds. See `test_pipeline.py` for the actual test and numbers.

**Practical conclusion:** use this tool to compare **your own
recordings against each other over time**, under similar recording
conditions — not against any absolute "normal" threshold you might
find in clinical literature. The same measurement bias applies
consistently across your own recordings, so relative change between
them is meaningful even though absolute values aren't clinically
calibrated. The app's UI is built around this framing deliberately —
there's no "your score is normal/abnormal" indicator anywhere, only
your own trend over repeated recordings.

**Recording quality dominates the signal.** Background noise, mic
quality, and distance from the microphone will change these numbers
more than genuine voice differences will. Keep recording conditions
as consistent as possible if you're comparing over time.

## Project structure

```
voice-biomarker-screening/
├── app.py                  # Streamlit app (deploy this)
├── voice_biomarkers.py       # Core signal-processing pipeline
├── test_pipeline.py            # Synthetic-audio validation (see above)
├── requirements.txt
└── README.md
```

## Setup (local)

```bash
git clone <your-repo-url>
cd voice-biomarker-screening
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Optional: verify the pipeline works correctly on your machine
python test_pipeline.py

streamlit run app.py
```

## Deploying to Streamlit Community Cloud

No dataset, no training step, no network dependency at runtime — push
the repo as-is and point Streamlit Cloud at `app.py`.

## Tech stack

- **librosa** — pitch tracking (`pyin`), RMS energy, silence detection
- **soundfile** — audio I/O
- **NumPy** — signal array processing
- **Streamlit** — UI, session history, CSV export
- **Plotly** — waveform, pitch contour, and trend visualizations

## Recording tips

- Read a **fixed sentence** consistently across recordings (e.g. "The
  quick brown fox jumps over the lazy dog", or count 1-20) — this
  makes recordings actually comparable to each other
- 15-30 seconds is enough
- Quiet room, consistent distance from the microphone

## Possible extensions

- Sustained-vowel mode ("aaaah" for 5 seconds) — the actual clinical
  standard protocol for jitter/shimmer, more sensitive than
  connected speech
- True pitch-synchronous cycle marking for clinically-comparable
  absolute jitter/shimmer values (a meaningfully larger engineering
  effort — see `test_pipeline.py` comments for why the current
  windowed approach can't get there)
- Formant frequency tracking (F1/F2), another studied speech biomarker
- Persistent storage across sessions (currently session-only, same
  honest limitation as the Neuroplasticity Tracker project)
