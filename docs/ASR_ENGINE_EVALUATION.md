# Why FASTER-WHISPER is the default engine, and when PARAKEET makes sense

`ASR_ENGINE=AUTO` runs `FASTER-WHISPER` on every host. `PARAKEET` runs NVIDIA's
Parakeet-TDT-0.6B-v3, which is much faster but knows 25 languages. This page says when to pick
which, and holds the measurements behind the choice.

The runs are from October 2026, before HolyWhisper 2.0. `FASTER-WHISPER` and `INTEL-WHISPER` ran
Whisper large-v3 in all of them. `INTEL-WHISPER`'s default has since become large-v3-turbo, and so
has `FASTER-WHISPER`'s on a CPU. Turbo hasn't been compared with `PARAKEET`.

## Which engine to use

| Your case | Engine |
| :--- | :--- |
| Bazarr, or a library in many languages | `FASTER-WHISPER`, or `INTEL-WHISPER` on an Intel GPU |
| All audio in the 25 languages, each request names its language, and speed matters most | `PARAKEET` |
| Many requests without a language | `FASTER-WHISPER` or `INTEL-WHISPER` |
| Translation to English | `FASTER-WHISPER` or `INTEL-WHISPER` |
| An NVIDIA card with 8 GB or less | `FASTER-WHISPER`. `PARAKEET` needs the settings [below](#memory), and is only fast when the request names its language |

The 25 languages are Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish,
French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese,
Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian.

## Why FASTER-WHISPER stays the default

1. **Languages.** Whisper knows 99 languages, Parakeet 25. Bazarr sends whatever the library
   holds, such as Japanese, Korean, Hindi, Arabic or Turkish. Parakeet doesn't fail on such audio.
   It writes it down in the nearest language it knows, and nothing in the answer says so.
2. **Language detection.** `/detect-language`, gap filling and detection per speech region all
   need a model that can name the language. Parakeet can't, so a Whisper model has to stay loaded
   next to it.
3. **Translation.** Whisper translates to English. Parakeet has no translation.
4. **One engine everywhere.** `AUTO` means the same engine on every host, and the real-audio tests
   and their limits are set for that engine.

`PARAKEET` covers the first three with a Whisper companion (`ASR_MODEL`), which answers language
detection, translates, and transcribes every language outside the 25. That works, and on the RTX
5090 those results are the same as plain Whisper's. But they take Whisper's time, and much longer
when the companion has to run on the CPU.

Making it the default would take all of this, measured with
`scripts/remote_validate.sh --suite bench` on each kind of host:

- a word error rate (WER) no higher than `FASTER-WHISPER`'s on the 25 languages, on real speech
  as well as on the generated clips
- the same results as `FASTER-WHISPER` for every language sent to the companion
- no more missed passages and no more text over silence on the 20-minute clips
- `/detect-language` as fast as today on every host, also where the companion runs on the CPU
- no fallback to the CPU in `/status` on any host with an accelerator

## What was measured

The benchmark sends the same clips to each engine: 82 clips in Parakeet's languages, 33 in other
languages, 10 without a language, 10 to translate and 11 for language detection. The clips are
generated speech, short and clean. WER is the mean, and RTF (processing time divided by audio
length, lower is faster) is the median. The engine itself ran on the GPU on all
three machines.

### RTX 5090 (32 GB)

The companion ran on the GPU too.

| | FASTER-WHISPER | PARAKEET |
| :--- | ---: | ---: |
| Parakeet's languages, language given: WER | **0.077** | 0.104 |
| Parakeet's languages, language given: RTF | 0.171 | **0.026** |
| Language detected automatically: WER | **0.055** | 0.085 |
| Translation: WER | 0.494 | 0.494 (Whisper) |
| Checks passed on the 20-minute clips | 44 of 44 | 44 of 44 |
| Time for those clips | 16.6 min | **7.4 min** |

Parakeet decodes about 6.5 times as fast, at a WER about three points higher. The 33 clips in
other languages score the same on both, 0.336, because Whisper transcribes them either way.

### RTX 3080 laptop (8 GB)

The companion ran on the CPU, since the card can't hold both models (see [Memory](#memory)).

| WER / RTF / time per request | FASTER-WHISPER | PARAKEET |
| :--- | :--- | :--- |
| Parakeet's languages, language given | **0.077** / 0.159 / 0.70 s | 0.104 / **0.063** / 0.24 s |
| Other languages, language given | **0.340** / 0.153 / 1.0 s | 0.348 / 2.16 / 13.5 s |
| Language detected automatically | **0.055** / 0.29 / 5.5 s | 0.085 / 2.08 / 23.0 s |
| Translation | 0.494 / 0.28 / 5.3 s | 0.500 / 4.54 / 38.5 s |
| `/detect-language` | **3.5 s** | 10.3 s |

The 20-minute clips took 31 to 42 minutes each with `PARAKEET`, against RTF 0.15 to 0.2 with
`FASTER-WHISPER`. The decoding is fast. The time goes into detecting the language of every speech
region (`ASR_SEGMENT_FIRST`) with large-v3 on the CPU. On the RTX 5090, where the companion runs on
the GPU, that cost is gone.

### Intel Core Ultra 255H (Arc 140T iGPU)

The companion ran on the CPU, because `FASTER-WHISPER` can't use an Intel GPU.

| WER / RTF / time per request | INTEL-WHISPER | PARAKEET |
| :--- | :--- | :--- |
| Parakeet's languages, language given | **0.076** / 0.437 / 1.63 s | 0.104 / **0.288** / 0.90 s |
| Other languages, language given | **0.278** / 0.500 | 0.339 / 1.23 |
| Language detected automatically | **0.057** / 0.40 / 7.7 s | 0.085 / 1.98 / 22.9 s |
| Translation | 0.472 / 0.28 / 6.6 s | 0.461 / 3.58 / 33.6 s |
| `/detect-language` | **4.8 s** | 10.0 s |

Parakeet is only 1.5 times as fast here. Everything that needs Whisper is slower, and that
includes language detection, which Bazarr asks for most often. For Bazarr on an Intel GPU,
`INTEL-WHISPER` is the better engine.

### Real speech, Romanian

A separate test on the RTX 5090 used recorded speech instead of generated clips. It ran the models
through `transformers`, not through HolyWhisper.

| | Whisper large-v3 | Parakeet-TDT-0.6B-v3 |
| :--- | ---: | ---: |
| FLEURS, 883 sentences: WER | **8.91%** | 12.60% |
| VoxPopuli, 1,330 sentences: WER | 10.14% | **9.15%** |
| 35 minutes in one file, generated speech: WER | 17.2% | **11.9%** |
| Text made up on reversed speech, characters per minute | 841 | **451** |

So the gap on generated clips doesn't settle which engine is more accurate. Real speech in one
language went both ways, and no other language was tested like this.

### Published numbers

These come from NVIDIA and the Open ASR Leaderboard and weren't measured here. They are for clean
read speech, and say little about film audio, music or mixed languages.

| | Whisper large-v3 | Parakeet-TDT-0.6B-v3 |
| :--- | :--- | :--- |
| Parameters | 1.55 billion | 0.6 billion |
| Languages | 99 | 25 European |
| Names the language | yes | no |
| Translation | to English | none |
| English, average WER | about 7.4 | 6.32 |
| German, French, Italian, Spanish and Portuguese, average WER | – | 4.81 |
| FLEURS, 25 languages, average WER | – | 11.97 |

Sources: the [Parakeet model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), its paper
([arXiv 2509.14128](https://arxiv.org/abs/2509.14128)) and the *Open ASR Leaderboard* paper
([arXiv 2510.06961](https://arxiv.org/abs/2510.06961)).

## Memory

Parakeet, its companion and vocal isolation for language detection share the GPU. On the 8 GB card
they didn't fit with their defaults. Requests failed for lack of memory, or Parakeet moved to the
CPU without the transcript showing it. These settings worked:

```bash
NEMO_COMPANION_DEVICE=CPU
NEMO_GPU_MEM_LIMIT_MB=3072
```

Read `/status` after a change like this. A correct transcript doesn't show where the work ran.

On the CPU, Parakeet and vocal isolation together need more than 6 GB of memory. In a container with a limit of 6 GB, a piece of
15 seconds was enough to run out.

The model alone, on 20-second German chunks:

| Device | Precision | Chunks at once | Times real time | Peak GPU memory |
| :--- | :--- | ---: | ---: | ---: |
| RTX 3080 laptop | fp32 | 1 | 82 | 3.2 GB |
| RTX 3080 laptop | fp32 | 4 | 123 | 4.0 GB |
| RTX 3080 laptop | int8 | 4 | 7.6 | 1.8 GB |
| Intel UHD iGPU (OpenVINO) | fp32 | 4 | 9.1 | not measured |
| Intel UHD iGPU (OpenVINO) | int8 | 4 | doesn't run | |
| CPU, 4 threads (i9-11900H) | fp32 / int8 | 4 | 4.3 / 4.0 | |

That is why `NEMO_QUANTIZATION=AUTO` means fp32 on a GPU and int8 on the CPU, and why
`NEMO_BATCH_SIZE` is 4.

## What is different with PARAKEET

- `initial_prompt` and `beam_size` do nothing on requests Parakeet serves. They still work on
  requests that go to the companion.
- Subtitle lines are built from Parakeet's word times. A line is at most 7 seconds and 84
  characters, and ends at the end of a sentence or at a pause over 0.8 s.
- Punctuation and capitals come from Parakeet, not from Whisper.
- Parakeet is a transducer, a kind of model that doesn't fall into Whisper's repetition loops.
- Language detection runs where the companion runs. On an Intel GPU that is the CPU.

How the two models share a worker and how requests are routed is in
[ARCHITECTURE.md](ARCHITECTURE.md#nvidia-nemo-engine-parakeet). The settings are the `NEMO_*` rows in
[REFERENCE.md](REFERENCE.md#configuration-reference).

## What these numbers don't cover

- **The current Parakeet files.** The ONNX files used here have since disappeared from Hugging
  Face, so on 2026-12-17 HolyWhisper moved to newer ones (`modules/core/nemo_catalog.py`). On one TV
  episode the new v3 file (int8, on a CPU) and the old one (fp32, on an Arc A380) differ by a WER of
  0.024, with the same word starts. That compares precision and device along with the file. The
  English-only v2 file has only transcribed the short test clip on a CPU.
- **Canary.** NVIDIA's Canary-1B-v2 was measured in the same runs. The `CANARY` engine was removed
  in 2.1, and its numbers are in
  [this page as of 2.0.1](https://github.com/mandopatriot/HolyWhisper/blob/v2.0.1/docs/ASR_ENGINE_EVALUATION.md).
