# How HolyWhisper compares with subgen

The numbers behind the README's "How it compares", with the method. All of it was measured on 2026-12-16 and 17. The last section is about something else, the Whisper Subtitles plugin's sync test.

## What ran

- **HolyWhisper** at commit caee2bb. On the Arc A380 it ran INTEL-WHISPER with large-v3-turbo, a 448-token cap per window and word-based subtitle layout, with vocal isolation and Intel word timestamps turned on (`ENABLE_VOCAL_SEPARATION=true`, `INTEL_WORD_TIMESTAMPS=true`). Those two become the GPU images' defaults in 2.0.0. At caee2bb they're off unless set. The A380 line timing comes from the same ten requests rerun on 5f0e9ef, the 2.0 image, whose word lead for turbo (0.08 s instead of 0.17 s) moves line starts. Its text was identical, word for word, on every title. The times are from the first run, made in the same nights as subgen's. The rerun took 47.3 min against 55.3, a difference with no code behind it, since wall time on the same image varied by up to about a fifth between runs. On the CPU it means FASTER-WHISPER with large-v3-turbo, a 0.3 speech threshold and word-based layout.
- **[subgen](https://github.com/McCloudS/subgen) 2026.12.7** with its defaults, once with each of its two models (large-v3-turbo and large-v3). On the A380 it ran its `vulkan` image (whisper.cpp on Vulkan), on the CPU its `cpu` image (whisper.cpp 1.9.5). Version 2026.12.11, current when these were scored, changed only cue output, language codes, the folder watcher and docs, so the runs stand. One of those output changes stops a cue that ends at or before its start, which could remove the odd zero-length cue.
- **The same requests for both**, shaped like Bazarr's. The audio goes as raw 16 kHz mono PCM with the language given, and an SRT comes back.
- **Hardware.** The A380 is one Arc A380 (6 GB) in a dedicated server, with no other requests running. The CPU runs used four cores of a desktop machine.

## The titles

Ten TV episodes and films, about 6.8 hours of audio, chosen to be hard in different ways. The CPU comparison uses five of them (Secret Invasion, Derry Girls, Kim's Convenience, Ted Lasso and The Office).

| title | what makes it hard | length | human subtitle |
| --- | --- | --- | --- |
| Secret Invasion S01E05 | score under the dialogue | 36.8 min | English subtitle file |
| Cars (2006) | animated, songs, crowd and race noise | 116.6 min | English subtitle file |
| Derry Girls S01E01 | fast accented dialogue, needle drops | 23.1 min | embedded SDH |
| Whose Line Is It Anyway? (US) S01E01 | improv, laughter, overlap, singing games | 22.0 min | broadcast captions |
| Bubble Guppies S01E01 | children's animation, many songs | 23.2 min | broadcast captions (roll-up) |
| Kim's Convenience S01E01 | accented sitcom dialogue | 21.9 min | embedded English subtitle |
| Ted Lasso S01E01 | background pop songs, UK and US accents | 30.9 min | embedded English subtitle |
| Reacher S01E01 | gunfire, fights, songs | 54.1 min | embedded English subtitle (web release) |
| Chernobyl S01E01 | whispers, alarms, drones | 58.9 min | English subtitle file (Blu-ray) |
| The Office (US) S01E01 | fast mockumentary, crosstalk | 23.4 min | embedded SDH |

Bubble Guppies' captions are roll-up broadcast captions, so its timing numbers mean less than the others'.

## What's measured

- **Words right** is 100% minus the word error rate against the human subtitle. Both texts are lowercased, punctuation and bracketed sound descriptions are removed, and credit lines are dropped first. Subtitles condense speech, so no system gets near 100%.
- **Spoken lines kept** counts human lines with at least half of their distinct words in the system's text within a second of the line. **Sung lines** are the human lines marked ♪, counted the same way.
- **Starts within 0.2 s** is the share of the system's lines that start within 0.2 s of the matching human line.
- **Lines over silence** are the system's lines with no human line and no word from a second reference within a second. That reference is [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), a different speech model, so a line counts only when neither a person nor another model heard speech there. Each such line is then classified with an audio tagger (PANNs MobileNetV2, the one HolyWhisper uses for sung lines) on the original mix as **sung** or **spoken-style**. A spoken-style line over silence is text made up where nobody speaks. Eight titles' Parakeet references come from one export (fp32, A380) and two (Whose Line, Bubble Guppies) from a later one (int8, CPU); on Secret Invasion those two agree to a WER of 0.024 with unchanged word starts.
- **Readability** counts lines written as a lowercase stream with no punctuation (three or more in a row), the pronoun "i" in lowercase, and lines that run three or more human lines together.
- **Repeat runs.** Secret Invasion, The Office and Cars were run twice on HolyWhisper and gave byte-identical subtitles both times.

## Totals

### Arc A380, ten titles

| | HolyWhisper | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Time for all ten | 55.3 min (47.3 min in a rerun) | 79.8 min | 116.0 min |
| Words right (weighted by reference words) | 82.1% | 82.8% | 83.3% |
| Spoken lines kept | 5584 of 6136 | 5636 | 5640 |
| Sung lines kept | 173 of 254 | 148 | 172 |
| Lines over silence, spoken-style | 33 | 144 | 92 |
| Lines over silence, sung | 62 | 103 | 91 |
| Starts within 0.2 s | 53.8% | 41.2% | 44.5% |
| Lowercase-stream lines | 4 | 273 | 219 |
| Lowercase "i" | 2 | 76 | 68 |
| Lines running three or more human lines together | 68 | 216 | 249 |

### CPU, five episodes

| | HolyWhisper | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Words right (weighted) | 85.7% | 87.5% | 87.2% |
| Spoken lines kept | 2246 of 2400 | 2268 | 2274 |
| Lines over silence, spoken-style | 0 | 48 | 30 |
| Lines over silence, sung | 3 | 25 | 25 |
| Starts within 0.2 s | 52.5% | 43.0% | 46.1% |
| Lowercase-stream lines | 81 | 95 | 97 |
| Lowercase "i" | 14 | 38 | 30 |
| Lines running three or more human lines together | 29 | 74 | 75 |

On the CPU, HolyWhisper's deletions run about twice subgen's, so it leaves out more quiet speech. `VAD_SPEECH_PAD_MS=1200` trades time for some of those lines ([TUNING.md](TUNING.md#vad-filter)).

Time for the five episodes (2.27 h of audio) on a quiet machine, four cores each: HolyWhisper 14.0 min (0.103× real time), subgen turbo 33.1 min, subgen large-v3 56.1 min. HolyWhisper per title: S01E05 138 s, Office 164, Derry 175, Kim 155, Ted 207. Its subtitles from this run were byte-identical to the scored run's.

## Per title

### Arc A380

| title | | words right | spoken lines kept | sung lines kept | starts within 0.2 s | spoken-style lines over silence | sung lines over silence | × real time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Secret Invasion S01E05 | HolyWhisper | 91.2% | 350/371 | 0/0 | 62% | 0 | 1 | 0.128 |
| Secret Invasion S01E05 | subgen turbo | 91.2% | 344/371 | 0/0 | 40% | 36 | 3 | 0.169 |
| Secret Invasion S01E05 | subgen large-v3 | 91.4% | 344/371 | 0/0 | 47% | 15 | 3 | 0.237 |
| Cars (2006) | HolyWhisper | 72.5% | 1295/1509 | 0/0 | 56% | 7 | 46 | 0.132 |
| Cars (2006) | subgen turbo | 73.9% | 1318/1509 | 0/0 | 50% | 33 | 55 | 0.202 |
| Cars (2006) | subgen large-v3 | 74.3% | 1326/1509 | 0/0 | 53% | 26 | 49 | 0.278 |
| Derry Girls S01E01 | HolyWhisper | 85.1% | 442/455 | 4/12 | 62% | 1 | 1 | 0.155 |
| Derry Girls S01E01 | subgen turbo | 87.5% | 447/455 | 0/12 | 47% | 0 | 1 | 0.206 |
| Derry Girls S01E01 | subgen large-v3 | 88.2% | 445/455 | 4/12 | 54% | 2 | 2 | 0.322 |
| Whose Line Is It Anyway? (US) S01E01 | HolyWhisper | 84.7% | 296/332 | 42/54 | 5% | 2 | 0 | 0.138 |
| Whose Line Is It Anyway? (US) S01E01 | subgen turbo | 83.2% | 295/332 | 43/54 | 13% | 7 | 3 | 0.201 |
| Whose Line Is It Anyway? (US) S01E01 | subgen large-v3 | 84.6% | 306/332 | 40/54 | 14% | 9 | 0 | 0.292 |
| Bubble Guppies S01E01 | HolyWhisper | 83.4% | 445/504 | 89/107 | 42% | 0 | 5 | 0.142 |
| Bubble Guppies S01E01 | subgen turbo | 83.2% | 458/504 | 79/107 | 32% | 1 | 6 | 0.191 |
| Bubble Guppies S01E01 | subgen large-v3 | 83.9% | 457/504 | 89/107 | 40% | 0 | 5 | 0.303 |
| Kim's Convenience S01E01 | HolyWhisper | 84.9% | 453/474 | 0/0 | 32% | 0 | 0 | 0.148 |
| Kim's Convenience S01E01 | subgen turbo | 84.4% | 455/474 | 0/0 | 28% | 2 | 4 | 0.206 |
| Kim's Convenience S01E01 | subgen large-v3 | 86.7% | 461/474 | 0/0 | 36% | 1 | 7 | 0.318 |
| Ted Lasso S01E01 | HolyWhisper | 83.4% | 526/582 | 1/1 | 68% | 3 | 9 | 0.134 |
| Ted Lasso S01E01 | subgen turbo | 84.4% | 539/582 | 1/1 | 52% | 1 | 11 | 0.201 |
| Ted Lasso S01E01 | subgen large-v3 | 82.9% | 526/582 | 1/1 | 53% | 4 | 12 | 0.312 |
| Reacher S01E01 | HolyWhisper | 87.8% | 846/870 | 37/80 | 50% | 9 | 0 | 0.136 |
| Reacher S01E01 | subgen turbo | 88.0% | 840/870 | 25/80 | 40% | 11 | 4 | 0.199 |
| Reacher S01E01 | subgen large-v3 | 89.0% | 843/870 | 38/80 | 39% | 2 | 3 | 0.277 |
| Chernobyl S01E01 | HolyWhisper | 82.1% | 443/521 | 0/0 | 66% | 10 | 0 | 0.115 |
| Chernobyl S01E01 | subgen turbo | 83.7% | 453/521 | 0/0 | 42% | 52 | 10 | 0.173 |
| Chernobyl S01E01 | subgen large-v3 | 82.6% | 449/521 | 0/0 | 51% | 30 | 8 | 0.236 |
| The Office (US) S01E01 | HolyWhisper | 86.9% | 488/518 | 0/0 | 66% | 1 | 0 | 0.161 |
| The Office (US) S01E01 | subgen turbo | 87.5% | 487/518 | 0/0 | 38% | 1 | 6 | 0.202 |
| The Office (US) S01E01 | subgen large-v3 | 88.0% | 483/518 | 0/0 | 34% | 3 | 2 | 0.356 |

### CPU

| title | | words right | spoken lines kept | sung lines kept | starts within 0.2 s | spoken-style lines over silence | sung lines over silence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Secret Invasion S01E05 | HolyWhisper | 89.1% | 345/371 | 0/0 | 38% | 0 | 0 |
| Secret Invasion S01E05 | subgen turbo | 90.6% | 347/371 | 0/0 | 35% | 41 | 4 |
| Secret Invasion S01E05 | subgen large-v3 | 92.2% | 349/371 | 0/0 | 41% | 20 | 3 |
| Derry Girls S01E01 | HolyWhisper | 84.5% | 432/455 | 0/12 | 64% | 0 | 0 |
| Derry Girls S01E01 | subgen turbo | 87.8% | 439/455 | 4/12 | 54% | 0 | 1 |
| Derry Girls S01E01 | subgen large-v3 | 87.3% | 442/455 | 5/12 | 56% | 1 | 2 |
| Kim's Convenience S01E01 | HolyWhisper | 85.3% | 463/474 | 0/0 | 45% | 0 | 0 |
| Kim's Convenience S01E01 | subgen turbo | 85.0% | 454/474 | 0/0 | 35% | 4 | 4 |
| Kim's Convenience S01E01 | subgen large-v3 | 85.9% | 457/474 | 0/0 | 40% | 1 | 6 |
| Ted Lasso S01E01 | HolyWhisper | 84.5% | 530/582 | 1/1 | 59% | 0 | 2 |
| Ted Lasso S01E01 | subgen turbo | 85.9% | 537/582 | 1/1 | 55% | 2 | 10 |
| Ted Lasso S01E01 | subgen large-v3 | 83.5% | 535/582 | 1/1 | 49% | 2 | 13 |
| The Office (US) S01E01 | HolyWhisper | 86.3% | 476/518 | 0/0 | 53% | 0 | 1 |
| The Office (US) S01E01 | subgen turbo | 89.0% | 491/518 | 0/0 | 34% | 1 | 6 |
| The Office (US) S01E01 | subgen large-v3 | 88.4% | 491/518 | 0/0 | 43% | 6 | 1 |

## The Whisper Subtitles plugin's sync test

The README's section "With the Whisper Subtitles plugin" has the table. This is the rest.

- **What ran.** whisper-subtitles 7a55e6d, four commits before its 2.0.0 tag. The release adds no change to sync or to the written subtitles.
- **Partly fixed subtitles.** In the earlier 1.7 runs, three subtitles with two jumps (Edge of Tomorrow, Whiplash and an X-Files episode) were only partly fixed and ended up worse. 2.0 refuses a sync like that. Replaying those runs' HolyWhisper answers through 2.0 left all three alone and changed nothing else. They didn't come up in the 2.0 run under either version, so the evidence for that change is the replay.
- **Differences from the 1.7 numbers.** Whisper's answers vary a little from run to run, and that accounts for most of the other differences.
- **Japanese and Korean.** Three titles were scored separately and aren't in the table. None of them was made worse.
