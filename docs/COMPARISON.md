# How HolyWhisper compares with subgen

These are the numbers behind the README's "How it compares", with the method. All of it is measured, and each table says which versions ran, on what and when. The last section is about something else, the HolySubtitles plugin's sync test.

## In short

- **HolyWhisper is faster.** On the A380 it took 47 minutes for ten titles, and subgen took 80 with turbo and 116 with large-v3. On four processor cores it took 13 minutes for five episodes, and subgen took 37 with medium, 35 with turbo and 68 with large-v3.
- **Its timing is closer.** More of its lines start within 0.2 seconds of the human line, and fewer come up early or where nobody speaks. Against subgen's medium on the processor the made-up lines are too few to tell them apart (1 and 3).
- **subgen gets more words right and keeps more lines**, with every model on both. The lead in words right is about 1 point on the A380 and 1.3 to 2.5 points on the processor.
- **If you change nothing on a processor**, subgen runs medium. That takes 2.8 times as long as HolyWhisper, gets 1.3 points more words right, and writes far fewer lines in lowercase (11 against 81).
- **HolyWhisper was tuned on these same titles, and subgen wasn't.** Its settings were picked from runs on them. So read its numbers as a good case, not as a promise for every film.

## What ran

| | HolyWhisper 2.1.0 | subgen 2026.12.7 | subgen 2026.12.19 |
| --- | --- | --- | --- |
| Hardware | Arc A380 and processor | Arc A380 | processor |
| Image | `2.1.0-intel` and `2.1.0-cpu` | `vulkan` | `2026.12.19-cpu` |
| Model files | large-v3-turbo, 16-bit on the A380 and 8-bit on the processor | `large-v3-turbo-q5_0` and `large-v3` | `medium-q8_0`, `large-v3-turbo-q8_0` and `large-v3` |
| Settings | its defaults | the model set as above, else its defaults, one job at a time | the same |
| Measured | A380 2026-12-22, processor 2026-12-24 | 2026-12-10 and 13 | 2026-12-24 and 25 |

- **HolyWhisper on the A380** runs INTEL-WHISPER with vocal isolation and word timings on. On the processor it runs FASTER-WHISPER, with isolation off.
- **subgen** runs whisper.cpp in both images. Its own default model is medium (`medium-q8_0` in the processor's image), and we set the others.
  - **On the A380** turbo is `large-v3-turbo-q5_0`, the compressed file its example Compose file and its benchmarks use. `large-v3` is the one its README calls most accurate. Its default, medium, wasn't run there.
  - **On the processor** turbo is `large-v3-turbo-q8_0`, because its README advises a q8_0 model there, as the faster one. There's no q8_0 file of large-v3, so that one ran in full.
  - **The older processor times on this page** were with `large-v3-turbo-q5_0`.
- **subgen changed two things after 2026.12.7** that would touch the A380's numbers. It keeps the model loaded between jobs (2026.12.14), which saves a few seconds a title, and it no longer writes lines that end before they start (2026.12.9). The A380 wasn't measured again.
- **The requests** were the same for both, shaped like Bazarr's. The audio goes in as raw 16 kHz mono with the language given, and an SRT comes back.
- **The hardware** was one Arc A380 (6 GB) in a server with no other jobs on the card, and four cores of a virtual machine on a Ryzen 7 9700X. Each program got the same four cores and used four threads by its own default.
- **A mistake on this page until December 2026.** It said both programs had four cores on the processor. subgen had six in those runs and HolyWhisper four, so subgen's times of 33 and 56 minutes were too good. They're replaced by new runs with four cores for both.

## What the numbers mean

Every subtitle is compared with the one people made for that title. Capital letters, punctuation and sound descriptions like `[door slams]` don't count.

Only dialogue is scored in the main tables. Older versions of this page mixed in song lyrics. That punished a program for writing lyrics the human subtitle leaves out, and songs now have [their own table](#songs).

- **Words right** is 100% minus the word errors, which are wrong, missed and extra words. People shorten speech when they write subtitles, so no program gets near 100%.
- **Spoken lines kept** counts the human lines with at least half of their words on screen within a second of the right time.
- **Made-up lines** are lines on screen where nobody speaks, with words nobody says. A line counts only if the human subtitle has nothing within a second, a second speech model ([Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)) heard nothing there either, no song is playing, and its words aren't spoken within 30 seconds.
- **Early lines** are real spoken lines whose words appear more than 5 seconds before the human line.
- **Starts within 0.2 s** looks at the lines that begin with the same word as a human line within 3 seconds, and gives the share that start within 0.2 seconds of it.
- **Lowercase lines** are lines in a run of three or more with no capital letter and no punctuation. They read as one long stream.

## Arc A380, ten titles

| | HolyWhisper 2.1.0 | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Time for all ten | 47.2 min | 79.7 min | 116.0 min |
| Words right | 84.8% | 85.9% | 86.0% |
| Spoken lines kept, of 6134 | 5602 (91.3%) | 5628 (91.8%) | 5632 (91.8%) |
| Made-up lines | 26 | 88 | 64 |
| Early lines | 4 | 84 | 48 |
| Starts within 0.2 s | 54.2% | 41.3% | 44.6% |
| Lowercase lines | 0 | 268 | 214 |

On one build, a title's time differed by up to about a fifth between runs. The gap to subgen is larger than that.

What the numbers are made of

| | HolyWhisper 2.1.0 | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Wrong words, of 38,361 | 2512 | 2420 | 2347 |
| Missed words | 1927 | 1622 | 1599 |
| Extra words | 1396 | 1362 | 1428 |
| Places with made-up lines | 11 | 54 | 39 |
| Words in the made-up lines | 112 | 105 | 136 |
| Made-up lines on screen for | 38 s | 364 s | 212 s |
| Starts within 0.5 s | 85.1% | 72.3% | 74.1% |

subgen's lead in words right comes mostly from missing fewer words.

The two programs fail in different ways over silence. subgen often shows one word at a time and holds it for four or five seconds, such as "right" and then "back". HolyWhisper's made-up lines are short sentences, bunched in a few scenes. So subgen has more made-up lines and they stay up longer, but both make up about the same number of words.

## Processor, five episodes

| | HolyWhisper 2.1.0 | subgen, medium (its default) | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- | --- |
| Time for all five | 13.4 min | 37.1 min | 34.8 min | 67.9 min |
| Words right | 86.6% | 87.9% | 89.1% | 88.7% |
| Spoken lines kept, of 2398 | 2249 (93.8%) | 2284 (95.2%) | 2276 (94.9%) | 2273 (94.8%) |
| Made-up lines | 1 | 3 | 28 | 22 |
| Early lines | 4 | 12 | 19 | 22 |
| Starts within 0.2 s | 57.9% | 46.9% | 43.4% | 46.1% |
| Lowercase lines | 81 | 11 | 70 | 97 |

HolyWhisper ran twice, and its second run took 13.5 minutes. subgen ran each model once. Its turbo did Kim's Convenience a second time, in 338 seconds against 346.

What the numbers are made of

| | HolyWhisper 2.1.0 | subgen, medium | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- | --- |
| Wrong words, of 15,231 | 887 | 883 | 805 | 770 |
| Missed words | 771 | 481 | 444 | 506 |
| Extra words | 382 | 478 | 411 | 445 |
| Places with made-up lines | 1 | 2 | 14 | 11 |
| Words in the made-up lines | 1 | 3 | 30 | 38 |
| Made-up lines on screen for | 1 s | 6 s | 119 s | 84 s |
| Starts within 0.5 s | 89.3% | 76.7% | 76.8% | 78.8% |

HolyWhisper misses 1.5 to 1.7 times as many words as subgen here, and that explains most of subgen's lead in words right. Its 81 lowercase lines are in two episodes, 50 in Ted Lasso and 31 in Secret Invasion.

## NVIDIA

<!-- NVIDIA table goes here. Same rows as the A380 table. Name the versions, card, settings and dates. -->

Not measured yet. A test round on an RTX 5080 will fill this in.

## Songs

These are the ten titles on the A380. The processor's five episodes have only three lines sung in a scene, too few to compare.

| | HolyWhisper 2.1.0 | subgen, turbo | subgen, large-v3 |
| --- | --- | --- | --- |
| Lines sung in the scene that were kept, of 180 | 126 (70%) | 104 (58%) | 113 (63%) |
| Of those, marked with ♪ | 113 of 126 | 0 of 104 | 93 of 113 |
| Spoken lines wrongly marked with ♪ | 36 | 0 | 48 |
| Lyric lines without ♪ | 39 of 345 | 265 of 265 | 150 of 278 |
| Lyric lines written for background music | 210 | 170 | 188 |

- **Sung in the scene** is music the characters can hear, such as someone singing or a radio in the room.
- **Background music** is a song only the audience hears. Some people want those lyrics and some don't, so that row is a count, not a score.
- subgen's turbo model wrote no ♪ at all, so it also never puts one on a spoken line.

The song stretches come from HolyWhisper's sound tagger, the ♪ marks in the human subtitles and HolyWhisper's own ♪ lines. Each stretch was then checked against the subtitles, one by one. In these ten titles no stretch rests on HolyWhisper's own ♪ lines alone. For a few stretches it isn't clear whether the characters can hear the song.

## A known limit

HolyWhisper's speech detector can drop real dialogue. Two films show it, measured with 2.1.0 on the Arc A380 on 2026-12-22.

- **Long quiet stretches.** On a Spanish film (Apocalypse Z) HolyWhisper kept 514 of the 856 spoken lines (60%). Most of the rest were quiet stretches where the detector heard silence.
- **Loud scenes.** In 10 Cloverfield Lane, HolyWhisper kept 5 of the 30 lines of a shouted argument, and 743 of 821 in the whole film. In a test build of 2.0.1, `SUNG_LINES_RECOVER_SPEECH=0.3` brought that to 21 by decoding the stretches the sound tagger hears as speech. It's off by default, because on an Intel GPU it also puts more made-up text over silence and starts some lines over 5 s early. A narrower version was tried on three new films and didn't hold up on one of them ([#136](https://github.com/mandopatriot/HolyWhisper/issues/136)).

## Is it fair?

The scoring was checked for rules that favour one side, and the lines behind the numbers were read for both programs.

- **One rule was unfair to subgen and is fixed.** Real lines shown at the wrong time used to count as made up. They were about half of subgen's count. For example, "assemble", "the" and "operatives" appeared one by one, 8 to 15 seconds before the line was spoken. They now count as early lines.
- **Some of the made-up lines may be real background talk** that nobody captioned. Going by the sound tagger, 9 of HolyWhisper's 26 are over sounds as speech-like as normal dialogue, against 3 of subgen turbo's 88 and 4 of large-v3's 64. They still count as made up.
- **The second speech model ran inside HolyWhisper**, behind its speech detector. Quiet speech the detector misses could be missing there too, which would count against subgen. The check above found little sign of that.
- **HolyWhisper writes shorter lines** (5894, against 4862 and 4827). One made-up sentence can count as several lines for HolyWhisper, and one made-up phrase shown word by word can count as several for subgen. The "places" row evens that out.
- **0.2 seconds is strict.** At 0.5 seconds the order is the same.
- **On the A380 each title ran once.** On the processor HolyWhisper's two runs gave the same subtitles, and so did subgen's repeat of Kim's Convenience.

## The titles

Ten TV episodes and films, 6.85 hours of audio, chosen to be hard in different ways. The processor's comparison uses five of them, 2.27 hours (Secret Invasion, Derry Girls, Kim's Convenience, Ted Lasso and The Office).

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

Whose Line's captions trail the speech, and Bubble Guppies' captions roll up line by line. Their timing numbers mean less than the others'.

## Per title

### Arc A380

| title | | words right | spoken lines kept | made-up lines | early lines | within 0.2 s | lowercase lines | × real time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Secret Invasion S01E05 | HolyWhisper 2.1.0 | 91.2% | 351/371 | 0 | 0 | 63% | 0 | 0.128 |
| Secret Invasion S01E05 | subgen turbo | 91.2% | 344/371 | 20 | 19 | 40% | 32 | 0.169 |
| Secret Invasion S01E05 | subgen large-v3 | 91.4% | 344/371 | 9 | 7 | 47% | 25 | 0.238 |
| Cars (2006) | HolyWhisper 2.1.0 | 78.7% | 1294/1509 | 3 | 2 | 56% | 0 | 0.115 |
| Cars (2006) | subgen turbo | 80.6% | 1318/1509 | 18 | 26 | 50% | 80 | 0.202 |
| Cars (2006) | subgen large-v3 | 81.0% | 1326/1509 | 17 | 14 | 53% | 58 | 0.278 |
| Derry Girls S01E01 | HolyWhisper 2.1.0 | 86.4% | 441/455 | 2 | 0 | 63% | 0 | 0.132 |
| Derry Girls S01E01 | subgen turbo | 89.3% | 447/455 | 0 | 1 | 47% | 7 | 0.206 |
| Derry Girls S01E01 | subgen large-v3 | 89.3% | 444/455 | 2 | 2 | 54% | 15 | 0.322 |
| Whose Line Is It Anyway? (US) S01E01 | HolyWhisper 2.1.0 | 85.2% | 297/332 | 1 | 1 | 4% | 0 | 0.105 |
| Whose Line Is It Anyway? (US) S01E01 | subgen turbo | 84.0% | 295/332 | 3 | 5 | 13% | 35 | 0.200 |
| Whose Line Is It Anyway? (US) S01E01 | subgen large-v3 | 85.0% | 303/332 | 5 | 2 | 13% | 0 | 0.292 |
| Bubble Guppies S01E01 | HolyWhisper 2.1.0 | 83.7% | 440/504 | 0 | 0 | 43% | 0 | 0.110 |
| Bubble Guppies S01E01 | subgen turbo | 87.1% | 452/504 | 0 | 1 | 32% | 0 | 0.191 |
| Bubble Guppies S01E01 | subgen large-v3 | 84.1% | 452/504 | 0 | 0 | 41% | 0 | 0.303 |
| Kim's Convenience S01E01 | HolyWhisper 2.1.0 | 86.6% | 463/474 | 0 | 0 | 34% | 0 | 0.134 |
| Kim's Convenience S01E01 | subgen turbo | 84.4% | 455/474 | 4 | 5 | 29% | 18 | 0.206 |
| Kim's Convenience S01E01 | subgen large-v3 | 87.0% | 461/474 | 3 | 1 | 36% | 9 | 0.318 |
| Ted Lasso S01E01 | HolyWhisper 2.1.0 | 86.5% | 539/583 | 0 | 1 | 69% | 0 | 0.127 |
| Ted Lasso S01E01 | subgen turbo | 87.5% | 540/583 | 2 | 1 | 52% | 33 | 0.201 |
| Ted Lasso S01E01 | subgen large-v3 | 86.2% | 527/583 | 1 | 3 | 54% | 8 | 0.312 |
| Reacher S01E01 | HolyWhisper 2.1.0 | 91.1% | 848/870 | 9 | 0 | 50% | 0 | 0.112 |
| Reacher S01E01 | subgen turbo | 91.9% | 838/870 | 0 | 8 | 40% | 28 | 0.199 |
| Reacher S01E01 | subgen large-v3 | 92.1% | 843/870 | 0 | 2 | 39% | 57 | 0.277 |
| Chernobyl S01E01 | HolyWhisper 2.1.0 | 82.1% | 443/521 | 10 | 0 | 68% | 0 | 0.086 |
| Chernobyl S01E01 | subgen turbo | 83.9% | 453/521 | 36 | 16 | 42% | 24 | 0.173 |
| Chernobyl S01E01 | subgen large-v3 | 82.6% | 449/521 | 24 | 14 | 51% | 13 | 0.236 |
| The Office (US) S01E01 | HolyWhisper 2.1.0 | 87.2% | 486/515 | 1 | 0 | 67% | 0 | 0.135 |
| The Office (US) S01E01 | subgen turbo | 87.9% | 486/515 | 5 | 2 | 38% | 11 | 0.202 |
| The Office (US) S01E01 | subgen large-v3 | 88.6% | 483/515 | 3 | 3 | 34% | 29 | 0.356 |

### Processor

| title | | words right | spoken lines kept | made-up lines | early lines | within 0.2 s | lowercase lines | × real time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Secret Invasion S01E05 | HolyWhisper 2.1.0 | 89.1% | 345/371 | 0 | 2 | 58% | 31 | 0.059 |
| Secret Invasion S01E05 | subgen medium | 91.0% | 352/371 | 2 | 5 | 42% | 11 | 0.197 |
| Secret Invasion S01E05 | subgen turbo | 91.2% | 342/371 | 17 | 12 | 38% | 5 | 0.235 |
| Secret Invasion S01E05 | subgen large-v3 | 92.3% | 349/371 | 12 | 10 | 41% | 24 | 0.370 |
| Derry Girls S01E01 | HolyWhisper 2.1.0 | 86.2% | 432/455 | 0 | 0 | 66% | 0 | 0.121 |
| Derry Girls S01E01 | subgen medium | 85.7% | 436/455 | 0 | 1 | 54% | 0 | 0.300 |
| Derry Girls S01E01 | subgen turbo | 88.8% | 442/455 | 1 | 1 | 50% | 17 | 0.267 |
| Derry Girls S01E01 | subgen large-v3 | 88.5% | 442/455 | 1 | 2 | 56% | 22 | 0.563 |
| Kim's Convenience S01E01 | HolyWhisper 2.1.0 | 85.3% | 464/474 | 0 | 1 | 43% | 0 | 0.113 |
| Kim's Convenience S01E01 | subgen medium | 85.5% | 458/474 | 0 | 6 | 39% | 0 | 0.294 |
| Kim's Convenience S01E01 | subgen turbo | 85.9% | 459/474 | 3 | 3 | 31% | 14 | 0.263 |
| Kim's Convenience S01E01 | subgen large-v3 | 85.9% | 457/474 | 3 | 1 | 39% | 9 | 0.526 |
| Ted Lasso S01E01 | HolyWhisper 2.1.0 | 86.0% | 532/583 | 0 | 1 | 62% | 50 | 0.106 |
| Ted Lasso S01E01 | subgen medium | 87.6% | 542/583 | 1 | 0 | 52% | 0 | 0.304 |
| Ted Lasso S01E01 | subgen turbo | 89.1% | 542/583 | 2 | 2 | 50% | 23 | 0.263 |
| Ted Lasso S01E01 | subgen large-v3 | 88.6% | 536/583 | 2 | 5 | 49% | 11 | 0.543 |
| The Office (US) S01E01 | HolyWhisper 2.1.0 | 86.9% | 476/515 | 1 | 0 | 60% | 0 | 0.113 |
| The Office (US) S01E01 | subgen medium | 90.2% | 496/515 | 0 | 0 | 45% | 0 | 0.301 |
| The Office (US) S01E01 | subgen turbo | 90.5% | 491/515 | 5 | 1 | 46% | 11 | 0.261 |
| The Office (US) S01E01 | subgen large-v3 | 88.5% | 489/515 | 4 | 4 | 43% | 31 | 0.552 |

## The HolySubtitles plugin's sync test

The README's section "With the HolySubtitles plugin" has the table. This is the rest.

- **What ran.** The plugin's version 2.1.4 for both columns. HolyWhisper's answers are from its 2.1.0 with turbo on an Intel Arc A380, some from the 2.0.1 candidate. subgen's are from its processor image 2026.12.19 with its own settings, except for the model, which was set to large-v3-turbo.
- **The damage.** Each subtitle was moved 2.5 s later, 1.2 s earlier and 0.6 s later, changed from 23.976 to 25 frames a second, and cut into three parts at 40% and 72% of its lines, moved by -1.0, +3.5 and +1.5 s. It was also given to the plugin as it is.
- **Fixed.** The plugin changed the subtitle, and its middle line is within 0.3 s of the undamaged subtitle's own time. That is the same yardstick for both columns.
- **Made worse.** The plugin changed it, and the middle line ended up at least 0.05 s further off, or 2 percentage points fewer of its lines are within 0.3 s.
- **People's times aren't exact.** They often start a line a little early, so a right repair can miss the 0.3 s by that alone. That's why the README has 0.5 s in brackets.
- **Korean.** Two subtitles were scored separately and aren't in the table. Neither of them was made worse, with either server.
