# tiny-c-tts

A 181 KB program that reads English text aloud. It is plain C, works offline, and has no neural network inside.

**Listen:** [a 30-second story](samples/story.wav) · [clip 1](samples/clip_1.wav) · [2](samples/clip_2.wav) · [3](samples/clip_3.wav) · [4](samples/clip_4.wav) · [5](samples/clip_5.wav)

## Try it

You need a C compiler and nothing else.

```sh
make
./tts -o hello.wav "Hello there. It costs \$3.50."
```

Without `make`: `cc -O3 -std=c99 tts.c -lm -o tts`. Don't add `-ffast-math`, because it breaks the voice data.

| Option | What it does |
|---|---|
| `-o file.wav` | where to save the sound (`-` sends it to standard output) |
| `-p` | print the sounds of each word instead of making audio |
| `-v a`, `b`, `c`, `old` | voice finish; `c` is the standard one |

With no text given, it reads from standard input. `make check` runs a quick test.

## How it works

1. **It works out how each word sounds.** Numbers, dates and prices are written out as words first. Then spelling rules (27 decision trees) turn letters into sounds, with 2,000 irregular words stored separately.
2. **It picks how long and how high to say each sound.** Small tables start from an average for that sound and add a correction for each fact about it, such as its neighbours, the stress, and its place in the sentence.
3. **It draws the sound wave with math.** It starts from a plain buzz, like the one your throat makes, or a hiss for sounds like "s", and filters it into each speech sound, as your mouth does. All 24,000 points per second are calculated. No recordings are stored or played back.

The numbers in the tables were measured from 2,000 clips (3.6 hours) of a real reader and fitted with classical statistics. They take up about 73 KB of the program.

**Same spelling, different sound.** In "I live here" and "live music", or "record a song" and "a new record", the program looks at the neighbouring words to decide.

**Fast and light.** It reads a 28-second story in 0.27 seconds on one core of a 2.8 GHz Intel Xeon server, about 100 times faster than real time. It needs about 10 MB of memory, even for long texts.

## Good to know

- One voice, English only.
- Unusual names and rare words can come out wrong. `./tts -p "your text"` shows how each word will be said.
- Tested on Linux, on x86-64 and on ARM64 in an emulator.

## What's here

| Path | Contents |
|---|---|
| `tts.c`, `tables.h` | the whole program |
| `Makefile` | builds it |
| `samples/` | sound clips made by the program |

## Credits and licence

The code and fitted tables are under the [MIT licence](LICENSE).

The voice was measured from the public-domain [LJ Speech Dataset](https://keithito.com/LJ-Speech-Dataset/), read by Linda Johnson. Please don't use it to pretend to be them. The pronunciation data comes from [CMUdict](https://github.com/cmusphinx/cmudict). If you share the program, including a compiled copy, keep the notices in [THIRD_PARTY.md](THIRD_PARTY.md).
