# Data and credits

The code and the fitted tables (`tables.h`) are released under the MIT licence (see `LICENSE`). The tables were made with the data below, and the CMUdict notice also applies to them.

## CMU Pronouncing Dictionary

The spelling rules were fitted to CMUdict, and the 2,000 stored word pronunciations come from it. Its licence asks for this notice to be kept, including with compiled copies:

```
Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
   The contents of this file are deemed to be source code.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

This work was supported in part by funding from the Defense Advanced
Research Projects Agency, the Office of Naval Research and the National
Science Foundation of the United States of America, and by member
companies of the Carnegie Mellon Sphinx Speech Consortium. We acknowledge
the contributions of many volunteers to the expansion and improvement of
this dictionary.

THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY ``AS IS'' AND
ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY
NOR ITS EMPLOYEES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## LJ Speech Dataset

The voice tables were measured from 2,000 clips of the LJ Speech Dataset. Recordings by Linda Johnson, alignment and annotation by Keith Ito. Public domain. <https://keithito.com/LJ-Speech-Dataset/>

No recordings of the reader are included in this repository or in the program.

## Mozilla Common Voice sentences

The sentences read in `samples/clip_*.wav` and extra text used while fitting come from the Common Voice sentence collection, released under CC0. <https://github.com/common-voice/common-voice>

## wordfreq

Word frequencies from wordfreq by Robyn Speer were used to choose which irregular words were worth storing. No frequency figures are included here. wordfreq's data is available under CC BY-SA 4.0. <https://github.com/rspeer/wordfreq>

wordfreq includes the SUBTLEX word lists by Marc Brysbaert et al., which are freely available data (<http://crr.ugent.be/programs-data/subtitle-frequencies>), and data from OpenSubtitles (<http://www.opensubtitles.org/>).

## The story in `samples/story.wav`

"The Wolf in Sheep's Clothing" from *Aesop's Fables*, translated by V. S. Vernon Jones. Public domain in the United States. Elsewhere, check your local rules.

## Wikipedia Homograph Data

The rules for words with two pronunciations were written with the help of Google's Wikipedia Homograph Data (Apache License 2.0). None of it is included here. <https://github.com/google-research-datasets/WikipediaHomographData>
