CC ?= cc
CFLAGS ?= -O3 -std=c99 -fno-math-errno -fno-trapping-math

tts: tts.c tables.h
	$(CC) $(CFLAGS) tts.c -lm -o $@

check: tts
	./tts -p "I live for live music." | grep -q "L IH1 V | F AO1 R | L AY1 V"
	./tts -o check.wav "Hello there."
	test -s check.wav
	@echo "all good"

clean:
	rm -f tts check.wav

.PHONY: check clean
