/* tts.c - English text to speech in plain C99. No neural net, no recordings, no data files: only the C library and libm.
 *
 *   cc -O3 -std=c99 tts.c -lm -o tts
 *   ./tts -o hello.wav "Hello there."          (-v a|b|c|old picks the voice finish, normally c; -p prints phonemes, text can come on stdin)
 *
 * Pipeline: text -> plain words -> phonemes -> context features -> additive statistical tables -> pitch, durations, spectral
 * envelope -> pitch pulses + shaped noise. All arithmetic is double precision.
 * The table decoder relies on ordinary IEEE double arithmetic: do not build with -ffast-math.
 *
 * MIT licence (see LICENSE). The pronunciation tables are derived from CMUdict; its notice is in THIRD_PARTY.md. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tables.h"
#ifdef __FAST_MATH__
#error "build without -ffast-math: the tables would decode wrongly"
#endif

#define PI 3.14159265358979323846
enum { SR = 24000, HOP = SR / 200, NK = 9, NL = 24, ND = NL + 2, NB = 7, PULSE = 1024, PRE = 128, NOISE = 4 * HOP };
/* text and set-up code: no speed needed, so ask for small machine code */
#if defined __clang__
#define SMALL __attribute__((minsize))
#elif defined __GNUC__
#define SMALL __attribute__((optimize("Os")))
#else
#define SMALL
#endif
static const double SR0 = 22050;                                     /* analysis rate of the tables */

static int imin(int a, int b) { return a < b ? a : b; }
static int imax(int a, int b) { return a > b ? a : b; }
static double clip(double x, double a, double b) { return x < a ? a : x > b ? b : x; }
static void *alloc(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size);
    if (!p) { fprintf(stderr, "tts: out of memory\n"); exit(1); }
    return p;
}
static void *grow(void *p, size_t bytes) {
    p = realloc(p, bytes);
    if (!p) { fprintf(stderr, "tts: out of memory\n"); exit(1); }
    return p;
}

/* ---------------------------------------------------------------- voice finishes (decoder settings) */
typedef struct {
    double disp, period, ramp;     /* phase ripple: depth (rad), period (Hz), fades in up to (Hz) */
    double sharp0, sharp1;         /* formant contrast at 0 Hz, extra above 2 kHz */
    double opening;                /* secondary pulse at glottal opening */
    double attack;                 /* sharpening of the loudness contour */
    double breath[NB];             /* noise share per band, relative to the tables */
} Voice;
static const Voice VOICES[] = {
    { 0.0, 1, 0,       .4, .4, 0,   0,  { 1, 4, 4, 1.5, 1.2, 1.2, 1.2 } },   /* a: clean */
    { 1.5, 3000, 0,    .4, .4, 0,   0,  { 1, 4, 4, 1.5, 1.2, 1.2, 1.2 } },   /* b: softer pulse */
    { 0.0, 1, 0,       .4, .4, 0,   .3, { 1, 4, 4, 1.5, 1.2, 1.2, 1.2 } },   /* c: crisper (standard) */
    { 1.5, 1130, 2000, .4, 1., .15, 0,  { 1, 1, 1, 1, 1, 1, 1 } },           /* old: the first voice, with a slight echo */
};

/* ---------------------------------------------------------------- phones */
enum { SIL = 0, W_ = 23, HH = 14, NPH = 40, NUNIT = 48 };
static const char NAME[NPH][4] = { "SIL", "P", "T", "K", "CH", "B", "D", "G", "JH", "F", "TH", "S", "SH", "HH", "V", "DH", "Z", "ZH", "M", "N",
    "NG", "L", "R", "W", "Y", "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW" };
/* manner, place, height_on, back_on, height_off, back_off */
static const char PHONE[] = "000000" "110000" "130000" "150000" "140000" "210000" "230000" "250000" "240000" "310000" "320000" "330000" "340000"
    "360000" "410000" "420000" "430000" "440000" "510000" "530000" "550000" "630000" "640000" "610033" "640131" "701212" "701111" "702222"
    "701313" "701233" "701231" "702121" "702222" "702131" "703131" "703131" "702333" "702331" "703333" "703333";
static int pa(int p, int k) { return PHONE[p * 6 + k] - '0'; }
static int unit_phone(int u) { return u < 17 ? (u + 1) / 2 : u - 8; } /* stops are split: closure 2p-1, release 2p */
static int is_closure(int u) { return u < 17 && u % 2 == 1; }
static int is_release(int u) { return u > 0 && u < 17 && u % 2 == 0; }
static int phone_id(const char *s, int n) {
    for (int i = 0; i < NPH; i++) if ((int)strlen(NAME[i]) == n && !memcmp(NAME[i], s, (size_t)n)) return i;
    return -1;
}
/* phoneme codes: phone + 64 * stress, or a negative character for ' ' , . ? ! */
typedef struct { int *v; int n, cap; } Codes;
static void push(Codes *c, int x) {
    if (c->n == c->cap) { c->cap = c->cap * 2 + 64; c->v = grow(c->v, (size_t)c->cap * sizeof *c->v); }
    c->v[c->n++] = x;
}
static void push_phones(Codes *c, const char *s, int n) {             /* "AH0 L" -> codes */
    for (int i = 0; i < n;) {
        int j = i, st = 0;
        while (j < n && s[j] != ' ') j++;
        int e = j;
        if (e > i && s[e - 1] >= '0' && s[e - 1] <= '2') st = s[--e] - '0';
        if (e > i) push(c, phone_id(s + i, e - i) + 64 * st);
        i = j + 1;
    }
}

/* ---------------------------------------------------------------- fast maths: no branches, so compilers can run several at once; errors below 1e-12 */
#define MAGIC 6755399441055744.                                       /* adding it leaves the nearest integer in the low bits */
static inline uint64_t to_bits(double x) { uint64_t u; memcpy(&u, &x, sizeof u); return u; }
static inline double of_bits(uint64_t u) { double x; memcpy(&x, &u, sizeof x); return x; }
static inline double fexp(double x) {
    double t = x * 1.4426950408889634 + MAGIC, n = t - MAGIC, r = x - n * 6.93147180369123816490e-01 - n * 1.90821492927058770002e-10;
    double p = 1 + r * (1 + r * (.4999999999907904 + r * (.1666666689119451 + r * (.041666667190101925 + r * (.00833326606892664 + r * (.0013888781839957304 + r * (.00019915882830782875 + r * 2.4892743079715437e-05)))))));
    return of_bits(to_bits(p) + (to_bits(t) << 52));
}
static inline double flog(double x) {                                 /* x > 0 */
    uint64_t u = to_bits(x) + (0x3FF0000000000000u - 0x3FE6A09E667F3BCDu); double e = of_bits((u >> 52) | 0x4330000000000000u) - 4503599627371519.;
    double m = of_bits((u & 0xFFFFFFFFFFFFFu) + 0x3FE6A09E667F3BCDu), s = (m - 1) / (m + 1), z = s * s;
    return e * .6931471805599453 + s * (2 + z * (.6666666667970788 + z * (.39999994855746335 + z * (.28572169654647595 + z * (.22174111066683128 + z * .19610016175987957)))));
}
static inline double fatan2(double y, double x) {
    double a = fabs(x), b = fabs(y), hi = a > b ? a : b, lo = a > b ? b : a, far = lo > hi * .4142135623730951 ? 1 : 0;
    double z = (lo - far * hi) / (hi + far * lo + 1e-300), s = z * z;
    double r = far * .7853981633974483 + z * (1 + s * (-.3333333327977422 + s * (.1999999331818447 + s * (-.14285395767705641 + s * (.11103609757362565 + s * (-.08993855019527909 + s * (.06979699862263804 - s * .03774646603716871)))))));
    r = b > a ? 1.5707963267948966 - r : r; r = x < 0 ? 3.141592653589793 - r : r; return y < 0 ? -r : r;
}
static inline void fsincos(double x, double *s, double *c) {
    double t = x * .6366197723675814 + MAGIC, n = t - MAGIC, r = x - n * 1.57079632673412561417e+00 - n * 6.07710050650619224932e-11, z = r * r;
    double S = r + r * z * (-.16666666666616242 + z * (.008333333323806926 + z * (-.0001984126326111632 + z * (2.7555264258662904e-06 - z * 2.4756022043008575e-08))));
    double K = 1 + z * (-.49999999999351297 + z * (.041666666543900804 + z * (-.0013888880391563839 + z * (2.4798928074233402e-05 - z * 2.717337098200444e-07))));
    uint64_t q = to_bits(t), a = to_bits(S), b = to_bits(K), d = (a ^ b) & (0 - (q & 1));
    *s = of_bits(a ^ d ^ (q & 2) << 62); *c = of_bits(b ^ d ^ ((q + 1) & 2) << 62);
}

/* ---------------------------------------------------------------- adaptive binary range decoder */
typedef struct { const unsigned char *b; size_t n, pos; uint32_t code, rng; } Coder;
typedef struct { double p; int n; } Prob;
/* forces rounding to double here: without it, compilers for chips with fused multiply-add would read different tables */
static double exact(double x) { volatile double v = x; return v; }
static int byte_at(Coder *c) { return c->pos < c->n ? c->b[c->pos++] : 0; }
static Coder coder(size_t off, size_t n) {
    Coder c = { VOICE + off, n, 1, 0, 0xFFFFFFFFu };
    for (int i = 0; i < 4; i++) c.code = c.code << 8 | (uint32_t)byte_at(&c);
    return c;
}
static void shift(Coder *c) { while (c->rng < 1u << 24) { c->rng <<= 8; c->code = c->code << 8 | (uint32_t)byte_at(c); } }
static Prob *probs(size_t n) { Prob *p = alloc(n, sizeof *p); for (size_t i = 0; i < n; i++) p[i].p = .5; return p; }
static int bit(Coder *c, Prob *q) {
    uint32_t bd = (c->rng >> 12) * (uint32_t)exact(4096 * clip(q->p, .001, .999));
    int b = c->code >= bd;
    if (b) { c->code -= bd; c->rng -= bd; } else c->rng = bd;
    shift(c);
    q->p = q->p + (1 - b - q->p) / (imin(q->n, 250) + 1.6); q->n++;
    return b;
}
static int sym(Coder *c, Prob *p, int bits) { int j = 1; while (j < 1 << bits) j = j * 2 + bit(c, p + j); return j - (1 << bits); }
/* small integers; context = activity of the row and nearby columns. The nearest any context comes to a rounding edge is 1.6e-6, far above rounding error */
static int16_t *matrix(Coder *c, Prob *P, int R, int C) {
    int16_t *q = alloc((size_t)R * (size_t)C, sizeof *q);
    double *ca = alloc((size_t)C, sizeof *ca);
    for (int i = 0; i < C; i++) ca[i] = .3;
    for (int r = 0; r < R; r++) {
        double u = .3;
        for (int k = 0; k < C; k++) {
            double a = u + .03, b = exact(.6 * ca[k]) + exact(.2 * ca[imax(k - 1, 0)]) + exact(.2 * ca[imin(k + 1, C - 1)]) + .03;
            int i = imin(15, imax(0, (int)(.5770780163555854 * flog(a * a * a * b * b) + 10.4))) * 4 + (a < b * .25 ? 0 : a < b ? 1 : a < b * 4 ? 2 : 3), j = 0;
            while (j < 32767 && bit(c, P + i * 18 + imin(j, 17))) j++;
            int m = imin(j, 15);
            u += exact((m - u) * .1); ca[k] += exact((m - ca[k]) * .03);
            if (j) {
                c->rng >>= 1;
                if (c->code >= c->rng) { c->code -= c->rng; j = -j; }
                shift(c); q[(size_t)r * (size_t)C + (size_t)k] = (int16_t)j;
            }
        }
    }
    free(ca); return q;
}

/* ---------------------------------------------------------------- tables: sparse rows of transform coefficients */
enum { T_BASE, T_CELLS, T_RL, T_LR, T_RR, T_LL, T_WP };
typedef struct { int kc; int16_t *row, *q; double *scale; int *order; } Table;       /* row: index into q, or -1 */
typedef struct { int nk, nd, ntab; double *S[3], *B; Table t[7]; } Model;            /* S: time bases for base rows, joins, triphones */
static Model Spec, Dur, F0;
static int16_t *Bap, *Flt;
static double Smu[NK * ND], Wt[ND], Bmu[NB], Dmu, Fmu[3];

static int s8(int o) { return VOICE[o] < 128 ? VOICE[o] : VOICE[o] - 256; }
static int s16(int o) { int v = VOICE[o] | VOICE[o + 1] << 8; return v < 32768 ? v : v - 65536; }
static double *basis(int off, int n) { double *m = alloc((size_t)(n * n), sizeof *m); for (int i = 0; i < n * n; i++) m[i] = s8(off + i) * M_sB; return m; }
SMALL static void load_model(Model *m, Coder *c, Prob *P, int nk, int nd, int ntab, int def, const int off[8]) {
    int dim[3] = { nk, 2 * nk, nk };
    m->nk = nk; m->nd = nd; m->ntab = ntab; m->B = basis(off[0], nd);
    for (int i = 0; i < 3; i++) m->S[i] = basis(off[2 + 2 * i], dim[i]);
    for (int k = 0; k < ntab; k++) {
        Table *t = m->t + k; int b = k == T_BASE ? 0 : k == T_CELLS ? 1 : 2, ns = dim[b], kc = TABDEF[def + k].kc, rows = TABDEF[def + k].rows, cols = TABDEF[def + k].cols, n = 0;
        int16_t *sc = matrix(c, P, rows / cols, cols);
        t->kc = kc; t->row = alloc((size_t)rows, sizeof *t->row); t->scale = alloc((size_t)rows, sizeof *t->scale); t->order = alloc((size_t)(ns * nd), sizeof *t->order);
        for (int r = 0; r < rows; r++) { t->row[r] = -1; if (sc[r]) { t->scale[n] = ldexp(TABDEF[def + k].st, sc[r]); t->row[r] = (int16_t)n++; } }
        free(sc); t->q = matrix(c, P, n, kc);
        int at[512] = { 0 };                                          /* components by falling energy, ties in index order (counting sort) */
        for (int i = 0; i < ns * nd; i++) at[255 - s8(off[3 + 2 * b] + i / nd) - s8(off[1] + i % nd)]++;
        for (int e = 1; e < 512; e++) at[e] += at[e - 1];
        for (int i = 0; i < ns * nd; i++) t->order[at[254 - s8(off[3 + 2 * b] + i / nd) - s8(off[1] + i % nd)]++] = i;
    }
}
SMALL static void load_tables(void) {
    static const int so[8] = { O_sB, O_sB_e, O_sSb, O_sSb_e, O_sSc, O_sSc_e, O_sSt, O_sSt_e }, dof[8] = { O_dB, O_dB_e, O_dSb, O_dSb_e, O_dSc, O_dSc_e, O_dSt, O_dSt_e }, fo[8] = { O_fB, O_fB_e, O_fSb, O_fSb_e, O_fSc, O_fSc_e, O_fSt, O_fSt_e };
    Coder c = coder(O_MATS, N_MATS); Prob *P = probs(64 * 18);
    Bap = matrix(&c, P, 9 * NUNIT, NB); Flt = matrix(&c, P, 9 * NK, 9);
    load_model(&Spec, &c, P, NK, ND, 7, 0, so); load_model(&Dur, &c, P, 1, 1, 4, 7, dof); load_model(&F0, &c, P, 3, 1, 4, 11, fo);
    for (int i = 0; i < NK * ND; i++) Smu[i] = s16(O_smu + 2 * i) * M_smu;
    for (int i = 0; i < ND; i++) Wt[i] = s16(O_w + 2 * i) * M_w;
    for (int i = 0; i < NB; i++) Bmu[i] = s16(O_bmu + 2 * i) * M_bmu;
    for (int i = 0; i < 3; i++) Fmu[i] = s16(O_fmu + 2 * i) * M_fmu;
    Dmu = s16(O_dmu) * M_dmu; free(P);
}

/* ---------------------------------------------------------------- phonemes -> segments -> context features */
typedef struct { int unit, st, wd; } Seg;                             /* pauses: unit 0, st = punctuation (0 none, 1 ',' 2 '.' 3 '?') */
typedef struct {
    int unit, dq, str, Lid, Rid, LLid, RRid, wbL, wbR, wpos, wend, wlen, nvst, lvst, sylb, syla, syln, wsb, wsa, strb, stra, dsl, dsr,
        end, first, lastp, segb, sega, Lst, Rst, fw, fwL, fwR, cwb, cwa;
} Feat;
/* function words by pronunciation (reduced in natural speech) */
static const char FUNC[] = " DHAH AH AHND AEND AHV TUW TAH IHN IHZ IHT DHAET WAAZ WAHZ HHIY FAOR FER AAN WIHDH WIHTH AEZ HHIHZ BIY AET BAY HHAED DHIHS BAHT "
    "FRAHM HHAEV DHEY YUW WIHCH WER HHER SHIY AOR AEN WIY DHEHR BIHN HHAEZ WUHD WIHL HHUW HHIHM IHF MAY AAR KUHD SOW DHAEN IHTS KAEN DUW AY MIY YAOR AWER "
    "WEHN DHEHM IHNTUW ";

SMALL static Seg *segments(const Codes *c, int *count) {
    Seg *s = alloc((size_t)c->n * 2 + 2, sizeof *s); int n = 1, w = 0;
    s[0].wd = -1;
    for (int i = 0; i < c->n; i++) {
        int v = c->v[i];
        if (v == -' ') w++;
        else if (v < 0) {
            if (s[n - 1].unit) { s[n].unit = 0; s[n].st = v == -',' ? 1 : v == -'?' ? 3 : 2; s[n++].wd = -1; }
            w++;
        } else {
            int p = v & 63, st = v >> 6, split = p >= 1 && p <= 8;
            s[n].unit = split ? 2 * p - 1 : p + 8; s[n].st = st; s[n++].wd = w;
            if (split) { s[n].unit = 2 * p; s[n].st = st; s[n++].wd = w; }
        }
    }
    if (s[n - 1].unit) { s[n].unit = 0; s[n].st = 2; s[n++].wd = -1; }
    *count = n; return s;
}
typedef struct { int ph, st, wd, func, punct; } Phone;
static int outside(const Phone *b, int P, int q) { return q < 0 || q >= P || b[q].ph == SIL; }
static int fword(const Phone *b, int P, int q) { return outside(b, P, q) ? 2 : b[q].func; }
static int pid(const Phone *b, int P, int q) { return q < 0 || q >= P ? 0 : b[q].ph; }
SMALL static Feat *features(const Seg *s, int n) {
    Phone *b = alloc((size_t)n, sizeof *b); Feat *X = alloc((size_t)n, sizeof *X); int P = 0;
    for (int i = 0; i < n; i++) if (!is_release(s[i].unit)) { b[P].ph = unit_phone(s[i].unit); b[P].st = b[P].ph ? s[i].st : 0; b[P].punct = s[i].st; b[P++].wd = s[i].wd; }
    for (int i = 0, j; i < P; i = j) {                                /* which words are function words */
        char w[24] = " "; int l = 1, f = 0;
        for (j = i; j < P && b[j].wd == b[i].wd; j++) if (l < 20) l += sprintf(w + l, "%s", NAME[b[j].ph]);
        if (l < 20) { strcpy(w + l, " "); f = strstr(FUNC, w) != NULL; }
        for (int q = i; q < j; q++) b[q].func = f;
    }
    int laststop = 0;                                                 /* last inner pause: phrases ending after it are final */
    for (int i = 0; i < P - 1; i++) if (b[i].ph == SIL) laststop = i;
    for (int i = 0, p = -1; i < n; i++) {
        Feat *x = X + i;
        if (is_release(s[i].unit)) { *x = X[i - 1]; x->unit = s[i].unit; continue; }
        int a = ++p, z = p, wa = p, wz = p, al = -1, ar = -1;
        if (b[p].ph != SIL) {
            while (!outside(b, P, a - 1)) a--;
            while (!outside(b, P, z + 1)) z++;
            while (wa > a && b[wa - 1].wd == b[p].wd) wa--;
            while (wz < z && b[wz + 1].wd == b[p].wd) wz++;
        }
        x->nvst = x->lvst = 3; x->dsl = x->dsr = 9;
        for (int q = a; q <= z; q++) if (pa(b[q].ph, 0) == 7) {
            int in = q >= wa && q <= wz, acc = b[q].st == 1;
            x->syln++; x->sylb += q < p; x->syla += q > p;
            if (in) { x->wsb += q < p; x->wsa += q > p; if (q <= p) x->lvst = b[q].st; if (q >= p && x->nvst == 3) x->nvst = b[q].st; }
            if (acc && q < p) { x->strb++; al = q; }
            if (acc && q > p) { x->stra++; if (ar < 0) ar = q; }
        }
        if (al >= 0) x->dsl = 0;
        if (ar >= 0) x->dsr = 0;
        for (int q = a; q <= z; q++) if (pa(b[q].ph, 0) == 7) { x->dsl += al >= 0 && q > al && q <= p; x->dsr += ar >= 0 && q > p && q <= ar; }
        for (int q = a, w = -2; q < wa; q++) if (!fword(b, P, q) && b[q].wd != w) { x->cwb++; w = b[q].wd; }
        for (int q = wz + 1, w = -2; q <= z; q++) if (!fword(b, P, q) && b[q].wd != w) { x->cwa++; w = b[q].wd; }
        x->unit = s[i].unit; x->str = b[p].st; x->Lid = pid(b, P, p - 1); x->Rid = pid(b, P, p + 1); x->LLid = pid(b, P, p - 2); x->RRid = pid(b, P, p + 2);
        x->wbL = !outside(b, P, p - 1) && b[p - 1].wd != b[p].wd; x->wbR = !outside(b, P, p + 1) && b[p + 1].wd != b[p].wd;
        x->wpos = p - wa; x->wend = wz - p; x->wlen = wz - wa + 1; x->segb = p - a; x->sega = z - p; x->first = a <= 1;
        x->end = z + 1 < P ? b[z + 1].punct : 2; x->lastp = !(laststop > z);
        x->Lst = p ? b[p - 1].st : 0; x->Rst = p + 1 < P ? b[p + 1].st : 0; x->fw = fword(b, P, p); x->fwL = fword(b, P, wa - 1); x->fwR = fword(b, P, wz + 1);
    }
    free(b); return X;
}

/* ---------------------------------------------------------------- additive model: regressors + context cells -> knots x dimensions */
typedef struct { int i; double v; } Reg;
enum { NREG = 64 };
static int regressors(const Feat *x, int prosody, Reg *r) {
    int n = 0, u = x->unit, man = pa(unit_phone(u), 0), cl = man + (man == 7) * pa(unit_phone(u), 2); double ld = x->dq / 8. - 2.5;
    const double unit[9] = { 1, ld, ld * ld, x->str == 1, x->str == 2, x->nvst == 1, x->wbL, x->wbR, x->lvst == 1 };
    const int lin[9][2] = { { x->sylb, 12 }, { x->syla, 12 }, { x->segb, 6 }, { x->sega, 6 }, { x->dsl, 4 }, { x->dsr, 4 }, { x->wlen, 9 }, { x->wsb, 3 }, { x->wsa, 3 } };
    const int one[6] = { 432 + x->Lid, 472 + x->Rid, 512 + pa(x->LLid, 0) * 4 + pa(x->LLid, 4), 544 + pa(x->RRid, 0) * 4 + pa(x->RRid, 2), 576 + x->end * 7 + imin(x->sega, 6), 604 + x->Lst * 3 + x->Rst };
    for (int i = 0; i < 9; i++) if (unit[i] != 0) { r[n].i = u * 9 + i; r[n++].v = unit[i]; }
    for (int i = 0; i < 6; i++) { r[n].i = one[i]; r[n++].v = 1; }
    for (int i = 0; i < 9; i++) if (lin[i][0]) { double v = (float)(imin(lin[i][0], lin[i][1]) / (double)lin[i][1]); r[n].i = 613 + i; r[n++].v = v; r[n].i = 622 + i * 11 + cl; r[n++].v = v; }
    if (prosody) {
        int s = man == 7 ? x->str : x->nvst < 3 ? x->nvst : x->lvst, f = imin(x->fw, 1), e = x->end, o = 721;
        const int c[13][3] = { { s, imin(x->syla, 9), 10 }, { s, imin(x->sylb, 9), 10 }, { s, e * 4 + imin(x->stra, 3), 16 }, { s, imin(x->strb, 3) * 2 + x->first, 8 }, { s, imin(x->wsb, 3) * 4 + imin(x->wsa, 3), 16 },
            { s, f * 12 + x->fwL * 3 + x->fwR, 24 }, { s, e * 5 + imin(x->cwa, 4), 20 }, { s, imin(x->cwb, 5), 6 }, { s, imin(x->dsl, 4) * 5 + imin(x->dsr, 4), 25 }, { x->lastp, e * 8 + imin(x->sega, 7), 32 },
            { x->first, imin(x->segb, 7), 8 }, { e, imin(x->syln, 23) / 2, 12 }, { f, imin(x->wlen, 9), 10 } };
        for (int i = 0; i < 13; i++) { int k = c[i][0] * c[i][2] + c[i][1]; if (k < 4 * c[i][2]) { r[n].i = o + k; r[n++].v = 1; } o += 4 * c[i][2]; }
    }
    return n;
}
static int triclass(int p, int o) {                                   /* phone class seen from one side: manner x place, or vowel height x backness */
    static const int g[8] = { 0, 0, 0, 1, 1, 2, 3, 0 }; int m = pa(p, 0);
    return m == 7 ? 28 + pa(p, o) * 4 + pa(p, o + 1) : m == 0 ? 0 : imin(pa(p, 1), 6) * 4 - 3 + g[m];
}
static void add_row(const Table *t, int r, double w, double *C) {
    int k = t->row[r]; if (k < 0) return;
    const int16_t *q = t->q + (size_t)k * (size_t)t->kc; w *= t->scale[k];
    for (int i = 0; i < t->kc; i++) if (q[i]) C[t->order[i]] += w * q[i];
}
static void expand(const Model *m, const double *S, int ns, int k0, const double *C, double *Y) {   /* transform coefficients -> knots x dims */
    double h[ND]; int nd = m->nd;
    for (int k = 0; k < m->nk; k++) {
        memset(h, 0, sizeof h);
        for (int i = 0; i < ns; i++) for (int e = 0; e < nd; e++) h[e] += S[(k0 + k) * ns + i] * C[i * nd + e];
        for (int d = 0; d < nd; d++) { double s = 0; for (int e = 0; e < nd; e++) s += m->B[d * nd + e] * h[e]; Y[k * nd + d] += s; }
    }
}
static void predict(const Model *m, const Feat *x, int prosody, double *Y) {
    Reg r[NREG]; double C[2 * NK * ND]; int n = regressors(x, prosody, r), nk = m->nk, u = x->unit, ph = unit_phone(u), rl = is_release(u), cl = is_closure(u), w = 1560 + ph * 40;
    memset(Y, 0, (size_t)(nk * m->nd) * sizeof *Y);
    memset(C, 0, sizeof C); for (int i = 0; i < n; i++) add_row(m->t + T_BASE, r[i].i, r[i].v, C);
    expand(m, m->S[0], nk, 0, C, Y);
    memset(C, 0, sizeof C); add_row(m->t + T_CELLS, rl ? w + x->Lid : x->Lid * 40 + ph, 1, C); expand(m, m->S[1], 2 * nk, rl ? 0 : nk, C, Y);
    memset(C, 0, sizeof C); add_row(m->t + T_CELLS, cl ? w + x->Rid : ph * 40 + x->Rid, 1, C); expand(m, m->S[1], 2 * nk, cl ? nk : 0, C, Y);
    const int tri[5] = { (u * 8 + pa(x->Lid, 0)) * 44 + triclass(x->Rid, 2), (u * 8 + pa(x->Rid, 0)) * 44 + triclass(x->Lid, 4), u * 44 + triclass(x->RRid, 2), u * 44 + triclass(x->LLid, 4), u * 44 + imin(x->wpos, 3) * 4 + imin(x->wend, 3) };
    memset(C, 0, sizeof C); for (int i = T_RL; i < m->ntab; i++) add_row(m->t + i, tri[i - T_RL], 1, C);
    expand(m, m->S[2], nk, 0, C, Y);
}

/* ---------------------------------------------------------------- trajectories */
static void smooth(double *x, int n, int stride, int taps) {          /* Hann smoothing with edge padding, in place */
    int h = taps / 2; double w[17], sum = 0, *y = alloc((size_t)n, sizeof *y);
    for (int i = 0; i < taps; i++) sum += w[i] = .5 - .5 * cos(2 * PI * (i + 1) / (taps + 1));
    for (int i = 0; i < n; i++) for (int j = 0; j < taps; j++) y[i] += w[j] / sum * x[imax(0, imin(n - 1, i + j - h)) * stride];
    for (int i = 0; i < n; i++) x[i * stride] = y[i];
    free(y);
}
static void interpolate(const double *Y, int nk, int nd, int n, double *out) {   /* nk knots -> n frames */
    for (int f = 0; f < n; f++) {
        double t = n > 1 ? f * ((nk - 1.) / (n - 1)) : (nk - 1) / 2., r; int i = imin((int)t, nk - 2);
        if (f == n - 1 && n > 1) { t = nk - 1; i = nk - 2; }
        r = t - i;
        for (int d = 0; d < nd; d++) out[f * nd + d] = Y[i * nd + d] * (1 - r) + Y[(i + 1) * nd + d] * r;
    }
}
static int cmp_double(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

typedef struct { int n; double *f0, *q, *bap; char *voiced; } Track;  /* per 5 ms frame: pitch, [log energy, 24 LSF, voicing], noise share per band */
SMALL static Track make_track(const Seg *s, int n, const Voice *v) {
    Track t = { 0, NULL, NULL, NULL, NULL }; Feat *X = features(s, n); int *dur = alloc((size_t)n, sizeof *dur), *at = alloc((size_t)n + 1, sizeof *at);
    for (int i = 0; i < n; i++) {
        double y; X[i].dq = 20; predict(&Dur, X + i, 1, &y);
        dur[i] = i == n - 1 ? 16 : i == 0 ? 8 : (int)fmax(rint(exp(clip(y + Dmu + .4 * (X[i].unit == 0), -5, 6))), 2);
        X[i].dq = (int)fmin(rint(8 * log(dur[i])), 60); at[i + 1] = at[i] + dur[i];
    }
    t.n = at[n]; t.f0 = alloc((size_t)t.n, sizeof(double)); t.q = alloc((size_t)t.n * ND, sizeof(double)); t.bap = alloc((size_t)t.n * NB, sizeof(double)); t.voiced = alloc((size_t)t.n, 1);

    /* pitch: 3 knots per segment, continuous at joins, rise at the end of yes/no questions */
    double *F = alloc((size_t)n * 3, sizeof *F); int first = -1, last = 0;
    for (int i = 0; i < n; i++) { predict(&F0, X + i, 1, F + 3 * i); for (int k = 0; k < 3; k++) F[3 * i + k] = (F[3 * i + k] + Fmu[k]) * 1.6; if (s[i].unit) { if (first < 0) first = unit_phone(s[i].unit); if (s[i].st == 1) last = i; } }
    for (int i = 1; i < n; i++) F[3 * i] = F[3 * i - 1] = (F[3 * i] + F[3 * i - 1]) / 2;
    if (s[n - 1].st == 3 && first != phone_id("W", 1) && first != phone_id("HH", 2)) for (int i = 3 * last, m = 3 * (n - last); i < 3 * n; i++) F[i] = fmax(F[i], -.1) * .3 + .35 * (i - 3 * last) / (m - 1);
    for (int i = 0; i < n; i++) interpolate(F + 3 * i, 3, 1, dur[i], t.f0 + at[i]);
    smooth(t.f0, t.n, 1, 11); for (int i = 0; i < t.n; i++) t.f0[i] = 195 * exp(t.f0[i]);

    /* spectrum: 9 knots per segment, small time filter across neighbours, then frames */
    double *Y = alloc((size_t)(n + 2) * NK * ND, sizeof *Y), Z[NK * ND];
    for (int i = 0; i < n; i++) predict(&Spec, X + i, 0, Y + (size_t)(i + 1) * NK * ND);
    for (int i = 0; i < n; i++) {
        int u = X[i].unit, c = is_closure(u) ? 8 : pa(unit_phone(u), 0); const double *y = Y + (size_t)(i + 1) * NK * ND;
        for (int k = 0; k < NK; k++) for (int d = 0; d < ND; d++) { double a = y[k * ND + d]; for (int j = 0; j < 9; j++) a += y[(k + j - 4) * ND + d] * Flt[(c * NK + k) * 9 + j] * .01; Z[k * ND + d] = (a + Smu[k * ND + d]) / Wt[d]; }
        interpolate(Z, NK, ND, dur[i], t.q + (size_t)at[i] * ND);
        Reg r[NREG]; int nr = regressors(X + i, 0, r); double b[NB];
        for (int k = 0; k < NB; k++) { b[k] = Bmu[k]; for (int j = 0; j < nr; j++) if (r[j].i < 9 * NUNIT) b[k] += (float)r[j].v * Bap[r[j].i * NB + k] * .33; }
        for (int f = at[i]; f < at[i + 1]; f++) {
            double *q = t.q + (size_t)f * ND; qsort(q + 1, NL, sizeof *q, cmp_double);
            for (int d = 2; d <= NL; d++) q[d] = fmax(q[d], q[d - 1] + .012);
            if (!u) q[0] -= .6;                                       /* quieter pauses */
            t.voiced[f] = q[NL + 1] > .5; memcpy(t.bap + (size_t)f * NB, b, sizeof b);
        }
    }
    for (int k = 0; k < NB; k++) { smooth(t.bap + k, t.n, NB, 9); for (int f = 0; f < t.n; f++) t.bap[f * NB + k] = fmin(exp(fmin(t.bap[f * NB + k], 0)) * v->breath[k], 1); }
    if (v->attack > 0) {
        double *e = alloc((size_t)t.n, sizeof *e); for (int f = 0; f < t.n; f++) e[f] = t.q[(size_t)f * ND];
        smooth(e, t.n, 1, 17); for (int f = 0; f < t.n; f++) t.q[(size_t)f * ND] += v->attack * (t.q[(size_t)f * ND] - e[f]);
        free(e);
    }
    free(X); free(dur); free(at); free(F); free(Y); return t;
}

/* ---------------------------------------------------------------- Fourier transform (Stockham), sizes 4^a 2^b 3^c 5^d; real and imaginary parts in separate arrays */
typedef struct { int n; double *c, *s, *re, *im, *re2, *im2; } Fft;
static Fft fft_new(int n) {
    double *m = alloc((size_t)(6 * n), sizeof *m); Fft f = { n, m, m + n, m + 2 * n, m + 3 * n, m + 4 * n, m + 5 * n };
    for (int i = 0; i < n; i++) { f.c[i] = cos(2 * PI * i / n); f.s[i] = -sin(2 * PI * i / n); }
    return f;
}
static void stage4(int s, int m, const double *C, const double *S, const double *restrict a, const double *restrict b, double *restrict x, double *restrict y) {
    for (int p = 0; p < m; p++) {
        double c1 = C[s * p], s1 = S[s * p], c2 = C[2 * s * p], s2 = S[2 * s * p], c3 = C[3 * s * p], s3 = S[3 * s * p];
        const double *a0 = a + s * p, *b0 = b + s * p, *a1 = a0 + s * m, *b1 = b0 + s * m, *a2 = a1 + s * m, *b2 = b1 + s * m, *a3 = a2 + s * m, *b3 = b2 + s * m; double *u = x + 4 * s * p, *v = y + 4 * s * p;
        for (int q = 0; q < s; q++) {
            double ar = a0[q] + a2[q], ai = b0[q] + b2[q], br = a0[q] - a2[q], bi = b0[q] - b2[q], cr = a1[q] + a3[q], ci = b1[q] + b3[q], dr = b1[q] - b3[q], di = a3[q] - a1[q];
            double e1 = br + dr, f1 = bi + di, e2 = ar - cr, f2 = ai - ci, e3 = br - dr, f3 = bi - di;
            u[q] = ar + cr; v[q] = ai + ci; u[q + s] = e1 * c1 - f1 * s1; v[q + s] = e1 * s1 + f1 * c1;
            u[q + 2 * s] = e2 * c2 - f2 * s2; v[q + 2 * s] = e2 * s2 + f2 * c2; u[q + 3 * s] = e3 * c3 - f3 * s3; v[q + 3 * s] = e3 * s3 + f3 * c3;
        }
    }
}
static void stage(int r, int s, int m, int n, const double *C, const double *S, const double *restrict a, const double *restrict b, double *restrict x, double *restrict y) {   /* radix 2, 3 or 5 */
    for (int p = 0; p < m; p++) for (int k = 0; k <= r / 2; k++) {    /* outputs k and r - k share their sums */
        const double *a0 = a + s * p, *b0 = b + s * p, c1 = C[s * p * k], s1 = S[s * p * k], c2 = C[s * p * (r - k) % n], s2 = S[s * p * (r - k) % n]; const int o = s * m, w = n / r;
        double *u = x + s * (r * p + k), *v = y + s * (r * p + k), *u2 = x + s * (r * p + r - k), *v2 = y + s * (r * p + r - k);
        const double *a1 = a0 + o, *b1 = b0 + o, *a4 = a0 + (r - 1) * o, *b4 = b0 + (r - 1) * o, *a2 = r == 5 ? a1 + o : a0, *b2 = r == 5 ? b1 + o : b0, *a3 = r == 5 ? a2 + o : a0, *b3 = r == 5 ? b2 + o : b0;
        double j1 = r == 2 ? .5 - k : C[w * k], l1 = S[w * k], j2 = r == 5 ? C[w * (2 * k % r)] : 0, l2 = r == 5 ? S[w * (2 * k % r)] : 0;   /* radix 2: input 1 counts as two halves */
        for (int q = 0; q < s; q++) {
            double e = a0[q] + j1 * (a1[q] + a4[q]) + j2 * (a2[q] + a3[q]), f = b0[q] + j1 * (b1[q] + b4[q]) + j2 * (b2[q] + b3[q]), g = l1 * (b1[q] - b4[q]) + l2 * (b2[q] - b3[q]), h = l1 * (a1[q] - a4[q]) + l2 * (a2[q] - a3[q]);
            double e1 = e - g, f1 = f + h, e2 = e + g, f2 = f - h;
            if (k) { u2[q] = e2 * c2 - f2 * s2; v2[q] = e2 * s2 + f2 * c2; }
            u[q] = e1 * c1 - f1 * s1; v[q] = e1 * s1 + f1 * c1;
        }
    }
}
static void fft_run(Fft *f) {                                         /* in place on re, im (the work arrays swap roles) */
    for (int left = f->n, s = 1; left > 1;) {
        int r = left % 4 == 0 ? 4 : left % 2 == 0 ? 2 : left % 3 == 0 ? 3 : 5, m = left / r;
        if (r == 4) stage4(s, m, f->c, f->s, f->re, f->im, f->re2, f->im2); else stage(r, s, m, f->n, f->c, f->s, f->re, f->im, f->re2, f->im2);
        double *t = f->re; f->re = f->re2; f->re2 = t; t = f->im; f->im = f->im2; f->im2 = t; left = m; s *= r;
    }
}
static void fft_inverse(Fft *f) { double *t = f->re; f->re = f->im; f->im = t; fft_run(f); t = f->re; f->re = f->im; f->im = t; }   /* times n */

/* ---------------------------------------------------------------- spectral envelope on a fixed frequency grid */
typedef struct { int bins, half; double *w, *cw, *cs, *sn, *g, *gain, *A, *ph, *share, *tmp, gsum, c, s; } Grid;
static Grid grid_new(int size, const Voice *v) {
    int n = size / 2 + 1, h = 900 * size / SR; double *m = alloc((size_t)(10 * n + 2 * h + 2), sizeof *m);
    Grid g = { n, h, m, m + n, m + 2 * n, m + 3 * n, m + 4 * n, m + 5 * n, m + 6 * n, m + 7 * n, m + 8 * n, m + 9 * n, 0, cos(PI / (h + 1)), sin(PI / (h + 1)) };
    for (int i = 0; i < n; i++) {
        double x = 2 * PI * fmin((double)i * SR / size / 1.03, SR0 / 2) / SR0;                     /* 1.03: formant scale */
        g.w[i] = x + 2 * atan2(.455 * sin(x), 1 - .455 * cos(x));                                 /* warped frequency axis */
        g.cw[i] = cos(g.w[i]); g.cs[i] = cos(g.w[i] / 2); g.sn[i] = sin(g.w[i] / 2); g.gain[i] = v->sharp0 + v->sharp1 * fmin(i / 2.2 / h, 1);
    }
    for (int i = 0; i < n; i++) { int a = imax(i - 1, 0), b = imin(i + 1, n - 1); g.g[i] = (g.w[b] - g.w[a]) / (b - a); g.gsum += g.g[i]; }
    while (n > 2 && g.w[n - 2] >= g.w[n - 1]) n--;                    /* the top bins all sit at the same place: keep one */
    g.bins = n; return g;
}
static void sharpen(const Grid *g, double *x) {                       /* formant contrast: boost deviations from the curve smoothed by a Hann window (a sliding sum) */
    int n = g->bins, h = g->half; double *p = g->tmp + h, B = 0, R = 0, I = 0, c = 1, s = 0, k = .5 / (h + 1);
    for (int i = 0; i < h; i++) { g->tmp[i] = x[0]; p[n + i] = x[n - 1]; }
    memcpy(p, x, (size_t)n * sizeof *x); p[n + h] = x[n - 1];
    for (int j = -h; j <= h; j++) { double t = c * g->c - s * g->s; s = c * g->s + s * g->c; c = t; B += p[j]; R += c * p[j]; I += s * p[j]; }
    for (int i = 0; i < n; i++) {
        double out = p[i - h], in = p[i + h + 1], r = R - out * g->c + in, m = I - out * g->s;
        x[i] += g->gain[i] * (x[i] - k * (B - R)); B += in - out; R = r * g->c + m * g->s; I = m * g->c - r * g->s;
    }
}
/* [log energy, LSF...] -> amplitude A and (if phase) minimum phase of the warped all-pole filter, squared, sharpened; returns the factor that sets the energy */
static double envelope(const Grid *g, const double *q, int phase) {
    int n = g->bins; double e = 0, off = 0, prev = 0, p0, c[NL], *restrict A = g->A, *restrict ph = g->ph, *restrict M = g->share; const double *restrict cw = g->cw, *restrict cs = g->cs, *restrict sn = g->sn;
    for (int d = 0; d < NL; d++) c[d] = cos(q[d + 1]);
    for (int i = 0; i < n; i++) {
        double P = cs[i], Q = sn[i];
        for (int d = 0; d < NL; d += 2) { P *= cw[i] - c[d]; Q *= cw[i] - c[d + 1]; }
        A[i] = P; ph[i] = Q;
    }
    for (int i = 0; i < n; i++) M[i] = A[i] * A[i] + ph[i] * ph[i] + 1e-32;
    if (phase) {
        for (int i = 0; i < n; i++) ph[i] = fatan2(ph[i], A[i]);
        p0 = 2 * ph[0];
        for (int i = 0; i < n; i++) { double a = ph[i]; off += a - prev > PI ? -2 * PI : a - prev < -PI ? 2 * PI : 0; prev = a; ph[i] = p0 - 2 * (a + off) + (NL + 1) * g->w[i]; }
    }
    for (int i = 0; i < n; i++) A[i] = -flog(M[i]);
    if (phase) sharpen(g, ph);
    sharpen(g, A);
    for (int i = 0; i < n; i++) A[i] = fexp(A[i]);
    for (int i = 0; i < n; i++) e += A[i] * A[i] * g->g[i];
    return exp(q[0]) / sqrt(e / g->gsum);                             /* unit energy on the warped axis */
}
static const double BAND[NB] = { 500, 1500, 2500, 3500, 5000, 7000, 9512 };
static void noise_share(const double *b, double df, int n, double *out) {   /* straight lines between the band centres */
    int k = 0;
    for (int i = 0; i <= NB; i++) {
        int end = i < NB ? imin(n, (int)(BAND[i] / df) + 1) : n; double at = i ? BAND[i - 1] : 0, v = b[i ? i - 1 : 0], slope = i && i < NB ? (b[i] - v) / (BAND[i] - at) : 0;
        for (; k < end; k++) out[k] = v + slope * (k * df - at);
    }
}

/* ---------------------------------------------------------------- decoder: pitch-synchronous pulses + shaped noise */
static void gaussian(uint64_t *state, double *x, int n) {             /* continues where the last call stopped */
    uint64_t s = *state;
    for (int i = 0; i < n; i++) {                                     /* xorshift64* + Box-Muller */
        double u[2], a, b;
        for (int k = 0; k < 2; k++) { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; u[k] = ((double)(s * 0x2545F4914F6CDD1Du >> 11) + .5) / 9007199254740992.; }
        fsincos(2 * PI * u[1], &a, &b); x[i] = sqrt(-2 * flog(u[0])) * b;
    }
    *state = s;
}
static void overlap_add(double *y, int N, int at, const double *x, int n) { for (int k = imax(0, -at), e = imin(n, N - at); k < e; k++) y[at + k] += x[k]; }
static float *decode(const Track *t, const Voice *v, int *count) {
    enum { HALF = PULSE / 2, TOP = (int)(22050 / 2 * PULSE / SR) + 1 }; int N = t->n * HOP, at[2], held = 0, rises = 0; double *y = alloc((size_t)N, sizeof *y), phi = 0, peak = 0, edge[TOP], ripple[TOP], cr[TOP], ci[TOP];
    Grid gp = grid_new(PULSE, v), gn = grid_new(NOISE, v); Fft fp = fft_new(PULSE), fn = fft_new(NOISE); const double df = (double)SR / PULSE;
    for (int k = 0; k < TOP; k++) {                                   /* fixed fade at both ends of the spectrum; phase ripple */
        double f = k * df; edge[k] = clip((SR0 / 2 - f) / 400, 0, 1) * clip((f - 70) / 40, 0, 1) * SR / 195. / PULSE;
        ripple[k] = v->disp * sin(2 * PI * f / v->period) * (v->ramp > 0 ? clip(f / v->ramp, 0, 1) : 1);
    }
    for (int j = 0; j < N || held; j++) {                             /* one glottal response per pitch period, placed between samples */
        if (j < N) {
            double x = (double)j / HOP, ff, r, q[ND], b[NB]; int i = j / HOP;
            ff = i + 1 < t->n ? t->f0[i] + (t->f0[i + 1] - t->f0[i]) * (x - i) : t->f0[t->n - 1]; phi += ff;
            if (phi < (rises + 1.) * SR) continue;
            rises++; if (j == 0) continue;
            double tp = j - (phi / SR - rises) / (ff / SR);
            x = clip(tp / HOP, 0, t->n - 1.001); i = (int)x; r = x - i;
            if (!t->voiced[r < .5 ? i : i + 1]) continue;
            for (int d = 0; d < ND; d++) q[d] = t->q[i * ND + d] * (1 - r) + t->q[(i + 1) * ND + d] * r;
            for (int d = 0; d < NB; d++) b[d] = t->bap[i * NB + d] * (1 - r) + t->bap[(i + 1) * NB + d] * r;
            double lag = 2 * PI * (tp - floor(tp) + PRE) / PULSE, amp = envelope(&gp, q, 1) * sqrt(ff / SR0), *restrict A = gp.A, *restrict ph = gp.ph, *restrict sh = gp.share;   /* higher pitch = louder */
            noise_share(b, df, TOP, sh);
            for (int k = 0; k < TOP; k++) {
                double s, c, m = 1 - sh[k], a = amp * edge[k] * A[k] * sqrt(m > 0 ? m : 0);
                fsincos(ph[k] - lag * k + ripple[k], &s, &c); cr[k] = a * c; ci[k] = a * s;
            }
            if (v->opening > 0) for (int k = 0; k < TOP; k++) {
                double f = k * df, o = v->opening / (1 + f / 1500 * (f / 1500)), re = 1 - o * cos(PI * f / ff), im = o * sin(PI * f / ff), c = cr[k];
                cr[k] = c * re - ci[k] * im; ci[k] = c * im + ci[k] * re;
            }
            double *R = fp.re, *I = fp.im;                            /* two pulses share one transform: this one real, the next imaginary */
            if (!held) { memset(R, 0, PULSE * sizeof *R); memset(I, 0, PULSE * sizeof *I); for (int k = 1; k < TOP; k++) { R[k] = R[PULSE - k] = cr[k]; I[k] = ci[k]; I[PULSE - k] = -ci[k]; } }
            else for (int k = 1; k < TOP; k++) { R[k] -= ci[k]; I[k] += cr[k]; R[PULSE - k] += ci[k]; I[PULSE - k] += cr[k]; }
            at[held++] = (int)floor(tp) - PRE;
        }
        if (held == 2 || j >= N) { fft_inverse(&fp); overlap_add(y, N, at[0], fp.re, PULSE); if (held == 2) overlap_add(y, N, at[1], fp.im, PULSE); held = 0; }
    }
    double nz[NOISE + HOP], win[NOISE], a[2][NOISE / 2 + 1] = { { 0 } }; uint64_t seed = 0x9E3779B97F4A7C15u; gaussian(&seed, nz, NOISE + HOP);
    for (int k = 0; k < NOISE; k++) win[k] = sin(PI * (k + .5) / NOISE);
    for (int i = 0; i < t->n; i += 2) {                               /* noise, two frames per transform */
        for (int m = 0; m < 2; m++) {
            int f = i + m; double amp; if (f >= t->n) { memset(a[1], 0, sizeof a[1]); break; }
            amp = envelope(&gn, t->q + (size_t)f * ND, 0) * sqrt(SR0 / SR) / NOISE / 4;           /* halves: overlap, and splitting the pair */
            noise_share(t->bap + f * NB, (double)SR / NOISE, NOISE / 2 + 1, gn.share);
            for (int k = 0; k <= NOISE / 2; k++) a[m][k] = 2. * k * SR / NOISE < SR0 ? amp * gn.A[k] * (t->voiced[f] ? sqrt(gn.share[k]) : 1) : 0;
        }
        for (int k = 0; k < NOISE; k++) { fn.re[k] = nz[k] * win[k]; fn.im[k] = nz[HOP + k] * win[k]; }
        memmove(nz, nz + 2 * HOP, (NOISE - HOP) * sizeof *nz); gaussian(&seed, nz + NOISE - HOP, 2 * HOP);
        fft_run(&fn);
        for (int k = 0; k <= NOISE / 2; k++) {
            int o = (NOISE - k) % NOISE; double s = a[0][k] + a[1][k], d = a[0][k] - a[1][k], *R = fn.re, *I = fn.im, r = R[k], m = I[k], r2 = R[o], m2 = I[o];
            R[k] = r * s + r2 * d; I[k] = m * s - m2 * d; R[o] = r2 * s + r * d; I[o] = m2 * s - m * d;
        }
        fft_inverse(&fn);
        for (int k = 0; k < NOISE; k++) { fn.re[k] *= win[k]; fn.im[k] *= win[k]; }
        overlap_add(y, N, i * HOP - NOISE / 2, fn.re, NOISE); overlap_add(y, N, (i + 1) * HOP - NOISE / 2, fn.im, NOISE);
    }
    for (int j = 0; j < N; j++) peak = fmax(peak, fabs(y[j]));
    for (int j = 0; j < N; j++) { float v1 = (float)(y[j] * (peak > .97 ? .97 / peak : 1)); memcpy((char *)y + (size_t)j * sizeof v1, &v1, sizeof v1); }   /* packed in place */
    free(gp.w); free(gn.w); free(fp.c); free(fn.c); *count = N; return grow(y, (size_t)N * sizeof(float));
}

/* ---------------------------------------------------------------- pronunciation: one tree per letter, read right to left + irregular words */
typedef struct { signed char a; unsigned char v; uint16_t r; } Node;  /* attribute a == v ? row r : next row; a < 0: class v */
static Node *Tree[28];
static struct { int off, len; } Class[256];
typedef struct { char w[16]; unsigned char y[16]; } Irregular;
static Irregular *Exc;
typedef struct { Prob *hi, *lo, *same; } LeafProb;
static int leaf(Coder *c, const LeafProb *p, int l) { int h = sym(c, p->hi + l * 32, 5); return h * 16 + sym(c, p->lo + (l * 32 + h) * 16, 4); }
static int letter(char c) { return c == '\'' ? 27 : c - 'a' + 1; }
static int lclass(int l) { return "0155515551553331553551535254"[l] - '0'; }
static int is_vow(int l) { return lclass(l) == 1 || lclass(l) == 2; }
/* letters -> sound classes; with a decoder, reads the stored corrections as it goes */
static void sounds(const char *w, int n, unsigned char *y, Coder *c, const LeafProb *lp) {
    int h1 = 0, h2 = 0, m = 0, z = 0, k = 0, groups = 0, v[25];
    for (int j = 0; j < n - 1; j++) groups += is_vow(letter(w[j])) && !(j + 1 < n - 1 && is_vow(letter(w[j + 1])));
    for (int i = n - 1; i >= 0; i--) {
        static const int near[6] = { -2, -1, 1, 2, 3, 4 };
        #define AT(j) ((j) >= 0 && (j) < n ? letter(w[j]) : 0)
        for (int j = 0; j < 9; j++) v[j] = AT(i + j - 4);
        for (int j = 0; j < 6; j++) v[9 + j] = lclass(AT(i + near[j]));
        v[15] = h1; v[16] = h2; v[17] = m; v[18] = z; v[19] = imin(groups, 4); v[20] = imin(k, 3); v[21] = AT(n - 1); v[22] = AT(n - 2); v[23] = AT(n - 3); v[24] = imin(n, 8);
        const Node *t = Tree[letter(w[i])], *q = t;
        while (q->a >= 0) q = v[(int)q->a] == q->v ? t + q->r : q + 1;
        y[i] = q->v; if (c && sym(c, lp->same, 1)) y[i] = (unsigned char)leaf(c, lp, letter(w[i]));
        Codes p = { NULL, 0, 0 }; push_phones(&p, CLASSES + Class[y[i]].off, Class[y[i]].len);
        if (p.n) {
            int a = p.v[0] & 63, b = p.v[p.n - 1] & 63, vow = 0, st1 = 0;
            for (int j = 0; j < p.n; j++) if (pa(p.v[j] & 63, 0) == 7) { vow = 1; st1 |= p.v[j] >> 6 == 1; }
            h2 = a != b ? b : h1; h1 = a; m = pa(a, 0);
            if (vow) { k++; z = st1 ? 1 : z == 1 || z == 2 ? 2 : 3; }
        }
        free(p.v);
        /* vowel groups to the left of position i-1 */
        if (i >= 2) { int a = is_vow(AT(i - 1)), b = is_vow(AT(i - 2)); groups += (b && a) - (a != 0); }
        else groups = 0;
        #undef AT
    }
}
SMALL static void pronounce(const char *w, int n, Codes *out) {
    unsigned char *y = alloc((size_t)n, 1); int start = out->n, one = -1, nv = 0, best = -1;
    int lo = 0, hi = N_EXC - 1, found = 0;
    while (n < 16 && lo <= hi) {
        int mid = (lo + hi) / 2, d = strncmp(w, Exc[mid].w, (size_t)n); if (!d && Exc[mid].w[n]) d = -1;
        if (!d) { memcpy(y, Exc[mid].y, (size_t)n); found = 1; break; }
        if (d < 0) hi = mid - 1; else lo = mid + 1;
    }
    if (!found) sounds(w, n, y, NULL, NULL);
    for (int i = 0; i < n; i++) push_phones(out, CLASSES + Class[y[i]].off, Class[y[i]].len);
    for (int i = start; i < out->n; i++) if (pa(out->v[i] & 63, 0) == 7) {             /* one primary stress; weak monosyllables stay weak */
        nv++;
        if (out->v[i] >> 6 == 1) { if (one >= 0) out->v[i] += 64; else one = i; }
        if (best < 0 || (out->v[i] >> 6 == 2 && out->v[best] >> 6 != 2)) best = i;
    }
    if (nv > 1 && one < 0) out->v[best] = (out->v[best] & 63) + 64;
    free(y);
}
SMALL static void load_pronunciation(void) {
    Coder c = coder(O_G2P, N_G2P); Prob *pa_ = probs(31 * 32), *pv = probs(25 * 64), *pn = probs(16), *pl = probs(28 * 32); LeafProb lp = { probs(28 * 32), probs(28 * 32 * 16), probs(2) };
    for (int i = 0, k = 0, s = 0; i < (int)sizeof CLASSES; i++) if (CLASSES[i] == '|' || !CLASSES[i]) { Class[k].off = s; Class[k++].len = i - s; s = i + 1; }
    Node *t = alloc(65536, sizeof *t); int (*st)[2] = alloc(65536, sizeof *st);
    for (int l = 1; l < 28; l++) {
        int n = 0, sp = 1; st[0][0] = -1; st[0][1] = 30;
        while (sp) {
            int p = st[--sp][0], a = st[sp][1], b = sym(&c, pa_ + a * 32, 5) - 1;
            if (p >= 0) t[p].r = (uint16_t)n;
            if (b < 0) { t[n].a = -1; t[n].v = (unsigned char)leaf(&c, &lp, l); }
            else { st[sp][0] = n; st[sp++][1] = b; st[sp][0] = -1; st[sp++][1] = b; t[n].a = (signed char)b; t[n].v = (unsigned char)sym(&c, pv + b * 64, 6); }
            n++;
        }
        Tree[l] = alloc((size_t)n, sizeof *t); memcpy(Tree[l], t, (size_t)n * sizeof *t);
    }
    Exc = alloc(N_EXC, sizeof *Exc);
    for (int i = 0; i < N_EXC; i++) {
        int n = sym(&c, pn, 4), q; if (i) memcpy(Exc[i].w, Exc[i - 1].w, (size_t)n);
        while (n < 15 + 1 && (q = sym(&c, pl + (n ? letter(Exc[i].w[n - 1]) : 0) * 32, 5)) != 0) if (n < 15) Exc[i].w[n++] = q == 27 ? '\'' : (char)('a' + q - 1);
        sounds(Exc[i].w, n, Exc[i].y, &c, &lp);
    }
    free(pa_); free(pv); free(pn); free(pl); free(lp.hi); free(lp.lo); free(lp.same); free(t); free(st);
}

/* ---------------------------------------------------------------- strings and a small backtracking pattern matcher */
typedef struct { char *s; int n, cap; } Str;
static void add(Str *b, const char *s, int n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->s = grow(b->s, (size_t)b->cap); }
    memcpy(b->s + b->n, s, (size_t)n); b->n += n; b->s[b->n] = 0;
}
static void adds(Str *b, const char *s) { add(b, s, (int)strlen(s)); }

enum { R_SET, R_WORDB, R_ALT, R_REP, R_LOOK, R_BEHIND };
typedef struct Re Re;
struct Re { int op, group, min, max, neg; unsigned char set[32]; Re *next, *alt[24]; int nalt; };
typedef struct Kont { const Re *re; const struct Kont *up; int count, start; } Kont;   /* what to match after a group ends */
typedef struct { const char *s; int n, icase, cap[5][2], end; } Match;
static struct { Re node[96]; int n, groups; const char *p; } Rx;

static int lower(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static int is_digit(int c) { return c >= '0' && c <= '9'; }
static int is_space(int c) { return c == ' ' || (c >= 9 && c <= 13); }
static int is_word(int c) { return is_digit(c) || (lower(c) >= 'a' && lower(c) <= 'z') || c == '_'; }
static void set_add(Re *r, int c) { r->set[c >> 3 & 31] |= (unsigned char)(1 << (c & 7)); }
SMALL static void set_class(Re *r, int k) {
    for (int c = 0; c < 256; c++) if (k == 'd' ? is_digit(c) : k == 's' ? is_space(c) : k == 'S' ? !is_space(c) : k == 'w' ? is_word(c) : c == k) set_add(r, c);
}
static Re *re_new(int op) { Re *r = Rx.node + Rx.n++; memset(r, 0, sizeof *r); r->op = op; r->group = -1; return r; }
static Re *re_alt(void);
SMALL static Re *re_seq(void) {
    Re *head = NULL, **tail = &head;
    while (*Rx.p && *Rx.p != '|' && *Rx.p != ')') {
        Re *r; char c = *Rx.p++;
        if (c == '(') {
            if (Rx.p[0] == '?') {
                if (Rx.p[1] == ':') { Rx.p += 2; r = re_alt(); }
                else { int behind = Rx.p[1] == '<', neg = Rx.p[1 + behind] == '!'; Rx.p += 2 + behind; Re *x = re_alt(); x->op = behind ? R_BEHIND : R_LOOK; x->neg = neg; r = x; }
            } else { int g = Rx.groups++; r = re_alt(); r->group = g; }
            Rx.p++;
        } else if (c == '\\' && *Rx.p == 'b') { Rx.p++; r = re_new(R_WORDB); }
        else {
            r = re_new(R_SET);
            if (c == '\\') set_class(r, *Rx.p++);
            else if (c == '[') {
                int neg = *Rx.p == '^'; Rx.p += neg;
                while (*Rx.p != ']') {
                    if (*Rx.p == '\\') { set_class(r, Rx.p[1]); Rx.p += 2; }
                    else if (Rx.p[1] == '-' && Rx.p[2] != ']') { for (int k = (unsigned char)Rx.p[0]; k <= (unsigned char)Rx.p[2]; k++) set_add(r, k); Rx.p += 3; }
                    else set_add(r, (unsigned char)*Rx.p++);
                }
                Rx.p++; if (neg) for (int k = 0; k < 32; k++) r->set[k] = (unsigned char)~r->set[k];
            } else set_add(r, (unsigned char)c);
        }
        int lo = 1, hi = 1; c = *Rx.p;
        if (c == '*' || c == '+' || c == '?') { lo = c == '+'; hi = c == '?' ? 1 : 1 << 30; Rx.p++; }
        else if (c == '{') { lo = hi = (int)strtol(Rx.p + 1, (char **)&Rx.p, 10); if (*Rx.p == ',') hi = Rx.p[1] == '}' ? (Rx.p++, 1 << 30) : (int)strtol(Rx.p + 1, (char **)&Rx.p, 10); Rx.p++; }
        if (lo != 1 || hi != 1) { Re *x = re_new(R_REP); x->alt[0] = r; x->nalt = 1; x->min = lo; x->max = hi; r = x; }
        *tail = r; tail = &r->next;
    }
    return head;
}
SMALL static Re *re_alt(void) { Re *r = re_new(R_ALT); for (;;) { r->alt[r->nalt++] = re_seq(); if (*Rx.p != '|') return r; Rx.p++; } }

static int m_step(Match *m, const Re *r, int i, const Kont *k);
SMALL static int m_set(const Match *m, const Re *r, int i) {
    if (i < 0 || i >= m->n) return 0;
    int c = (unsigned char)m->s[i]; if (r->set[c >> 3] >> (c & 7) & 1) return 1;
    if (!m->icase) return 0;
    c = c >= 'A' && c <= 'Z' ? c + 32 : c >= 'a' && c <= 'z' ? c - 32 : c; return r->set[c >> 3] >> (c & 7) & 1;
}
SMALL static int m_rep(Match *m, const Re *r, int count, int i, const Kont *k) {
    if (count < r->max) { Kont c = { r, k, count + 1, i }; if (m_step(m, r->alt[0], i, &c)) return 1; }
    return count >= r->min && m_step(m, r->next, i, k);
}
SMALL static int m_step(Match *m, const Re *r, int i, const Kont *k) {
    if (!r) {
        if (!k) { m->end = i; return 1; }
        if (k->re->op == R_REP) return i > k->start && m_rep(m, k->re, k->count, i, k->up);
        int g = k->re->group, a = 0, b = 0;
        if (g >= 0) { a = m->cap[g][0]; b = m->cap[g][1]; m->cap[g][0] = k->start; m->cap[g][1] = i; }
        if (m_step(m, k->re->next, i, k->up)) return 1;
        if (g >= 0) { m->cap[g][0] = a; m->cap[g][1] = b; }
        return 0;
    }
    switch (r->op) {
    case R_SET: return m_set(m, r, i) && m_step(m, r->next, i + 1, k);
    case R_WORDB: return (i > 0 && is_word((unsigned char)m->s[i - 1])) != (i < m->n && is_word((unsigned char)m->s[i])) && m_step(m, r->next, i, k);
    case R_REP:
        if (r->alt[0]->op == R_SET && !r->alt[0]->next) {             /* single characters: no recursion per repeat */
            int c = 0; while (c < r->max && m_set(m, r->alt[0], i + c)) c++;
            for (; c >= r->min; c--) if (m_step(m, r->next, i + c, k)) return 1;
            return 0;
        }
        return m_rep(m, r, 0, i, k);
    case R_LOOK: case R_BEHIND: {
        int hit = 0, at = r->op == R_BEHIND ? i - 1 : i;
        for (int a = 0; a < r->nalt && !hit && at >= 0; a++) hit = m_step(m, r->alt[a], at, NULL);
        return hit != r->neg && m_step(m, r->next, i, k);
    }
    default:
        for (int a = 0; a < r->nalt; a++) { Kont c = { r, k, 0, i }; if (m_step(m, r->alt[a], i, &c)) return 1; }
        return 0;
    }
}
typedef int (*Rule)(Str *out, const Match *m, int start);              /* returns 0 to leave the text alone */
SMALL static void replace(Str *t, const char *pattern, int icase, const char *with, Rule rule) {
    Str o = { NULL, 0, 0 }; Rx.n = 0; Rx.groups = 0; Rx.p = pattern; const Re *re = re_alt(); int i = 0;
    adds(&o, "");
    while (i <= t->n) {
        Match m = { t->s, t->n, icase, { { -1, -1 }, { -1, -1 }, { -1, -1 }, { -1, -1 }, { -1, -1 } }, 0 };
        if (m_step(&m, re, i, NULL) && m.end > i) {
            if (!rule) adds(&o, with); else if (!rule(&o, &m, i)) add(&o, t->s + i, m.end - i);
            i = m.end;
        } else { if (i < t->n) add(&o, t->s + i, 1); i++; }
    }
    free(t->s); *t = o;
}
#define CAP(g) (m->s + m->cap[g][0])
#define LEN(g) (m->cap[g][1] - m->cap[g][0])
static int at_end(const Match *m) { int n = m->n; while (n && is_space((unsigned char)m->s[n - 1])) n--; return m->end == n; }

/* ---------------------------------------------------------------- numbers, dates, money, abbreviations -> words */
typedef unsigned long long Num;
static const char ONES[][10] = { "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen" };
static const char TENS[][8] = { "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety" };
SMALL static void digits(Str *o, const char *s, int n) { for (int i = 0, k = 0; i < n; i++) if (is_digit(s[i])) { if (k++) adds(o, " "); adds(o, ONES[s[i] - '0']); } }
SMALL static void number(Str *o, Num n) {
    static const struct { Num v; char w[16]; } big[] = { { 1000000000000u, " trillion" }, { 1000000000u, " billion" }, { 1000000u, " million" }, { 1000u, " thousand" }, { 100u, " hundred" } };
    if (n < 20) { adds(o, ONES[n]); return; }
    if (n < 100) { adds(o, TENS[n / 10 - 2]); if (n % 10) { adds(o, " "); adds(o, ONES[n % 10]); } return; }
    for (int i = 0; i < 5; i++) if (n >= big[i].v) { number(o, n / big[i].v); adds(o, big[i].w); if (n % big[i].v) { adds(o, " "); number(o, n % big[i].v); } return; }
}
static Num value(const char *s, int n) { Num v = 0; for (int i = 0; i < n; i++) v = v * 10 + (Num)(s[i] - '0'); return v; }
SMALL static void integer(Str *o, const char *s, int n) { if (n < 16) number(o, value(s, n)); else digits(o, s, n); }
SMALL static void year(Str *o, int n) {
    int a = n / 100, b = n % 100;
    if (n < 1000 || (a % 10 == 0 && b < 10)) { number(o, (Num)n); return; }
    number(o, (Num)a); if (!b) { adds(o, " hundred"); return; }
    adds(o, b < 10 ? " oh " : " "); number(o, (Num)b);
}
SMALL static void ordinal(Str *o) {                                         /* turns the last word into an ordinal */
    static const char irr[7][2][8] = { { "one", "first" }, { "two", "second" }, { "three", "third" }, { "five", "fifth" }, { "eight", "eighth" }, { "nine", "ninth" }, { "twelve", "twelfth" } };
    int i = o->n; while (i && lower(o->s[i - 1]) >= 'a' && lower(o->s[i - 1]) <= 'z') i--;
    for (int k = 0; k < 7; k++) if (!strcmp(o->s + i, irr[k][0])) { o->n = i; adds(o, irr[k][1]); return; }
    if (o->s[o->n - 1] == 'y') { o->n--; adds(o, "ieth"); } else adds(o, "th");
}
SMALL static void plural(Str *o) { char c = o->s[o->n - 1]; if (c == 'y') { o->n--; adds(o, "ies"); } else adds(o, c == 'x' ? "es" : "s"); }
/* "key:value,key:value" lookup, case-insensitive */
SMALL static const char *lookup(const char *list, const char *key, int n, int *len) {
    for (const char *p = list; *p;) {
        const char *c = strchr(p, ':'), *e = strchr(c, ','); int k = (int)(c - p); if (!e) e = c + strlen(c);
        if (k == n) { int i = 0; while (i < n && lower((unsigned char)key[i]) == p[i]) i++; if (i == n) { *len = (int)(e - c - 1); return c + 1; } }
        p = *e ? e + 1 : e;
    }
    return NULL;
}
static const char ABBR[] = "mr:mister,mrs:mrs,ms:miz,dr:doctor,st:saint,prof:professor,capt:captain,gen:general,sen:senator,rep:representative,lt:lieutenant,col:colonel,sgt:sergeant,rev:reverend,"
    "hon:honorable,gov:governor,jr:junior,sr:senior,vs:versus,etc:et cetera,approx:approximately,dept:department,est:established,inc:incorporated,ltd:limited,corp:corporation,co:company,"
    "ave:avenue,rd:road,blvd:boulevard,mt:mount,jan:january,feb:february,aug:august,sept:september,oct:october,nov:november,dec:december";
static const char UNITS[] = "km:kilometers,cm:centimeters,mm:millimeters,m:meters,kg:kilograms,g:grams,mg:milligrams,lb:pounds,lbs:pounds,oz:ounces,ft:feet,mi:miles,mph:miles per hour,"
    "ml:milliliters,l:liters,k:thousand,gb:gigabytes,mb:megabytes,hz:hertz,khz:kilohertz,am:ay M,pm:P M";
/* characters outside ASCII that matter are kept as single private bytes */
enum { POUND = 1, EURO, DEGREE, ENDASH, EMDASH, MINUS, OTHER };

SMALL static int r_dash(Str *o, const Match *m, int i) { adds(o, m->end - i == 1 && m->s[i] == ENDASH ? "-" : ", "); return 1; }
SMALL static int r_initials(Str *o, const Match *m, int i) {
    for (int k = i; k < m->end; k += 2) { char c = m->s[k]; if (lower((unsigned char)c) == 'a') adds(o, "ay"); else { c = (char)(c & ~32); add(o, &c, 1); } if (k + 2 < m->end) adds(o, " "); }
    if (at_end(m)) adds(o, ".");
    return 1;
}
SMALL static int r_initial(Str *o, const Match *m, int i) { (void)i; add(o, CAP(0), 1); return 1; }
SMALL static int r_street(Str *o, const Match *m, int i) { (void)i; adds(o, CAP(0)[0] == 'S' ? "street" : "drive"); if (at_end(m)) adds(o, "."); return 1; }
SMALL static int r_abbr(Str *o, const Match *m, int i) { int n; (void)i; const char *w = lookup(ABBR, CAP(0), LEN(0), &n); if (!w) return 0; add(o, w, n); if (at_end(m)) adds(o, "."); return 1; }
SMALL static int r_money(Str *o, const Match *m, int i) {
    int c = m->s[i], nb = LEN(2), big = LEN(3), cents = 0; const char *one = c == '$' ? "dollar" : c == POUND ? "pound" : "euro", *b = CAP(2);
    integer(o, CAP(1), LEN(1));
    if (big || (nb != 0 && nb != 2)) { if (nb) { adds(o, " point "); digits(o, b, nb); } adds(o, " "); add(o, CAP(3), big); adds(o, " "); adds(o, one); adds(o, "s"); return 1; }
    adds(o, " "); adds(o, one); if (LEN(1) > 15 || value(CAP(1), LEN(1)) != 1) adds(o, "s");
    if (nb) cents = (int)value(b, 2);
    if (cents) { adds(o, " and "); number(o, (Num)cents); adds(o, c == POUND ? (cents == 1 ? " penny" : " pence") : cents == 1 ? " cent" : " cents"); }
    return 1;
}
SMALL static int r_time(Str *o, const Match *m, int i) {
    (void)i; number(o, value(CAP(0), LEN(0))); const char *q = CAP(1);
    if (q[0] != '0' || q[1] != '0') { adds(o, q[0] == '0' ? " oh " : " "); number(o, value(q, 2)); } else if (LEN(2) <= 0) adds(o, " o'clock");
    adds(o, " "); return 1;
}
SMALL static int r_ordinal(Str *o, const Match *m, int i) { (void)i; integer(o, CAP(0), LEN(0)); ordinal(o); return 1; }
SMALL static int r_decade(Str *o, const Match *m, int i) { (void)i; adds(o, " "); year(o, (int)value(CAP(0), LEN(0))); plural(o); return 1; }
SMALL static int r_phone(Str *o, const Match *m, int i) { for (int k = i, j; k < m->end; k = j + 1) { for (j = k; j < m->end && m->s[j] != '-'; j++) { } if (k > i) adds(o, ", "); digits(o, m->s + k, j - k); } return 1; }
SMALL static int r_quarter(Str *o, const Match *m, int i) { (void)i; adds(o, CAP(0)[0] == '1' ? "one quarter" : "three quarters"); return 1; }
SMALL static int r_unit(Str *o, const Match *m, int i) { int n; (void)i; const char *w = lookup(UNITS, CAP(1), LEN(1), &n); if (!w) return 0; add(o, CAP(0), 1); adds(o, " "); add(o, w, n); return 1; }
SMALL static int r_year(Str *o, const Match *m, int i) { (void)i; adds(o, " "); year(o, (int)value(CAP(0), LEN(0))); adds(o, " "); return 1; }
SMALL static int r_number(Str *o, const Match *m, int i) {
    const char *s = m->s + i; int n = m->end - i, a = 0; adds(o, " ");
    while (a < n && s[a] != '.') a++;
    if (n > 1 && s[0] == '0' && a == n) digits(o, s, n);
    else { if (a) integer(o, s, a); else adds(o, "zero"); if (a < n) { adds(o, " point "); digits(o, s + a + 1, n - a - 1); } }
    adds(o, " "); return 1;
}

SMALL static Str to_bytes(const char *t) {                                  /* UTF-8 -> ASCII + private bytes; accents are dropped */
    static const char latin[] = "AAAAAA\7CEEEEIIIIDNOOOOOxOUUUUYTsaaaaaa\7ceeeeiiiidnooooo/ouuuuyty"      /* U+00C0.. */
        "AaAaAaCcCcCcCcDdDdEeEeEeEeEeGgGgGgGgHhHhIiIiIiIiIiIiJjKkkLlLlLlLlLlNnNnNnnNnOoOoOoOoRrRrRrSsSsSsSsTtTtTtUuUuUuUuUuUuWwYyYZzZzZzs";       /* U+0100.. */
    Str o = { NULL, 0, 0 }; const unsigned char *p = (const unsigned char *)t; adds(&o, "");
    while (*p) {
        unsigned c = *p++; int more = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0; char b;
        if (c >= 0x80) { c = more == 3 ? c & 7 : more == 2 ? c & 15 : more == 1 ? c & 31 : 0xFFFD; while (more-- && (*p & 0xC0) == 0x80) c = c << 6 | (*p++ & 63); }
        if (c < 32 && !is_space((int)c)) continue;
        if (c >= 0x300 && c < 0x370) continue;                        /* combining accents */
        if (c == 0x2026) { adds(&o, "..."); continue; }
        if (c == 0xBC || c == 0xBD || c == 0xBE) { adds(&o, c == 0xBC ? " 1/4" : c == 0xBD ? " 1/2" : " 3/4"); continue; }
        if (c == 0xC6 || c == 0xE6) { adds(&o, "ae"); continue; }
        b = c < 0x80 ? (char)c : c == 0xA0 || (c >= 0x2000 && c <= 0x200A) ? ' ' : c == 0x2018 || c == 0x2019 || c == 0x2BC ? '\'' : c == 0x2013 ? ENDASH : c == 0x2014 ? EMDASH : c == 0x2212 ? MINUS
          : c == 0xA3 ? POUND : c == 0x20AC ? EURO : c == 0xB0 ? DEGREE : c >= 0xC0 && c < 0xC0 + sizeof latin - 1 ? latin[c - 0xC0] : OTHER;
        add(&o, &b, 1);
    }
    return o;
}
SMALL static Str normalize(const char *text) {
    Str t = to_bytes(text), o = { NULL, 0, 0 };
    replace(&t, "\\s*[\4\5]\\s*|\\s+-+\\s+|--+", 0, NULL, r_dash);
    replace(&t, "(?<=\\d),(?=\\d{3}(?!\\d))", 0, "", NULL);
    replace(&t, "\\b(?:[A-Za-z]\\.){2,40}", 0, NULL, r_initials);
    replace(&t, "\\b([A-Z])\\.(?= [A-Z])", 0, NULL, r_initial);
    replace(&t, "\\bNo\\. ?(?=\\d)", 0, "number ", NULL);
    replace(&t, "\\b(St|Dr)\\.(?! ?[A-Z])", 0, NULL, r_street);
    replace(&t, "\\b([a-z]+)\\.", 1, NULL, r_abbr);
    replace(&t, "([$\1\2]) ?(\\d+)(?:\\.(\\d+))?(?: (hundred|thousand|million|billion|trillion))?", 0, NULL, r_money);
    replace(&t, "\\b(\\d\\d?):(\\d\\d)\\b(?= ?((?:ay|a|p) ?m\\b)?)", 1, NULL, r_time);
    replace(&t, "\\b(\\d+)(st|nd|rd|th)\\b", 1, NULL, r_ordinal);
    replace(&t, "'?(?<!\\d)(\\d\\d?|[12]\\d{3})'?s\\b", 0, NULL, r_decade);
    replace(&t, "\\b(?:\\d{3}-){1,2}\\d{4}\\b", 0, NULL, r_phone);
    replace(&t, "(?<=\\d)\\s?[-\4]\\s?(?=\\d)", 0, " to ", NULL);
    replace(&t, "(?<![\\w.])[-\6](?=\\d)", 0, " minus ", NULL);
    replace(&t, "\\b1/2\\b", 0, "one half", NULL);
    replace(&t, "\\b([13])/4\\b", 0, NULL, r_quarter);
    replace(&t, "(?<=\\d)/(?=\\d)", 0, " ", NULL);
    replace(&t, "(\\d) ?([a-z]+)\\b(?!')", 1, NULL, r_unit);
    replace(&t, "(?<![\\d.])(1[1-9]\\d\\d|20[1-9]\\d)(?![\\d.]\\d|\\d)", 0, NULL, r_year);
    replace(&t, "\\d*\\.\\d+|\\d+", 0, NULL, r_number);
    adds(&o, "");
    for (int i = 0; i < t.n; i++) switch (t.s[i]) {
        case '&': adds(&o, " and "); break;     case '@': adds(&o, " at "); break;      case '+': adds(&o, " plus "); break;
        case '=': adds(&o, " equals "); break;  case '%': adds(&o, " percent"); break;  case DEGREE: adds(&o, " degrees "); break;
        case '#': adds(&o, " number "); break;  case '/': adds(&o, " slash "); break;   case '*': case '_': adds(&o, " "); break;
        default: add(&o, t.s + i, 1);
    }
    free(t.s);
    replace(&o, "[;:()\\[\\]{}]|\\.{2,}(?=\\s*\\S)", 0, ", ", NULL);
    return o;
}

/* ---------------------------------------------------------------- words said in two ways ("I live", "live music"), chosen by their neighbours, and a few corrections
   word : usual sounds (empty: from the trees) : other sounds : score : weight of the verb evidence : clues. The other sounds are used when the score ends above 0.
   clues, +3 or -3 if the word before or after is listed; = only the word before, -3; < two words before, -6; ^ a capital letter, @ a name just before */
static const char VARIANTS[] = "\n"
    "abstract:AE1 B S T R AE2 K T\n"
    "abuse::AH0 B Y UW1 Z:-2:1:\n"
    "accent:AE1 K S EH2 N T\n"
    "addict:AE1 D IH2 K T\n"
    "addicts:AE1 D IH2 K T S\n"
    "address::AH0 D R EH1 S:-1:1:+the,this,these,issues,to -my,your,his,her,email,an,home\n"
    "affiliate:AH0 F IH1 L IY0 AH0 T\n"
    "alternate::AO1 L T ER0 N EY2 T:-2:1:+between,with\n"
    "animate:AE1 N AH0 M EY2 T\n"
    "associate::AH0 S OW1 S IY0 EY2 T:-3:1:+with\n"
    "attribute::AH0 T R IH1 B Y UW2 T:-1:1:+to,the,this\n"
    "bass:B EY1 S:B AE1 S:-1:0:+huge,big,striped,sea,largemouth,smallmouth,fishing,white,black,fish,trout,pro,catch,caught,rock,river,lake,and,spotted -guitar,player,drum,drums,on,vocals,double,line,lines\n"
    "blessed::B L EH1 S IH0 D:-1:-1:+virgin,mother,sacrament,the -was,is,were,by,with,be,been,are,he,i,have,has\n"
    "bow::B OW1:0:-1:+and,tie,ties,cross,his,with,arrow,hair,string,river,strings,street,hunting,violin -to,before,down,ship,ship's,out,stern,thruster,deep,torpedo,the <take,took,takes\n"
    "buffet:B AH0 F EY1\n"
    "celtic:K EH1 L T IH0 K\n"
    "close::K L OW1 Z:-2:1:+your,his,her,my,down,their,up,its,all,off,out,this -very,so,by,friend,friends,too,relationship,enough,together,been,was,is,how\n"
    "combine:K AH0 M B AY1 N\n"
    "conduct::K AA1 N D AH0 K T:-1:-1:+of,code,good,his,and,disorderly\n"
    "conflicts:K AA1 N F L IH0 K T S\n"
    "content::K AH0 N T EH1 N T:-3:0:+with,to,are,am,be,was,not\n"
    "contest::K AH0 N T EH1 S T:-3:1:+the\n"
    "contract::K AH0 N T R AE1 K T:-4:1:+muscles\n"
    "convert:K AH0 N V ER1 T\n"
    "coordinate::K OW0 AO1 R D AH0 N EY2 T:-1:1:+with\n"
    "decrease::D IY1 K R IY2 S:0:-1:+in,of\n"
    "delegate:D EH1 L AH0 G AH0 T\n"
    "desert::D IH0 Z ER1 T:-4:1:\n"
    "discount:D IH1 S K AW2 N T\n"
    "discounts:D IH1 S K AW2 N T S\n"
    "dove::D OW1 V:-2:0:+into,in,he,she,for,down\n"
    "elaborate::IH0 L AE1 B ER0 EY2 T:-2:1:+on,upon\n"
    "essay:EH1 S EY2\n"
    "essays:EH1 S EY2 Z\n"
    "estimate::EH1 S T AH0 M EY2 T:-1:1:+that\n"
    "excuse::IH0 K S K Y UW1 Z:-1:1:+me,us,him,his,her,my -no\n"
    "exploit:IH0 K S P L OY1 T\n"
    "exploited:IH0 K S P L OY1 T IH0 D\n"
    "exploiting:IH0 K S P L OY1 T IH0 NG\n"
    "extract::EH1 K S T R AE2 K T:-1:-1:+of,vanilla,from,malt,plant\n"
    "finance:F AY1 N AE2 N S\n"
    "graduate::G R AE1 JH AH0 W EY2 T:-3:1:+from,with,in,high -a,school,student,students\n"
    "house::HH AW1 Z:-5:1:+the\n"
    "impact:IH1 M P AE2 K T\n"
    "impacts:IH1 M P AE2 K T S\n"
    "implant:IH1 M P L AE2 N T\n"
    "implants:IH1 M P L AE2 N T S\n"
    "import::IH1 M P AO2 R T:0:-1:+export,exports,and,duty,substitution\n"
    "imports::IH1 M P AO2 R T S:1:-1:+and,of\n"
    "incense:IH1 N S EH2 N S\n"
    "increase::IH1 N K R IY2 S:0:-1:+in,of,an\n"
    "increases::IH1 N K R IY2 S IH0 Z:-1:-1:+in,of,price\n"
    "insert::IH1 N S ER2 T:-1:-1:\n"
    "insult::IH1 N S AH2 L T:0:-1:+an\n"
    "insults::IH1 N S AH2 L T S:1:-1:\n"
    "interchange:IH1 N T ER0 CH EY2 N JH\n"
    "intrigued:IH0 N T R IY1 G D\n"
    "invalid:IH0 N V AE1 L IH0 D\n"
    "lead::L IY1 D:3:0:-poisoning,pipe,pipes,paint,acid,poison,bullet,ore,mine,mines,mining,exposure,oxide,sulfide,cast,red,white,copper,zinc,contain,contains,like,of,glass,levels\n"
    "live::L IH1 V:0:1:+in,with,there,here,near,under,on,together,alone,without,forever,by,like,for,longer,life,as,where,people,who,i,happily,long,and,at -music,show,shows,album,albums,version,versions,performance,performances,concert,concerts,action,television,tv,audio,video,recording,recordings,broadcast,band,events,streaming,track,tracks,dvd,from,stream,was,is,audience,are,were,recorded,performed,all,streamed,perform,go,going,went,broadcasts\n"
    "lived:L IH1 V D\n"
    "lives::L AY1 V Z:-1:-2:+their,our,many,of,other,people's,claimed,save,saved,lost,all,are,were,own,these,those,every,human -she,who,he,it,in,with,on,now,currently,family,alone,near\n"
    "minute::M AY0 N UW1 T:-1:0:+of,detail,details,amounts,particles,quantities,traces,changes,differences,some,very,are,most,with -a,the,per,every,one,last,each,five,ten,thirty\n"
    "misuse:M IH0 S Y UW1 S\n"
    "moped:M OW1 P EH2 D\n"
    "object::AH0 B JH EH1 K T:-3:1:+to -of,the,is\n"
    "objects::AH0 B JH EH1 K T S:-4:1:+to\n"
    "perfect::P ER1 F IH2 K T:2:-1:\n"
    "perfume:P ER1 F Y UW2 M\n"
    "permit::P ER1 M IH2 T:-1:-1:+work,special,parking,required,building\n"
    "permits::P ER1 M IH2 T S:-1:-1:+work,special,parking,required,building\n"
    "polish:P AA1 L IH0 SH:P OW1 L IH0 SH:-1:-1:+^\n"
    "present::P R IY0 Z EH1 N T:-3:1:+a,the,an,their,his,her,us,them,evidence,new -at\n"
    "progress::P R AH0 G R EH1 S:-2:1:+to,through,from\n"
    "project::P R AH0 JH EH1 K T:-3:1:+a,the,an\n"
    "protest::P R AH0 T EH1 S T:-3:1:+the,that\n"
    "read::R IY1 D:1:0:+to,will,can,could,would,should,may,might,must,you,they,we,don't,not,please,let's,cannot,can't =@,have,has,had,was,were,been,be,is,are,he,she,it,being,having,i've,you've,we've,they've,well,who,widely,just,never,already,aloud,i,yesterday <have,has,had\n"
    "reading:R IY1 D IH0 NG\n"
    "rebel::R IH0 B EH1 L:-3:1:+against\n"
    "record::R EH1 K ER0 D:2:-1:+world,broken,no,new,first,label,labels,company,for,player,that,or\n"
    "records::R EH1 K ER0 D Z:2:-1:+world,and -he,she,it,who\n"
    "refund::R IY1 F AH2 N D:1:-1:+full,tax\n"
    "refuse::R EH1 F Y UW2 S:-3:-1:+collection,garbage,household\n"
    "separate:S EH1 P ER0 AH0 T:S EH1 P ER0 EY2 T:-3:1:+from,the,them,him\n"
    "sow::S OW1:1:1:\n"
    "subject::S AH1 B JH IH0 K T:3:-1:\n"
    "subordinate:S AH0 B AO1 R D AH0 N AH0 T\n"
    "suspect::S AH1 S P EH2 K T:0:-1:+prime,in,was,is,main\n"
    "suspects::S AH1 S P EH2 K T S:2:-1:\n"
    "tamil:T AE1 M IH0 L\n"
    "tear::T IH1 R:-1:-1:+gas,drop,drops,duct,ducts,stained,shaped,in,on,of,ran,rolled,fell,a,single -down,up,apart,off,out,away,it,this,them,into,muscle,open,through,partial,acl\n"
    "tears::T IH1 R Z:2:-1:-he,she,it,down,up,apart,off\n"
    "transplant:T R AE1 N S P L AE2 N T\n"
    "transport::T R AE1 N S P AO0 R T:1:-1:\n"
    "traverse:T R AH0 V ER1 S\n"
    "upset::AH1 P S EH2 T:-2:-1:+victory,win,an,major,of,big\n"
    "use::Y UW1 Z:0:1:+me,him,them,it,my,your,this,that,both,these,only,up -no,much,good,common,any,little,first,of,for,is\n"
    "uses::Y UW1 Z IH0 Z:2:1:-many,other,several,medical,different,these,of,are,for,common\n"
    "wind:W IH1 N D:W AY1 N D:-3:1:+up,down,through,back,around,its,the\n"
    "wound:W UW1 N D:W AW1 N D:-2:0:+up,down,around,tightly,back,it,through\n";
static const char VERB[] = " to will would can could should may might must shall not cannot i you we they who he she did do does let's please never always also then often usually only now let ", MAYBE[] = " and that which it ", NOUN[] = " a all an another any are as at been being by drug each every first for from good her his in is its last more most my new next no of on one other our own single some such tax the their this very was were with your ",
    OBJECT[] = " a against all an any both down each her him his into it its me my one our the their them these this those through up us your ", END[] = " of is was are were has had will would can and or for , . ? ! ";
SMALL static int listed(const char *list, const char *w) {                  /* is w in a list with separators around every word? */
    size_t n = strlen(w); for (const char *p = list; (p = strstr(p, w)) != NULL; p++) if (p[-1] == ' ' && p[n] == ' ') return 1;
    return 0;
}
SMALL static int ends(const char *w, const char *tail) { size_t n = strlen(w), k = strlen(tail); return n >= k && !strcmp(w + n - k, tail); }
SMALL static int verb_evidence(const char *w2, const char *w1, const char *next) {
    int n = (int)strlen(w1), s = 0, object = listed(OBJECT, next);
    if (listed(MAYBE, w1)) s = 1;
    else if (listed(VERB, w1) || ends(w1, "n't") || ends(w1, "'ll") || ends(w1, "'d")) s = 3;
    else if (listed(NOUN, w1) || ends(w1, "'s")) s = -3;
    else if (ends(w1, "ly") || (n > 3 && ends(w1, "s") && !ends(w1, "ss"))) s = 1;
    if (object) s += *w1 == '.' ? 4 : 2; else if (listed(END, next)) s--;
    if (s > -2 && (!strcmp(w2, "do") || !strcmp(w2, "does") || !strcmp(w2, "did"))) s += 3;
    return s;
}
SMALL static int clue(const char *c, const char *w, const char *kinds) {
    size_t n = strlen(w); char g = 0;
    while (*c && *c != '\n') {
        size_t k; if (strchr("+-=< ", *c)) { if (*c != ' ') g = *c; c++; continue; }
        k = strcspn(c, ", \n"); if (k == n && !strncmp(c, w, n) && strchr(kinds, g)) return g == '+' ? 3 : g == '<' ? -6 : -3;
        c += k; if (*c == ',') c++;
    }
    return 0;
}
/* sounds of w if it is in the table, else NULL; name: the word before looks like a name; capital: w has a capital inside a sentence */
SMALL static const char *variant(const char *w, const char *w2, const char *w1, const char *next, int capital, int name, int *len) {
    size_t n = strlen(w); const char *p = VARIANTS, *other; char *e; int s;
    while ((p = strstr(p, w)) != NULL && !(p[-1] == '\n' && p[n] == ':')) p++;
    if (!p) return NULL;
    p += n + 1; *len = (int)strcspn(p, ":\n"); other = p + *len; if (*other++ == '\n') return p;
    n = strcspn(other, ":"); s = (int)strtol(other + n + 1, &e, 10); s += (int)strtol(e + 1, &e, 10) * verb_evidence(w2, w1, next); e++;
    s += clue(e, w1, "+-=") + clue(e, next, "+-") + clue(e, w2, "<") + (capital ? clue(e, "^", "+") : 0) + (name ? clue(e, "@", "=") : 0);
    if (s > 0) { *len = (int)n; return other; }
    return *len ? p : NULL;
}

/* ---------------------------------------------------------------- text -> phonemes */
static const char LETTER[] = "EY1,B IY1,S IY1,D IY1,IY1,EH1 F,JH IY1,EY1 CH,AY1,JH EY1,K EY1,EH1 L,EH1 M,EH1 N,OW1,P IY1,K Y UW1,AA1 R,EH1 S,T IY1,Y UW1,V IY1,D AH1 B AH0 L Y UW0,EH1 K S,W AY1,Z IY1,";
static const char CAPS[] = " US USA UK EU UN AI CEO CIA FBI IRS ATM API URL IQ ID UFO OK IBM ";
typedef struct { int at, n; } Word;                                   /* n = 0: punctuation */
static int is_alpha(int c) { return lower(c) >= 'a' && lower(c) <= 'z'; }
SMALL static void word_at(const Str *t, const Word *v, int count, int i, char w[32]) {   /* lower case, last 31 letters; a full stop outside the text */
    int n, k; if (i < 0 || i >= count) { strcpy(w, "."); return; }
    n = v[i].n ? v[i].n : 1; k = imin(n, 31); for (int j = 0; j < k; j++) w[j] = (char)lower(t->s[v[i].at + n - k + j]); w[k] = 0;
}
SMALL static Codes text_to_phonemes(const char *text) {
    Codes out = { NULL, 0, 0 }; Str t = normalize(text); int shout = 1, count = 0; Word *v = alloc((size_t)t.n + 1, sizeof *v);
    for (int i = 0; i < t.n; i++) if (t.s[i] >= 'a' && t.s[i] <= 'z') shout = 0;
    for (int i = 0, j; i < t.n; i = j) {
        char c = t.s[i]; int a = i, z; j = i + 1;
        if (c == ',' || c == '.' || c == '?' || c == '!') { v[count].at = i; v[count++].n = 0; continue; }
        if (!is_alpha(c) && c != '\'') continue;
        while (j < t.n && (is_alpha(t.s[j]) || t.s[j] == '\'')) j++;
        z = j; while (a < z && t.s[a] == '\'') a++;
        while (z > a && t.s[z - 1] == '\'') z--;
        if (z > a) { v[count].at = a; v[count++].n = z - a; }
    }
    for (int i = 0; i < count; i++) {
        const char *o = t.s + v[i].at, *p; int n = v[i].n, up = 1, vow = 0, len;
        if (!n) { int l = out.n ? out.v[out.n - 1] : -','; if (l >= 0 || l == -' ') push(&out, -*o); continue; }
        char *w = alloc((size_t)n + 1, 1), key[8] = " ", w1[32], w2[32], next[32];
        for (int k = 0; k < n; k++) { char x = o[k]; if (x >= 'a' && x <= 'z') up = 0; if (strchr("AEIOUY", x)) vow = 1; w[k] = (char)lower(x); }
        if (n < 6) { memcpy(key + 1, o, (size_t)n); key[n + 1] = ' '; }
        int spell = (n == 1 && w[0] != 'a') || (up && !shout && n < 6 && (!vow || strstr(CAPS, key)));
        word_at(&t, v, count, i - 1, w1); word_at(&t, v, count, i - 2, w2); word_at(&t, v, count, i + 1, next);
        int capital = *o < 'a' && is_alpha(*w1), last = (int)strlen(w1) - 1;
        int name = i > 0 && v[i - 1].n && t.s[v[i - 1].at] < 'a' && !strchr("sy", w1[last]) && !listed(VERB, w1) && !listed(NOUN, w1);
        if (out.n) push(&out, -' ');
        if (spell && !(n == 1 && *o == 'I')) { for (int k = 0; k < n; k++) if (w[k] != '\'') { p = LETTER; for (int q = 'a'; q < w[k]; q++) p = strchr(p, ',') + 1; push_phones(&out, p, (int)strcspn(p, ",")); } }
        else if ((p = variant(w, w2, w1, next, capital, name, &len)) != NULL) push_phones(&out, p, len);
        else pronounce(w, n, &out);
        free(w);
    }
    free(v); free(t.s); return out;
}

/* ---------------------------------------------------------------- public interface */
/* text -> malloc'ed mono samples at 24 kHz in [-1, 1]; voice 0..3 = a, b, c, old */
float *tts_speak(const char *text, int voice, int *count) {
    if (!Exc) { load_tables(); load_pronunciation(); }
    Codes c = text_to_phonemes(text); int n; Seg *s = segments(&c, &n); Track t = make_track(s, n, VOICES + voice); float *y = decode(&t, VOICES + voice, count);
    free(c.v); free(s); free(t.f0); free(t.q); free(t.bap); free(t.voiced); return y;
}

#ifndef TTS_NO_MAIN
static unsigned char *put(unsigned char *p, unsigned v, int bytes) { while (bytes--) { *p++ = (unsigned char)(v & 255); v >>= 8; } return p; }
SMALL static void print_phonemes(const char *text) {
    if (!Exc) { load_tables(); load_pronunciation(); }
    Codes c = text_to_phonemes(text);
    for (int i = 0; i < c.n; i++) { int v = c.v[i]; if (i) putchar(' '); if (v == -' ') putchar('|'); else if (v < 0) putchar(-v); else { fputs(NAME[v & 63], stdout); if (pa(v & 63, 0) == 7) putchar('0' + (v >> 6)); } }
    putchar('\n'); free(c.v);
}
/* long texts are spoken in pieces of a few sentences: returns the length of the next piece */
SMALL static int next_piece(const char *t) {
    int n = (int)strlen(t), space = 0, k; if (n <= 400) return n;
    for (int i = 1; i < n; i++) {
        if (i > 1200) return space ? space : i;
        if (!is_space((unsigned char)t[i])) continue;
        space = i; if (i < 200) continue;
        if (strchr("?!\n", t[i - 1])) return i;
        if (t[i - 1] != '.') continue;
        for (k = i - 1; k > 0 && is_word((unsigned char)t[k - 1]); k--) { }
        int len = i - 1 - k, skip; if (len > 2 && !lookup(ABBR, t + k, len, &skip)) return i;      /* not after "Dr." or "J." */
    }
    return n;
}
/* speaks piece by piece; the size in the header is filled in at the end, or everything is kept until then if the output can't go back (a pipe) */
SMALL static int write_wav(const char *path, const char *text, int voice) {
    FILE *f = strcmp(path, "-") ? fopen(path, "wb") : stdout; unsigned char head[44] = { 0 }, *w = NULL, *p; size_t n = 0; int m, bad = 0;
    if (!f) { perror(path); return 1; }
    int keep = f == stdout || fseek(f, 0, SEEK_SET); if (!keep) bad = fwrite(head, 1, 44, f) != 44;
    do {
        int k = next_piece(text); char *piece = alloc((size_t)k + 1, 1); memcpy(piece, text, (size_t)k); text += k;
        float *y = tts_speak(piece, voice, &m); free(piece); w = grow(w, (n * (size_t)keep + (size_t)m) * 2); p = w + n * (size_t)keep * 2;
        for (int i = 0; i < m; i++) p = put(p, (unsigned)(int)rint(y[i] * 32767.), 2);
        free(y); n += (size_t)m; if (!keep) bad |= fwrite(w, 2, (size_t)m, f) != (size_t)m;
        while (is_space((unsigned char)*text)) text++;
    } while (*text);
    unsigned b = (unsigned)n * 2; const unsigned fields[11] = { 0x46464952, 36 + b, 0x45564157, 0x20746D66, 16, 0x10001, SR, SR * 2, 0x100002, 0x61746164, b };   /* "RIFF" size "WAVE" "fmt " 16, 1 channel PCM, rates, 16 bit, "data" size */
    p = head; for (int i = 0; i < 11; i++) p = put(p, fields[i], 4);
    if (!keep) bad |= fseek(f, 0, SEEK_SET) != 0;
    bad |= fwrite(head, 1, 44, f) != 44; if (keep) bad |= fwrite(w, 2, n, f) != n;
    free(w); bad |= f != stdout ? fclose(f) : fflush(f); if (bad) perror(path);
    return bad != 0;
}
SMALL int main(int argc, char **argv) {
    const char *out = "out.wav", *text = NULL; int voice = 2, phon = 0; Str in = { NULL, 0, 0 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "-v") && i + 1 < argc) { char c = argv[++i][0]; voice = c == 'a' ? 0 : c == 'b' ? 1 : c == 'c' ? 2 : c == 'o' ? 3 : -1; if (voice < 0) { fprintf(stderr, "voices: a b c old\n"); return 2; } }
        else if (!strcmp(argv[i], "-p")) phon = 1;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { puts("usage: tts [-v a|b|c|old] [-o out.wav|-] [-p] [\"text\"]   (standard voice: c; no text: read stdin; -p: print phonemes, one line per input line)"); return 0; }
        else text = argv[i];
    }
    if (!text) { char b[4096]; size_t k; adds(&in, ""); while ((k = fread(b, 1, sizeof b, stdin)) > 0) for (size_t i = 0; i < k; i++) if (b[i]) add(&in, b + i, 1); text = in.s; }
    if (phon) { if (!in.s) print_phonemes(text); else for (char *p = in.s, *e; *p; p = e) { e = p + strcspn(p, "\n"); if (*e) *e++ = 0; print_phonemes(p); } free(in.s); return 0; }
    int bad = write_wav(out, text, voice); free(in.s); return bad;
}
#endif
