// The a64 differential test's runner (bare metal, QEMU -M virt): every function of a batch runs from the same random states once
// as gcc's code from the recompiler's C and once as the AArch64 backend's assembly; their CPU structs, guest memory and the calls
// they make (with what the CPU struct holds at each) must be the same.
//
// Guest memory: g_mem's 512 MB (and the spare 64 KB above it, GADDR in cpu.h) are mapped by the MMU onto 64 KB of RAM over and
// over, so a case can set all of it and compare all of it. Callees are stubs that note the call and change what a callee may
// (r0-r3, r12, s0-s3, the flags in the CPU, and stale values in the rest), from the case's seed alone.
#include <setjmp.h>
#include <string.h>
#include "cpu.h"

typedef struct {
    u32 addr;
    GuestFn cf, af;
    u32 flags;  // bit 0: the function hands flags back (its final c->nf..vf count)
    const u32 *flags_in;  // (callee, the flags that mean something at a call to it: N<<3 | Z<<2 | C<<1 | V) pairs, then 0, 0
} Test;
extern const Test tests[];
extern const u32 test_count;

void semi_write0(const char *s);

#define GUEST_PHYS 0x50000000ul
#define STRAY_PHYS 0x50010000ul
#define WINDOW 0x10000u
extern u64 l1_table[512], l2_guest[512], l3_alias[512], l3_stray[512];

void mmu_tables(void) {
    for (int k = 0; k < 512; k++)
        l1_table[k] = l2_guest[k] = l3_alias[k] = l3_stray[k] = 0;
    l1_table[0] = 0x00000000ul | (1 << 10) | (0 << 2) | 1;            // devices
    l1_table[1] = 0x40000000ul | (1 << 10) | (3 << 8) | (1 << 2) | 1;  // RAM
    l1_table[2] = 0x80000000ul | (1 << 10) | (3 << 8) | (1 << 2) | 1;
    l1_table[4] = (u64)l2_guest | 3;                                   // the guest at 0x100000000
    for (int k = 0; k < 256; k++)
        l2_guest[k] = (u64)l3_alias | 3;
    l2_guest[256] = (u64)l3_stray | 3;
    for (int k = 0; k < 512; k++) {
        l3_alias[k] = (GUEST_PHYS + (k % 16) * 4096ul) | (1 << 10) | (3 << 8) | (1 << 2) | 3;
        l3_stray[k] = (STRAY_PHYS + (k % 16) * 4096ul) | (1 << 10) | (3 << 8) | (1 << 2) | 3;
    }
}

u8 *g_mem = (u8 *)0x100000000ul;

static void hex64(char *o, u64 v) {
    for (int k = 15; k >= 0; k--, v >>= 4)
        o[k] = "0123456789abcdef"[v & 15];
}

void fault_report(u64 esr, u64 elr, u64 far) {  // (from start.S, with the MMU in whatever state it was)
    static char line[] = "DONE FAULT esr ................ elr ................ far ................\n";
    hex64(line + 15, esr);
    hex64(line + 36, elr);
    hex64(line + 57, far);
    semi_write0(line);
}
volatile u32 rt_preempt_flag = 1;  // every backward branch asks: that is how a case that loops is stopped

typedef struct {
    u32 kind, id, entry, pc, pad, qf, ge, fpscr, nzcv, cmp_flags;
    u32 r[16];
    u32 s[32];
} Ev;
#define MAXEV 48
static Ev ev_ref[MAXEV], ev_run[MAXEV];
static Ev *evs;
static int nev, npre;
static u32 seed;
static jmp_buf stop;
static CPU ref_cpu;
static u8 ref_mem[2 * WINDOW];
static int ref_nev, ref_stopped;

static u32 hash(u32 a, u32 b) {
    u32 h = a * 0x9e3779b1u ^ (b + 0x7f4a7c15u);
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    return h;
}

static void note(CPU *c, u32 kind, u32 id, u32 entry, u32 cmp_flags) {
    if (nev < MAXEV) {
        Ev *e = &evs[nev];
        e->kind = kind; e->id = id; e->entry = entry; e->pc = c->pc; e->pad = c->pad;
        e->qf = c->qf; e->ge = c->ge; e->fpscr = c->fpscr;
        e->nzcv = c->nf << 3 | c->zf << 2 | c->cf << 1 | c->vf;
        e->cmp_flags = cmp_flags;
        memcpy(e->r, c->r, sizeof e->r);
        memcpy(e->s, c->s, sizeof e->s);
    }
    nev++;
    if (nev > 400)
        longjmp(stop, 1);
}

// what any callee may leave: results in r0-r3, r12 and s0-s3, flags (for the callers that read them), stale values elsewhere
static void callee_leaves(CPU *c, int ret_ok) {
    u32 k = hash(seed, nev);
    for (int r = 0; r < 16; r++)
        if (r != 13 && r != 14 && r != 15)
            c->r[r] = hash(k, r);
    for (int v = 0; v < 32; v++)
        c->s[v] = U2F(hash(k, 100 + v) & 0xc7ffffffu);
    c->nf = k & 1; c->zf = (k >> 1) & 1; c->cf = (k >> 2) & 1; c->vf = (k >> 3) & 1;
    c->pc = ret_ok && (k >> 8) % 8 ? c->r[14] : hash(k, 77);
}

static const Test *cur;

void stub_call(CPU *c, u32 id, u32 entry) {
    u32 mask = 0;
    for (const u32 *p = cur->flags_in; p[0]; p += 2)
        if (p[0] == id)
            mask = p[1];
    note(c, 1, id, entry, mask);
    callee_leaves(c, 1);
}

void rt_dispatch(CPU *c, u32 unused) {
    note(c, 2, 0, unused, 0);
    callee_leaves(c, 1);
}

void rt_svc(CPU *c, u32 imm) {
    note(c, 3, imm, 0, 0);
    u32 k = hash(seed, nev + 1000);
    c->r[0] = hash(k, 0); c->r[1] = hash(k, 1); c->r[2] = hash(k, 2); c->r[5] = hash(k, 5);
}

void rt_undefined(CPU *c, u32 addr, u32 word) { note(c, 4, addr, word, 0); }

void rt_preempt(CPU *c) {
    note(c, 5, 0, 0, 0);
    if (++npre > 40)
        longjmp(stop, 1);
}

void rt_jmp_tail(CPU *c, void (*fn)(CPU *, u32)) {
    note(c, 6, 0, 0, 0);
    fn(c, 0x80000000u);
}

void rt_probe(CPU *c, u32 a) { (void)c; (void)a; }

static CPU cpu;

static void setup(u32 s) {
    u32 *m = (u32 *)(GUEST_PHYS);
    u32 x = s * 2654435761u + 1;
    for (u32 k = 0; k < 2 * WINDOW / 4; k++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        m[k] = x;
#ifdef SAFE_HI  // (--safe-range: some words are addresses in the build's safe range, for the calls through a register into it)
        if ((k & 7) == 0)
            m[k] = (SAFE_LO + x % (SAFE_HI - SAFE_LO)) & ~3u;
#endif
    }
    memset(&cpu, 0, sizeof cpu);
    for (int r = 0; r < 16; r++) {
        u32 h = hash(s, r), v;
        switch (h & 7) {
        case 0: v = h >> 28; break;                  // small
        case 1: v = (h >> 8) & 0xff; break;
        case 2: v = -(h >> 29); break;               // small negative
        case 3: v = 0x80000000u ^ (h >> 30); break;  // near the sign
        default: v = hash(h, 9); break;
        }
#ifdef SAFE_HI
        if (((h >> 24) & 3) == 0)
            v = (SAFE_LO + hash(h, 11) % (SAFE_HI - SAFE_LO)) & ~3u;
#endif
        cpu.r[r] = v;
    }
    u32 h = hash(s, 50);
    cpu.nf = h & 1; cpu.zf = (h >> 1) & 1; cpu.cf = (h >> 2) & 1; cpu.vf = (h >> 3) & 1;
    cpu.qf = (h >> 4) & 1; cpu.ge = (h >> 5) & 15;
    cpu.fpscr = h & 0xf0c00000u;
    cpu.pc = hash(s, 51); cpu.pad = hash(s, 52); cpu.tls = hash(s, 53);
    for (int v = 0; v < 32; v++) {
        u32 b = hash(s, 60 + v);
        switch (b & 7) {
        case 0: cpu.s[v] = (float)(s32)(b >> 20) - 1000.0f; break;
        case 1: cpu.s[v] = (float)(b >> 8) / 256.0f; break;
        case 2: cpu.s[v] = U2F(b & 0x807fffffu); break;  // denormal / zero
        default: cpu.s[v] = U2F(b & 0xc7ffffffu); break;
        }
    }
}

static u32 run(GuestFn f, u32 s, Ev *log) {
    setup(s);
    seed = s;
    evs = log;
    nev = npre = 0;
    u32 entry = hash(s, 99) & 1 ? 0x80000000u : 0;
    if (!setjmp(stop))
        f(&cpu, entry);
    else
        return 1;
    return 0;
}

static char out[256];
static int at;
static void put(const char *s) { while (*s && at < 250) out[at++] = *s++; }
static void hex(u32 v) {
    char b[9];
    for (int k = 0; k < 8; k++) b[k] = "0123456789abcdef"[(v >> (28 - 4 * k)) & 15];
    b[8] = 0;
    put(b);
}
static void flush(void) { out[at++] = '\n'; out[at] = 0; semi_write0(out); at = 0; }

static int same_f(u32 a, u32 b) {
    if (a == b) return 1;
    return (a & 0x7f800000u) == 0x7f800000u && (a & 0x7fffffu) && (b & 0x7f800000u) == 0x7f800000u && (b & 0x7fffffu);  // both NaN
}

static int diff(const Test *t, u32 s, const char *what, u32 a, u32 b) {
    put("DIFF "); hex(t->addr); put(" seed "); hex(s); put(" "); put(what); put(" c="); hex(a); put(" a="); hex(b);
    flush();
    return 1;
}

static int compare_ev(const Test *t, u32 s, int k, Ev *a, Ev *b) {
    char w[32];
    const char *p = "event ";
    int n = 0;
    while (*p) w[n++] = *p++;
    w[n++] = '0' + k / 10; w[n++] = '0' + k % 10; w[n++] = ' '; w[n] = 0;
#define EQ(f, name) if (a->f != b->f) { strcpy(w + n, name); return diff(t, s, w, a->f, b->f); }
    EQ(kind, "kind")
    if (a->kind == 5) {  // the preempt check: the C stores pc alone there (qf, ge and fpscr are the asm's in memory always)
        EQ(pc, "pc")
        return 0;
    }
    EQ(id, "id") EQ(entry, "entry") EQ(pc, "pc") EQ(pad, "pad") EQ(qf, "qf") EQ(ge, "ge") EQ(fpscr, "fpscr")
    if ((a->nzcv ^ b->nzcv) & a->cmp_flags) { strcpy(w + n, "nzcv"); return diff(t, s, w, a->nzcv, b->nzcv); }
    for (int r = 0; r < 16; r++)
        if (a->r[r] != b->r[r]) { strcpy(w + n, "r  "); w[n + 1] = "0123456789abcdef"[r]; return diff(t, s, w, a->r[r], b->r[r]); }
    for (int v = 0; v < 32; v++)
        if (!same_f(a->s[v], b->s[v])) { strcpy(w + n, "s  "); w[n + 1] = '0' + v / 10; w[n + 2] = '0' + v % 10; return diff(t, s, w, a->s[v], b->s[v]); }
    return 0;
#undef EQ
}

int main(void) {
    int bad = 0, cases = 0, stops = 0;
    const int per = 12;
    for (u32 k = 0; k < test_count; k++) {
        const Test *t = cur = &tests[k];
        int failed = 0;
        for (int n = 0; n < per && !failed; n++) {
            u32 s = hash(t->addr, n);
            int st = run(t->cf, s, ev_ref);
            ref_cpu = cpu;
            ref_nev = nev;
            ref_stopped = st;
            memcpy(ref_mem, (void *)GUEST_PHYS, sizeof ref_mem);
            int st2 = run(t->af, s, ev_run);
            cases++;
            stops += st;
            if (st != st2) { failed = diff(t, s, "stopped", st, st2); break; }
            if (ref_nev != nev) { failed = diff(t, s, "events", ref_nev, nev); break; }
            for (int e = 0; e < nev && e < MAXEV && !failed; e++)
                failed = compare_ev(t, s, e, &ev_ref[e], &ev_run[e]);
            if (failed) break;
            for (int r = 0; r < 16 && !failed; r++)
                if (ref_cpu.r[r] != cpu.r[r]) { char w[] = "r  "; w[1] = "0123456789abcdef"[r]; failed = diff(t, s, w, ref_cpu.r[r], cpu.r[r]); }
            for (int v = 0; v < 32 && !failed; v++)
                if (!same_f(F2U(ref_cpu.s[v]), F2U(cpu.s[v]))) { char w[] = "s  "; w[1] = '0' + v / 10; w[2] = '0' + v % 10; failed = diff(t, s, w, F2U(ref_cpu.s[v]), F2U(cpu.s[v])); }
            // (a case stopped at a preempt check: the C's qf, ge and fpscr in c are those of its last sync, so they aren't compared)
            if (!failed && ref_cpu.pc != cpu.pc) failed = diff(t, s, "pc", ref_cpu.pc, cpu.pc);
            if (!failed && ref_cpu.pad != cpu.pad) failed = diff(t, s, "pad", ref_cpu.pad, cpu.pad);
            if (!failed && !st && ref_cpu.qf != cpu.qf) failed = diff(t, s, "qf", ref_cpu.qf, cpu.qf);
            if (!failed && !st && ref_cpu.ge != cpu.ge) failed = diff(t, s, "ge", ref_cpu.ge, cpu.ge);
            if (!failed && !st && ref_cpu.fpscr != cpu.fpscr) failed = diff(t, s, "fpscr", ref_cpu.fpscr, cpu.fpscr);
            if (!failed && (t->flags & 1) && !st) {
                u32 fa = ref_cpu.nf << 3 | ref_cpu.zf << 2 | ref_cpu.cf << 1 | ref_cpu.vf, fb = cpu.nf << 3 | cpu.zf << 2 | cpu.cf << 1 | cpu.vf;
                if (fa != fb) failed = diff(t, s, "nzcv", fa, fb);
            }
            if (!failed && memcmp(ref_mem, (void *)GUEST_PHYS, sizeof ref_mem)) {
                // (two NaNs count as the same: which operand's NaN a float operation hands on is gcc's choice in the C, as it may
                // swap a multiply's or an add's operands, and the WiiU's in the assembly)
                u32 *x = (u32 *)ref_mem, *y = (u32 *)GUEST_PHYS;
                u32 o = 0, n = sizeof ref_mem / 4;
                while (o < n && same_f(x[o], y[o])) o++;
                if (o < n) {
                    char w[] = "memory at ........";
                    for (int q = 0; q < 8; q++) w[10 + q] = "0123456789abcdef"[(o * 4 >> (28 - 4 * q)) & 15];
                    failed = diff(t, s, w, x[o], y[o]);
                }
            }
        }
        bad += failed;
    }
    put("DONE functions "); hex(test_count); put(" failed "); hex(bad); put(" cases "); hex(cases); put(" stopped "); hex(stops);
    flush();
    return bad ? 1 : 0;
}
