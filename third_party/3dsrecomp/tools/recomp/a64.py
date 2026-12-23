"""Direct AArch64 backend (experimental): a guest function as AArch64 assembly instead of C, for devkitA64's `as`.

The function keeps the C's contract exactly: `void f_XXXXXXXX(CPU *c, u32 entry)` under AAPCS64, reading and writing the CPU
struct at the same points the C does (gen.py's SO/SI/SOC/SIC/SOR), so asm and C functions call each other freely and a build
can mix both. A function using anything not lowered here raises Unsupported and is written as C, as before.

Fixed register map:
  x19 CPU *c            x20 guest memory base (g_mem)
  w21-w28 guest r4-r11  w29 guest r13          (callee-saved on the host: they live through calls, as the C's locals do)
  w9-w12 guest r0-r3    w13 guest r12  w14 guest r14   w15 tpc   (caller-saved: the C protocol reloads r0-r3, r12 after a call;
                                                                    r14 is kept in the frame across it)
  w0-w8, w16, w17       scratch (x16/x17 never across a branch to another function: the linker's veneers use them)
The guest's N Z C V live in the host's NZCV: AArch64 sets them as ARM32 does for add, subtract and compare (C is "no borrow"
on both), and the condition codes 0-13 mean the same. Where an instruction must use the host flags for its own work while
guest flags are live, it saves and restores them (mrs/msr). Flag liveness (flags.py) says which flags each instruction must
produce, as it says which assignments the C keeps.

Memory goes through GADDR as in cpu.h (Switch: an address at or above 0x20000000 lands in 32 KB at 0x20000000): the fast
path tests the address's top three bits with cbnz (no flags touched) and a cold stub at the function's end clamps it.
"""
from .ins import B, CALL, ICALL, JMP, SVC, UDF, OP
from . import flags as F
from .flags import NF, ZF, CF, VF, ALL
from . import arm


class Unsupported(Exception):
    pass


GR = {0: 'w9', 1: 'w10', 2: 'w11', 3: 'w12', 4: 'w21', 5: 'w22', 6: 'w23', 7: 'w24', 8: 'w25', 9: 'w26', 10: 'w27', 11: 'w28',
      12: 'w13', 13: 'w29', 14: 'w14', 15: 'w15'}  # (15: tpc, what a write to pc goes to)
TPC = 'w15'
CALLEE = ((19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30))  # pairs saved in the frame, at 16 * index
HOST_OF = {4: 21, 5: 22, 6: 23, 7: 24, 8: 25, 9: 26, 10: 27, 11: 28, 13: 29}
# CPU struct (runtime/cpu.h)
O_R, O_NF, O_ZF, O_CF, O_VF, O_QF, O_GE, O_FPSCR, O_PC, O_S, O_TLS, O_PAD = 0, 64, 68, 72, 76, 80, 84, 88, 92, 96, 224, 228
# frame: callee-saved pairs at 0..95, then
F_LR0, F_R14, F_NZCV, F_PFLAG, F_SPILL, F_DSAVE, F_VSPILL = 96, 100, 104, 112, 120, 160, 224
FRAME = 352
# guest VFP registers: given host registers per function (Fn.alloc_vfp), v0-v2 kept as temporaries
FP_CALLEE = list(range(8, 16))                       # (low 64 bits callee-saved: what lives through a call)
FP_CALLER = list(range(3, 8)) + list(range(16, 32))
COND = ['eq', 'ne', 'hs', 'lo', 'mi', 'pl', 'vs', 'vc', 'hi', 'ls', 'ge', 'lt', 'gt', 'le']


def x(w):
    return 'x' + w[1:]


def is_bitmask(v):
    """whether v (32 bits) is an AArch64 logical immediate"""
    v &= 0xFFFFFFFF
    if v in (0, 0xFFFFFFFF):
        return False
    for e in (2, 4, 8, 16, 32):
        m = (1 << e) - 1
        p = v & m
        if all(((v >> k) & m) == p for k in range(0, 32, e)):
            # p must be a rotated run of ones within e bits
            for r in range(e):
                q = ((p >> r) | (p << (e - r))) & m
                if q and (q & (q + 1)) == 0:
                    return True
            return False
    return False


def add_imm_ok(v):
    return 0 <= v < 4096 or (v & 0xFFF == 0 and 0 <= v >> 12 < 4096)


class Fn:
    """one function's lowering"""

    def __init__(self, em, key, insts, addrs, fr):
        self.em, self.an = em, em.an
        self.key, self.insts, self.addrs = key, insts, addrs
        self.th, self.start = key & 1, key & ~1
        self.fr = fr  # gen.Emitter.frame_facts
        self.name = 'f_%08x' % self.start
        self.out = []
        self.cold = []
        self.nlab = 0
        self.lo = {}
        self.uses_mem = False
        self.calls = False
        self.back_edges = False
        self.stats = {}
        self.undefined = []
        self.hs = {}  # guest S register -> host v register number

    # ------------------------------------------------------------ text
    def e(self, s):
        self.out.append('\t' + s)

    def label(self):
        self.nlab += 1
        return '.L%s_%d' % (self.name[2:], self.nlab)

    def L(self, a):
        return '.L%s_a%x' % (self.name[2:], a)

    def mov_imm(self, r, v):
        v &= 0xFFFFFFFF
        if v < 0x10000:
            self.e('movz %s, #0x%x' % (r, v))
        elif v & 0xFFFF == 0:
            self.e('movz %s, #0x%x, lsl #16' % (r, v >> 16))
        elif (~v & 0xFFFFFFFF) < 0x10000:
            self.e('movn %s, #0x%x' % (r, ~v & 0xFFFF))
        elif (~v & 0xFFFF) == 0:
            self.e('movn %s, #0x%x, lsl #16' % (r, (~v >> 16) & 0xFFFF))
        elif is_bitmask(v):
            self.e('orr %s, wzr, #0x%x' % (r, v))
        else:
            self.e('movz %s, #0x%x' % (r, v & 0xFFFF))
            self.e('movk %s, #0x%x, lsl #16' % (r, v >> 16))

    def pcval(self, i, extra=0):
        return ((i.addr & ~3) + 8 + extra) & 0xFFFFFFFF

    def src(self, i, n, tmp, extra=0):
        """a host register holding guest register n's value (pc: its value in tmp)"""
        if n == 15:
            v = self.pcval(i, extra)
            if v == 0:
                return 'wzr'
            self.mov_imm(tmp, v)
            return tmp
        return GR[n]

    def dst(self, n):
        return GR[n]  # 15: tpc

    def wset(self, n, s):
        """guest register n = host register s"""
        d = self.dst(n)
        if d != s:
            self.e('mov %s, %s' % (d, s))

    # ------------------------------------------------------------ flags
    def flags_store(self):
        for o, cc in ((O_NF, 'mi'), (O_ZF, 'eq'), (O_CF, 'hs'), (O_VF, 'vs')):
            self.e('cset w16, %s' % cc)
            self.e('str w16, [x19, #%d]' % o)

    def flags_load(self):
        self.e('ldp w16, w17, [x19, #%d]' % O_NF)
        self.e('lsl w16, w16, #31')
        self.e('orr w16, w16, w17, lsl #30')
        self.e('ldp w17, w8, [x19, #%d]' % O_CF)
        self.e('orr w16, w16, w17, lsl #29')
        self.e('orr w16, w16, w8, lsl #28')
        self.e('msr nzcv, x16')

    def merge_flags(self, res, live, carry, wide=False):
        """flags from a logical result: N, Z from res; C from carry (None: unchanged, int: constant, str: a 0/1 register); V unchanged.
        Only the live ones matter."""
        if not live & (NF | ZF) and not (live & CF and carry is not None):
            return  # (what is live is left as it was)
        keep = 0
        if live & CF and carry is None:
            keep |= 0x20000000
        if live & VF:
            keep |= 0x10000000
        if not keep and not (live & CF):
            self.e('tst %s, %s' % ((x(res), x(res)) if wide else (res, res)))
            return
        if keep:
            self.e('mrs x8, nzcv')
        self.e('tst %s, %s' % ((x(res), x(res)) if wide else (res, res)))
        self.e('mrs x7, nzcv')
        if keep:
            self.e('and w8, w8, #0x%x' % keep)
            self.e('orr w7, w7, w8')
        if live & CF and carry is not None:
            if isinstance(carry, int):
                if carry:
                    self.e('orr w7, w7, #0x20000000')
            else:
                self.e('orr w7, w7, %s, lsl #29' % carry)
        self.e('msr nzcv, x7')

    # ------------------------------------------------------------ memory
    def access(self, op, data, addr):
        """one load or store: data register, guest address register"""
        self.uses_mem = True
        back = self.label()
        cold = self.label()
        self.e('lsr w8, %s, #29' % addr)
        self.e('cbnz w8, %s' % cold)
        self.e('%s %s, [x20, %s, uxtw]' % (op, data, addr))
        self.out.append(back + ':')
        self.cold += [cold + ':', '\tand w8, %s, #0x7ff0' % addr, '\torr w8, w8, #0x20000000',
                      '\t%s %s, [x20, x8]' % (op, data), '\tb ' + back]

    def multi(self, ops, base, n):
        """n consecutive words at the guest address in base (not w17, w8, w7): ops[k] = (op, data register) for the word at 4 * k"""
        self.uses_mem = True
        back = self.label()
        cold = self.label()
        if n > 1:
            self.e('add w17, %s, #%d' % (base, 4 * (n - 1)))
            self.e('orr w17, w17, %s' % base)
            self.e('lsr w8, w17, #29')
        else:
            self.e('lsr w8, %s, #29' % base)
        self.e('cbnz w8, %s' % cold)
        self.e('add x17, x20, %s, uxtw' % base)
        k = 0
        while k < n:
            op, d = ops[k]
            if k + 1 < n and ops[k + 1][0] == op and op in ('ldr', 'str') and d != ops[k + 1][1] and 4 * k <= 252:
                self.e('%sp %s, %s, [x17, #%d]' % (op[:2], d, ops[k + 1][1], 4 * k))
                k += 2
            else:
                self.e('%s %s, [x17, #%d]' % (op, d, 4 * k))
                k += 1
        self.out.append(back + ':')
        c = [cold + ':']
        for k, (op, d) in enumerate(ops):
            c += ['\tadd w17, %s, #%d' % (base, 4 * k), '\tlsr w7, w17, #29', '\tcbz w7, 1f', '\tand w17, w17, #0x7ff0',
                  '\torr w17, w17, #0x20000000', '1:', '\t%s %s, [x20, x17]' % (op, d)]
        self.cold += c + ['\tb ' + back]

    # ------------------------------------------------------------ operand 2 of data processing
    def shifted(self, i, rm, t, n, out, want_c, extra=0):
        """value of `rm <t> #n` (ARM's immediate shift encoding) in a register; with want_c the carry out in w17 (None if unchanged)"""
        xr = self.src(i, rm, 'w6', extra)
        carry = None
        if t == 0:
            if n == 0:
                return xr, None
            if want_c:
                self.e('ubfx w17, %s, #%d, #1' % (xr, 32 - n))
                carry = 'w17'
            self.e('lsl %s, %s, #%d' % (out, xr, n))
        elif t == 1:
            if want_c:
                self.e('ubfx w17, %s, #%d, #1' % (xr, (n - 1) if n else 31))
                carry = 'w17'
            if n == 0:
                return 'wzr', carry
            self.e('lsr %s, %s, #%d' % (out, xr, n))
        elif t == 2:
            if want_c:
                self.e('ubfx w17, %s, #%d, #1' % (xr, (n - 1) if n else 31))
                carry = 'w17'
            self.e('asr %s, %s, #%d' % (out, xr, n or 31))
        else:
            if n == 0:  # RRX
                self.e('cset w8, hs')
                if want_c:
                    self.e('and w17, %s, #1' % xr)
                    carry = 'w17'
                self.e('extr %s, w8, %s, #1' % (out, xr))
            else:
                if want_c:
                    self.e('ubfx w17, %s, #%d, #1' % (xr, n - 1))
                    carry = 'w17'
                self.e('ror %s, %s, #%d' % (out, xr, n))
        return out, carry

    def regshift(self, i, rm, t, rs, out, want_c, live):
        """value of `rm <t> rs` (amount rs & 0xff) in out; with want_c the carry out in w17 (the old C when the amount is 0)"""
        xr = self.src(i, rm, 'w6', 4)
        sr = self.src(i, rs, 'w5', 4)
        save = live or want_c  # the compares below use the host flags
        if save:
            self.e('mrs x7, nzcv')
        self.e('and w4, %s, #0xff' % sr)
        if want_c:
            self.e('ubfx w17, w7, #29, #1')  # (the old C, for an amount of 0)
        if t == 0:
            self.e('lsl %s, %s, x4' % (x('w3'), x(xr)))  # (64 bits: amounts 32-63 give 0 in the low half)
            if want_c:
                # carry = bit 32 - a of x for 1 <= a <= 32, 0 above, unchanged at 0
                self.e('neg w2, w4')
                self.e('add w2, w2, #32')
                self.e('lsr w2, %s, w2' % xr)
                self.e('and w2, w2, #1')
                self.e('cmp w4, #32')
                self.e('csel w2, w2, wzr, ls')
                self.e('cmp w4, #0')
                self.e('csel w17, w17, w2, eq')
            self.e('cmp w4, #63')
            self.e('csel %s, w3, wzr, ls' % out)
        elif t == 1:
            self.e('lsr %s, %s, x4' % (x('w3'), x(xr)))
            if want_c:
                self.e('sub w2, w4, #1')
                self.e('lsr x2, %s, x2' % x(xr))
                self.e('and w2, w2, #1')
                self.e('cmp w4, #32')
                self.e('csel w2, w2, wzr, ls')
                self.e('cmp w4, #0')
                self.e('csel w17, w17, w2, eq')
            self.e('cmp w4, #63')
            self.e('csel %s, w3, wzr, ls' % out)
        elif t == 2:
            self.e('mov w3, #31')
            self.e('cmp w4, #31')
            self.e('csel w3, w4, w3, ls')
            if want_c:
                self.e('sub w2, w3, #1')
                self.e('cmp w4, #32')
                self.e('csel w2, w2, w3, lo')  # (32 and above: bit 31)
                self.e('asr w2, %s, w2' % xr)
                self.e('and w2, w2, #1')
                self.e('cmp w4, #0')
                self.e('csel w17, w17, w2, eq')
            self.e('asr %s, %s, w3' % (out, xr))
        else:
            if want_c:
                # a & 31 == 0 with a != 0: bit 31; else bit (a & 31) - 1; a == 0: unchanged
                self.e('and w3, w4, #31')
                self.e('sub w2, w3, #1')
                self.e('and w2, w2, #31')
                self.e('lsr w2, %s, w2' % xr)
                self.e('and w2, w2, #1')
                self.e('cmp w4, #0')
                self.e('csel w17, w17, w2, eq')
            self.e('ror %s, %s, w4' % (out, xr))
        if save:
            self.e('msr nzcv, x7')
        return out, ('w17' if want_c else None)

    # ------------------------------------------------------------ instructions
    def ins_dp(self, i, w, live):
        op = (w >> 21) & 15
        S = (w >> 20) & 1
        rn = (w >> 16) & 15
        rd = (w >> 12) & 15
        logical = op in (0, 1, 8, 9, 12, 13, 14, 15)
        if rd == 15 and op not in (8, 9, 10, 11):
            S = 0
        imm = (w >> 25) & 1
        regsh = not imm and (w >> 4) & 1
        lflags = live if S else 0
        if op in (8, 9, 10, 11) and not lflags:
            return  # a compare whose flags nothing reads
        want_c = bool(S and logical and lflags & CF)
        carry = None
        # operand 2: ('imm', v) or a register (possibly with a direct shift for the op)
        b = None
        bshift = None  # (kind, amount): use the op's shifted-register form
        if imm:
            val = arm.ror(w & 0xFF, ((w >> 8) & 15) * 2)
            if S and logical and ((w >> 8) & 15):
                carry = val >> 31
            b = ('imm', val)
        elif regsh:
            r, carry = self.regshift(i, w & 15, (w >> 5) & 3, (w >> 8) & 15, 'w16', want_c, live)
            b = r
        else:
            rm, t, n = w & 15, (w >> 5) & 3, (w >> 7) & 31
            direct = not want_c and rm != 15 and (n != 0 or t == 0) and not (t == 3 and op not in (0, 1, 8, 9, 12, 14, 15))
            if direct and op in (5, 6, 7, 3):  # adc/sbc/rsc take a plain register; rsb a register too
                direct = n == 0 and t == 0
            if direct:
                b = GR[rm]
                if n:
                    bshift = (['lsl', 'lsr', 'asr', 'ror'][t], n)
            else:
                b, c2 = self.shifted(i, rm, t, n, 'w16', want_c)
                if S and logical:
                    carry = c2
        a = None
        if op not in (13, 15):
            a = self.src(i, rn, 'w5', 4 if regsh else 0)
        writes = op not in (8, 9, 10, 11)
        out = self.dst(rd) if writes else 'wzr'

        def breg(tmp='w16'):
            """operand 2 as a plain register (materialized)"""
            if isinstance(b, tuple):
                if b[1] == 0:
                    return 'wzr'
                self.mov_imm(tmp, b[1])
                return tmp
            if bshift:
                self.e('%s %s, %s, #%d' % (bshift[0], tmp, b, bshift[1]))
                return tmp
            return b

        def bop():
            """operand 2 text for a shifted-register-capable op"""
            if bshift:
                return '%s, %s #%d' % (b, bshift[0], bshift[1])
            return b

        if op in (2, 4, 10, 11):  # sub add cmp cmn
            s = 's' if lflags else ''
            mn = {2: 'sub', 4: 'add', 10: 'sub', 11: 'add'}[op] + s
            if isinstance(b, tuple):
                v = b[1]
                if add_imm_ok(v):
                    self.e('%s %s, %s, #0x%x' % (mn, out, a, v))
                elif not s and add_imm_ok((-v) & 0xFFFFFFFF):
                    mn2 = {'sub': 'add', 'add': 'sub'}[mn]
                    self.e('%s %s, %s, #0x%x' % (mn2, out, a, (-v) & 0xFFFFFFFF))
                else:
                    self.e('%s %s, %s, %s' % (mn, out, a, breg()))
            else:
                self.e('%s %s, %s, %s' % (mn, out, a, bop()))
            return
        if op == 3:  # rsb
            self.e('sub%s %s, %s, %s' % ('s' if lflags else '', out, breg(), a))
            return
        if op in (5, 6, 7):
            s = 's' if lflags else ''
            bb = breg()
            if op == 5:
                self.e('adc%s %s, %s, %s' % (s, out, a, bb))
            elif op == 6:
                self.e('sbc%s %s, %s, %s' % (s, out, a, bb))
            else:
                self.e('sbc%s %s, %s, %s' % (s, out, bb, a))
            return
        # logical
        res = out if writes else 'w16'
        if not writes and not lflags:
            return
        simple = lflags and not (lflags & (CF | VF))  # only N, Z wanted: the host's ands/tst forms
        if op in (0, 8, 14):
            mn = 'and' if op != 14 else 'bic'
            if isinstance(b, tuple):
                v = b[1] if op != 14 else (~b[1]) & 0xFFFFFFFF
                if is_bitmask(v):
                    self.e('%s %s, %s, #0x%x' % ('ands' if simple else 'and', res, a, v))
                else:
                    self.e('%s %s, %s, %s' % (('ands' if simple else 'and') if op != 14 else ('bics' if simple else 'bic'), res, a, breg()))
            else:
                self.e('%s%s %s, %s, %s' % (mn, 's' if simple else '', res, a, bop()))
            if simple:
                return
        elif op in (1, 9, 12):
            mn = 'eor' if op != 12 else 'orr'
            if isinstance(b, tuple) and is_bitmask(b[1]):
                self.e('%s %s, %s, #0x%x' % (mn, res, a, b[1]))
            elif isinstance(b, tuple):
                self.e('%s %s, %s, %s' % (mn, res, a, breg()))
            else:
                self.e('%s %s, %s, %s' % (mn, res, a, bop()))
        elif op == 13:
            if isinstance(b, tuple):
                self.mov_imm(res, b[1]) if b[1] else self.e('mov %s, wzr' % res)
            elif bshift:
                self.e('%s %s, %s, #%d' % (bshift[0], res, b, bshift[1]))
            elif b != res:
                self.e('mov %s, %s' % (res, b))
        else:  # mvn
            if isinstance(b, tuple):
                self.mov_imm(res, (~b[1]) & 0xFFFFFFFF)
            else:
                self.e('mvn %s, %s' % (res, bop()))
        if res == TPC and lflags:
            raise Unsupported('flags from a write to pc')
        self.merge_flags(res, lflags, carry if want_c else None)

    def ins_ldst(self, i, w, live):
        I, P, U, Bb, Wb, Lb = (w >> 25) & 1, (w >> 24) & 1, (w >> 23) & 1, (w >> 22) & 1, (w >> 21) & 1, (w >> 20) & 1
        rn, rd = (w >> 16) & 15, (w >> 12) & 15
        if not I and rn == 15 and P and not Wb and Lb:
            ea = (i.addr + 8 + ((w & 0xFFF) if U else -(w & 0xFFF))) & 0xFFFFFFFF
            if self.an.ctx.ro_read and not Bb:
                val = self.an.ctx.ro_read(ea)
                if val is not None:
                    self.mov_imm(self.dst(rd), val) if val else self.e('mov %s, wzr' % self.dst(rd))
                    return
        base = self.src(i, rn, 'w5')
        if I:
            rm, t, n = w & 15, (w >> 5) & 3, (w >> 7) & 31
            if rm != 15 and t < 3 and (n or t == 0):
                offtxt = '%s, %s #%d' % (GR[rm], ['lsl', 'lsr', 'asr'][t], n) if n else GR[rm]
            else:
                offtxt, _ = self.shifted(i, rm, t, n, 'w4', False)
            zero = False
        else:
            offtxt = '#0x%x' % (w & 0xFFF)
            zero = (w & 0xFFF) == 0
        sgn = 'add' if U else 'sub'
        op = ('ldrb' if Bb else 'ldr') if Lb else ('strb' if Bb else 'str')
        if P and not zero:
            self.e('%s w16, %s, %s' % (sgn, base, offtxt))
            ea = 'w16'
        else:
            ea = base
        wb = (P and Wb and not zero) or (not P and not zero)

        def writeback():
            if P and Wb and not zero:
                self.wset(rn, 'w16')
            elif not P and not zero:
                self.e('%s %s, %s, %s' % (sgn, self.dst(rn), base, offtxt))
        if Lb:
            tgt = 'w0' if wb else self.dst(rd)
            self.access(op, tgt, ea)
            writeback()
            if tgt != self.dst(rd):
                self.wset(rd, tgt)
        else:
            val = self.src(i, rd, 'w0')
            self.access(op, val, ea)
            writeback()

    def ins_extra(self, i, w, live):
        P, U, Iimm, Wb, Lb = (w >> 24) & 1, (w >> 23) & 1, (w >> 22) & 1, (w >> 21) & 1, (w >> 20) & 1
        rn, rd, sh = (w >> 16) & 15, (w >> 12) & 15, (w >> 5) & 3
        if Iimm:
            off = ((w >> 4) & 0xF0) | (w & 15)
            offtxt = '#0x%x' % off
            zero = off == 0
        else:
            offtxt = self.src(i, w & 15, 'w4')
            zero = False
        sgn = 'add' if U else 'sub'
        base = self.src(i, rn, 'w5')
        if P and not zero:
            self.e('%s w16, %s, %s' % (sgn, base, offtxt))
        else:
            self.e('mov w16, %s' % base)
        ea = 'w16'

        def writeback():
            if P and Wb:
                self.wset(rn, 'w16')
            elif not P:
                if not zero:
                    self.e('%s %s, %s, %s' % (sgn, self.dst(rn), base, offtxt))
        if not Lb and sh in (2, 3):  # ldrd (sh 2) / strd (sh 3)
            if rd == 14 or rd == 15:
                raise Unsupported('ldrd/strd into pc')
            if sh == 2:
                self.multi([('ldr', 'w0'), ('ldr', 'w1')], 'w16', 2)
                writeback()
                self.wset(rd, 'w0')
                self.wset(rd + 1, 'w1')
            else:
                v0 = self.src(i, rd, 'w0')
                v1 = self.src(i, rd + 1, 'w1')
                if v0 == 'wzr' or v1 == 'wzr' or v0 == v1:
                    self.e('mov w0, %s' % v0)
                    self.e('mov w1, %s' % v1)
                    v0, v1 = 'w0', 'w1'
                self.multi([('str', v0), ('str', v1)], 'w16', 2)
                writeback()
            return
        if sh == 1:
            op = 'ldrh' if Lb else 'strh'
        elif sh == 2:
            op = 'ldrsb'
        else:
            op = 'ldrsh'
        if Lb:
            self.access(op, 'w0', ea)
            writeback()
            self.wset(rd, 'w0')
        else:
            val = self.src(i, rd, 'w0')
            self.access(op, val, ea)
            writeback()

    def ins_ldm(self, i, w, live):
        P, U, Wb, Lb = (w >> 24) & 1, (w >> 23) & 1, (w >> 21) & 1, (w >> 20) & 1
        rn = (w >> 16) & 15
        regs = [r for r in range(16) if (w >> r) & 1]
        n = len(regs)
        base = self.src(i, rn, 'w5')
        if U:
            st, new = (4 if P else 0), 4 * n
        else:
            st, new = -(4 * n - (0 if P else 4)), -4 * n
        if st >= 0:
            self.e('add w16, %s, #%d' % (base, st))
        else:
            self.e('sub w16, %s, #%d' % (base, -st))
        if Lb:
            ops = [('ldr', self.dst(r)) for r in regs]
            # (a register loaded twice can't be: one list)
            self.multi(ops, 'w16', n)
            if Wb and rn not in regs:
                if new >= 0:
                    self.e('add %s, %s, #%d' % (self.dst(rn), base, new))
                else:
                    self.e('sub %s, %s, #%d' % (self.dst(rn), base, -new))
        else:
            ops = []
            for k, r in enumerate(regs):
                if r == 15:
                    self.mov_imm('w0', self.pcval(i))
                    ops.append(('str', 'w0'))
                else:
                    ops.append(('str', GR[r]))
            self.multi(ops, 'w16', n)
            if Wb:
                if new >= 0:
                    self.e('add %s, %s, #%d' % (self.dst(rn), base, new))
                else:
                    self.e('sub %s, %s, #%d' % (self.dst(rn), base, -new))

    def ins_mul(self, i, w, live):
        op, S = (w >> 21) & 7, (w >> 20) & 1
        rd, rn, rs, rm = (w >> 16) & 15, (w >> 12) & 15, (w >> 8) & 15, w & 15
        m, s_ = self.src(i, rm, 'w6'), self.src(i, rs, 'w5')
        lflags = live if S else 0
        if op == 0:
            self.e('mul w16, %s, %s' % (m, s_))
            self.merge_flags('w16', lflags, None)
            self.wset(rd, 'w16')
        elif op == 1:
            n = self.src(i, rn, 'w4')
            self.e('madd w16, %s, %s, %s' % (m, s_, n))
            self.merge_flags('w16', lflags, None)
            self.wset(rd, 'w16')
        elif op == 2:  # umaal
            n, d = self.src(i, rn, 'w4'), self.src(i, rd, 'w3')
            self.e('umaddl x16, %s, %s, %s' % (m, s_, x(n)))
            self.e('add x16, x16, %s' % x(d))
            self.e('lsr x17, x16, #32')
            self.wset(rn, 'w16')
            self.wset(rd, 'w17')
        elif op in (4, 5, 6, 7):
            lo, hi = rn, rd
            sgn = op & 2
            if op & 1:
                lv, hv = self.src(i, lo, 'w4'), self.src(i, hi, 'w3')
                self.e('mov w17, %s' % lv)
                self.e('orr x17, x17, %s, lsl #32' % x(hv))
                self.e('%s x16, %s, %s, x17' % ('smaddl' if sgn else 'umaddl', m, s_))
            else:
                self.e('%s x16, %s, %s' % ('smull' if sgn else 'umull', m, s_))
            self.merge_flags('w16', lflags, None, wide=True)
            self.e('lsr x17, x16, #32')
            self.wset(lo, 'w16')
            self.wset(hi, 'w17')
        else:
            raise Unsupported('mul op')

    def ins_misc(self, i, w, live):
        op, op2 = (w >> 21) & 3, (w >> 4) & 15
        rd, rn, rm = (w >> 12) & 15, (w >> 16) & 15, w & 15
        if op2 == 0:
            if op & 1 == 0:  # mrs
                if (w >> 22) & 1:
                    self.mov_imm(self.dst(rd), 0x10)
                    return
                self.e('mrs x16, nzcv')
                self.e('ldr w17, [x19, #%d]' % O_QF)
                self.e('orr w16, w16, w17, lsl #27')
                self.e('ldr w17, [x19, #%d]' % O_GE)
                self.e('orr w16, w16, w17, lsl #16')
                self.e('orr %s, w16, #0x10' % self.dst(rd))
                return
            self.msr(i, w, self.src(i, rm, 'w6'), live)
            return
        if op2 == 1 and op == 1 or op2 == 2 and op == 1:  # bx, bxj
            self.wset(15, self.src(i, rm, 'w6'))
            return
        if op2 == 1 and op == 3:
            self.e('clz %s, %s' % (self.dst(rd), self.src(i, rm, 'w6')))
            return
        if op2 == 3 and op == 1:  # blx reg
            self.wset(15, self.src(i, rm, 'w6'))
            self.mov_imm(GR[14], i.addr + 4)
            return
        if op2 & 9 == 8:  # smulxy / smulwy (smlaxy, smlawy: the Q flag, left to C)
            x_, y_ = (w >> 5) & 1, (w >> 6) & 1
            rd_, ra, rs = rn, rd, (w >> 8) & 15
            mreg, sreg = self.src(i, rm, 'w6'), self.src(i, rs, 'w5')
            if x_:
                self.e('asr w2, %s, #16' % mreg)
            else:
                self.e('sxth w2, %s' % mreg)
            if op == 1:
                if y_:
                    self.e('asr w3, %s, #16' % sreg)
                else:
                    self.e('sxth w3, %s' % sreg)
                if x_ == 0:
                    raise Unsupported('smlawy')
                self.e('smull x16, %s, w3' % mreg)
                self.e('asr x16, x16, #16')
                self.wset(rd_, 'w16')
                return
            if y_:
                self.e('asr w3, %s, #16' % sreg)
            else:
                self.e('sxth w3, %s' % sreg)
            if op == 3:
                self.e('mul w16, w2, w3')
                self.wset(rd_, 'w16')
                return
            if op == 2:  # smlalxy
                lv, hv = self.src(i, ra, 'w4'), self.src(i, rd_, 'w1')
                self.e('mov w17, %s' % lv)
                self.e('orr x17, x17, %s, lsl #32' % x(hv))
                self.e('mul w16, w2, w3')
                self.e('add x16, x17, w16, sxtw')
                self.e('lsr x17, x16, #32')
                self.wset(ra, 'w16')
                self.wset(rd_, 'w17')
                return
            raise Unsupported('smlaxy')
        raise Unsupported('misc %08x' % w)

    def msr(self, i, w, val, live):
        mask = (w >> 16) & 15
        if (w >> 22) & 1:
            return
        if mask & 8:
            self.e('and w16, %s, #0xf0000000' % val if val != 'wzr' else 'mov x16, xzr')
            if val == 'wzr':
                self.e('str wzr, [x19, #%d]' % O_QF)
            else:
                self.e('ubfx w17, %s, #27, #1' % val)
                self.e('str w17, [x19, #%d]' % O_QF)
            self.e('msr nzcv, x16')
        if mask & 4:
            if val == 'wzr':
                self.e('str wzr, [x19, #%d]' % O_GE)
            else:
                self.e('ubfx w17, %s, #16, #4' % val)
                self.e('str w17, [x19, #%d]' % O_GE)

    def ins_sync(self, i, w, live):
        op = (w >> 20) & 0x1F
        rn, rd, rm = (w >> 16) & 15, (w >> 12) & 15, w & 15
        base = self.src(i, rn, 'w5')
        self.e('mov w16, %s' % base)
        if op in (0x10, 0x14):
            sz = 'b' if op == 0x14 else ''
            self.access('ldr' + sz, 'w0', 'w16')
            self.access('str' + sz, self.src(i, rm, 'w1'), 'w16')
            self.wset(rd, 'w0')
            return
        kinds = {0x18: ('str', 32), 0x19: ('ldr', 32), 0x1A: ('str', 64), 0x1B: ('ldr', 64),
                 0x1C: ('strb', 8), 0x1D: ('ldrb', 8), 0x1E: ('strh', 16), 0x1F: ('ldrh', 16)}
        if op not in kinds:
            raise Unsupported('sync')
        name, sz = kinds[op]
        if name.startswith('ldr'):
            if sz == 64:
                self.multi([('ldr', 'w0'), ('ldr', 'w1')], 'w16', 2)
                self.wset(rd, 'w0')
                self.wset(rd + 1, 'w1')
            else:
                self.access(name, 'w0', 'w16')
                self.wset(rd, 'w0')
        else:
            if sz == 64:
                self.e('mov w0, %s' % self.src(i, rm, 'w0'))
                self.e('mov w1, %s' % self.src(i, rm + 1, 'w1'))
                self.multi([('str', 'w0'), ('str', 'w1')], 'w16', 2)
            else:
                self.access(name, self.src(i, rm, 'w0'), 'w16')
            self.e('mov %s, wzr' % self.dst(rd))

    def ins_media(self, i, w, live):
        op1, op2 = (w >> 20) & 0xFF, (w >> 5) & 7
        rn, rd, rs, rm = (w >> 16) & 15, (w >> 12) & 15, (w >> 8) & 15, w & 15
        EXT = {0x6A: 'sxtb', 0x6B: 'sxth', 0x6E: 'uxtb', 0x6F: 'uxth'}
        if op1 in EXT and op2 == 3:
            rot = ((w >> 10) & 3) * 8
            v = self.src(i, rm, 'w6')
            if rot:
                self.e('ror w16, %s, #%d' % (v, rot))
                v = 'w16'
            fn = EXT[op1]
            if rn == 15:
                self.e('%s %s, %s' % (fn, self.dst(rd), v))
            else:
                self.e('add %s, %s, %s, %s' % (self.dst(rd), self.src(i, rn, 'w5'), v, fn))
            return
        if op1 == 0x68 and op2 & 1 == 0:  # pkh
            sh = (w >> 7) & 31
            nreg, mreg = self.src(i, rn, 'w5'), self.src(i, rm, 'w6')
            if (w >> 6) & 1:  # pkhtb: top of rn, bottom of rm asr
                self.e('asr w16, %s, #%d' % (mreg, sh or 31))
                self.e('and w17, %s, #0xffff0000' % nreg)
                self.e('bfxil w17, w16, #0, #16')
            else:
                if sh:
                    self.e('lsl w16, %s, #%d' % (mreg, sh))
                else:
                    self.e('mov w16, %s' % mreg)
                self.e('and w17, w16, #0xffff0000')
                self.e('bfxil w17, %s, #0, #16' % nreg)
            self.wset(rd, 'w17')
            return
        if op1 == 0x6B and op2 == 1:
            self.e('rev %s, %s' % (self.dst(rd), self.src(i, rm, 'w6')))
            return
        if op1 == 0x6B and op2 == 5:
            self.e('rev16 %s, %s' % (self.dst(rd), self.src(i, rm, 'w6')))
            return
        if op1 == 0x6F and op2 == 5:
            self.e('rev16 w16, %s' % self.src(i, rm, 'w6'))
            self.e('sxth %s, w16' % self.dst(rd))
            return
        rd_, ra, rm_, rn_ = rn, rd, rs, rm
        if op1 == 0x75 and op2 in (0, 1, 6, 7):  # smmul / smmla / smmls (with r: rounding)
            self.e('smull x16, %s, %s' % (self.src(i, rn_, 'w6'), self.src(i, rm_, 'w5')))
            if op2 >= 6:
                self.e('lsl x17, %s, #32' % x(self.src(i, ra, 'w4')))
                self.e('sub x16, x17, x16')
            elif ra != 15:
                self.e('lsl x17, %s, #32' % x(self.src(i, ra, 'w4')))
                self.e('add x16, x17, x16')
            if op2 & 1:
                self.e('mov x17, #0x80000000')
                self.e('add x16, x16, x17')
            self.e('lsr x16, x16, #32')
            self.wset(rd_, 'w16')
            return
        raise Unsupported('media %08x' % w)

    def ins_cp15(self, i, w, live):
        Lb, opc1, crn, rt, opc2, crm = (w >> 20) & 1, (w >> 21) & 7, (w >> 16) & 15, (w >> 12) & 15, (w >> 5) & 7, w & 15
        if Lb and crn == 13 and crm == 0 and opc2 == 3 and opc1 == 0:
            self.e('ldr %s, [x19, #%d]' % (self.dst(rt), O_TLS))
            return
        if not Lb and crn == 7:
            return
        if Lb and crn == 0:
            self.mov_imm(self.dst(rt), 0x410fb025)
            return
        raise Unsupported('cp15')

    # ------------------------------------------------------------ VFP
    def alloc_vfp(self, vregs):
        """host registers for the guest S registers the function uses: the ones that live through a call in the C (all but
        s0-s3, which the calling convention hands back) first get the callee-saved v8-v15"""
        callee, caller = list(FP_CALLEE), list(FP_CALLER)
        order = sorted(vregs, key=lambda v: (v < 4, v < 16, v))
        for v in order:
            if v >= 4 and callee:
                self.hs[v] = callee.pop(0)
            elif caller:
                self.hs[v] = caller.pop(0)
            elif callee:
                self.hs[v] = callee.pop(0)
            else:
                raise Unsupported('too many VFP registers')

    def S(self, n):
        if n not in self.hs:
            raise Unsupported('VFP register outside the function\'s set')
        return 's%d' % self.hs[n]

    def V(self, n):
        return 'v%d' % self.hs[n]

    def dget(self, n, t):
        """guest d register n (s2n low, s2n+1 high) into host temp t (0-2); returns its d name"""
        self.e('mov v%d.s[0], %s.s[0]' % (t, self.V(2 * n)))
        self.e('mov v%d.s[1], %s.s[0]' % (t, self.V(2 * n + 1)))
        return 'd%d' % t

    def dput(self, n, t):
        self.e('fmov %s, s%d' % (self.S(2 * n), t))
        self.e('mov %s, v%d.s[1]' % (self.S(2 * n + 1), t))

    def vfp_survivors(self):
        """the guest S registers in caller-saved host registers that the C keeps through a call (all but s0-s3)"""
        return sorted(v for v, h in self.hs.items() if v >= 4 and h not in FP_CALLEE)

    def vfp_spill(self, regs, load):
        for v in regs:
            self.e('%s %s, [sp, #%d]' % ('ldr' if load else 'str', self.S(v), F_VSPILL + 4 * v))

    def fpscr_in(self, r):
        self.e('ldr %s, [x19, #%d]' % (r, O_FPSCR))

    def fpscr_out(self, r):
        self.e('str %s, [x19, #%d]' % (r, O_FPSCR))

    def ins_vfp_dp(self, i, w, live):
        if self.an.ctx.in_vec(i.addr):
            raise Unsupported('VFP short vectors')
        dbl = (w >> 8) & 1
        opc1 = (w >> 20) & 0xB
        op = (w >> 6) & 1
        Vd, Vn, Vm = (w >> 12) & 15, (w >> 16) & 15, w & 15
        Db, Nb, Mb = (w >> 22) & 1, (w >> 7) & 1, (w >> 5) & 1
        sreg = arm.sreg
        if opc1 != 0xB:
            if dbl:
                a, b, d = self.dget(Vn, 0), self.dget(Vm, 1), self.dget(Vd, 2) if opc1 in (0, 1) else None
                r = 'd2'
            else:
                a, b, d = self.S(sreg(Vn, Nb)), self.S(sreg(Vm, Mb)), self.S(sreg(Vd, Db))
                r = d
            if opc1 in (0, 1):
                t0 = 'd0' if dbl else 's0'
                t1 = 'd1' if dbl else 's1'
                self.e('fmul %s, %s, %s' % (t0, a, b))
                if opc1 == 0:
                    self.e('%s %s, %s, %s' % ('fsub' if op else 'fadd', r, d, t0))
                else:
                    self.e('fneg %s, %s' % (t1, d))
                    self.e('%s %s, %s, %s' % ('fsub' if op else 'fadd', r, t1, t0))
            elif opc1 == 2:
                self.e('%s %s, %s, %s' % ('fnmul' if op else 'fmul', r, a, b))
            elif opc1 == 3:
                self.e('%s %s, %s, %s' % ('fsub' if op else 'fadd', r, a, b))
            elif opc1 == 8 and not op:
                self.e('fdiv %s, %s, %s' % (r, a, b))
            else:
                raise Unsupported('vfp op')
            if dbl:
                self.dput(Vd, 2)
            return
        opc2, opc3 = Vn, (w >> 6) & 3
        if opc3 & 1 == 0:
            raise Unsupported('vmov imm')
        if opc2 in (0, 1):
            fn = (('fmov', 'fabs'), ('fneg', 'fsqrt'))[opc2][opc3 != 1]
            if dbl:
                self.e('%s d2, %s' % (fn, self.dget(Vm, 1)))
                self.dput(Vd, 2)
            else:
                self.e('%s %s, %s' % (fn, self.S(sreg(Vd, Db)), self.S(sreg(Vm, Mb))))
            return
        if opc2 in (4, 5):
            if dbl:
                a = self.dget(Vd, 0)
                b = '#0.0' if opc2 == 5 else self.dget(Vm, 1)
            else:
                a = self.S(sreg(Vd, Db))
                b = '#0.0' if opc2 == 5 else self.S(sreg(Vm, Mb))
            if live:
                self.e('mrs x7, nzcv')
            self.e('fcmp %s, %s' % (a, b))
            self.e('mrs x16, nzcv')  # (AArch64's fcmp gives the VFP's NZCV for each outcome: 0110 0010 1000 0011)
            if live:
                self.e('msr nzcv, x7')
            self.fpscr_in('w17')
            self.e('and w17, w17, #0x0fffffff')
            self.e('orr w17, w17, w16')
            self.fpscr_out('w17')
            return
        if opc2 == 7 and opc3 == 3:
            if dbl:
                self.e('fcvt %s, %s' % (self.S(sreg(Vd, Db)), self.dget(Vm, 1)))
            else:
                self.e('fcvt d2, %s' % self.S(sreg(Vm, Mb)))
                self.dput(Vd, 2)
            return
        if opc2 == 8:
            signed = (w >> 7) & 1
            self.e('fmov w16, %s' % self.S(sreg(Vm, Mb)))
            cv = 'scvtf' if signed else 'ucvtf'
            if dbl:
                self.e('%s d2, w16' % cv)
                self.dput(Vd, 2)
            else:
                self.e('%s %s, w16' % (cv, self.S(sreg(Vd, Db))))
            return
        if opc2 in (12, 13):
            signed = opc2 & 1
            rz = (w >> 7) & 1
            src = self.dget(Vm, 1) if dbl else self.S(sreg(Vm, Mb))
            sfx = 's' if signed else 'u'
            if rz:
                self.e('fcvtz%s w16, %s' % (sfx, src))
            else:
                # round as FPSCR's RMode says (cpu.h vfp_round: nearest, +inf, -inf, zero)
                done = self.label()
                l1, l2, l3 = self.label(), self.label(), self.label()
                self.fpscr_in('w17')
                self.e('ubfx w17, w17, #22, #2')
                self.e('cbnz w17, ' + l1)
                self.e('fcvtn%s w16, %s' % (sfx, src))
                self.e('b ' + done)
                self.out.append(l1 + ':')
                self.e('sub w17, w17, #1')
                self.e('cbnz w17, ' + l2)
                self.e('fcvtp%s w16, %s' % (sfx, src))
                self.e('b ' + done)
                self.out.append(l2 + ':')
                self.e('sub w17, w17, #1')
                self.e('cbnz w17, ' + l3)
                self.e('fcvtm%s w16, %s' % (sfx, src))
                self.e('b ' + done)
                self.out.append(l3 + ':')
                self.e('fcvtz%s w16, %s' % (sfx, src))
                self.out.append(done + ':')
            self.e('fmov %s, w16' % self.S(sreg(Vd, Db)))
            return
        raise Unsupported('vfp other')

    def ins_vfp_xfer(self, i, w, live):
        Lb, opc1, rt, cp = (w >> 20) & 1, (w >> 21) & 7, (w >> 12) & 15, (w >> 8) & 15
        Vn, N = (w >> 16) & 15, (w >> 7) & 1
        if cp == 10 and opc1 == 0 or cp == 11 and opc1 in (0, 1):
            sn = arm.sreg(Vn, N) if cp == 10 else 2 * Vn + (opc1 & 1)
            if Lb:
                if cp == 10 and rt == 15:
                    return
                self.e('fmov %s, %s' % (self.dst(rt), self.S(sn)))
            else:
                self.e('fmov %s, %s' % (self.S(sn), self.src(i, rt, 'w16')))
            return
        if cp == 10 and opc1 == 7:
            if Lb:
                if Vn == 1:
                    if rt == 15:
                        self.fpscr_in('w16')
                        self.e('and w16, w16, #0xf0000000')
                        self.e('msr nzcv, x16')
                    else:
                        self.fpscr_in(self.dst(rt))
                elif Vn == 0:
                    self.mov_imm(self.dst(rt), 0x410120b4)
                elif Vn == 8:
                    self.mov_imm(self.dst(rt), 0x40000000)
                else:
                    self.e('mov %s, wzr' % self.dst(rt))
            elif Vn == 1:
                self.fpscr_out(self.src(i, rt, 'w16'))
            return
        raise Unsupported('vfp xfer')

    def ins_vfp_ldst(self, i, w, live):
        P, U, Db, Wb, Lb = (w >> 24) & 1, (w >> 23) & 1, (w >> 22) & 1, (w >> 21) & 1, (w >> 20) & 1
        rn, Vd, dbl, imm8 = (w >> 16) & 15, (w >> 12) & 15, (w >> 8) & 1, w & 0xFF
        first = Vd if dbl else arm.sreg(Vd, Db)
        op = 'ldr' if Lb else 'str'
        if P and not Wb:
            if rn == 15:
                self.mov_imm('w16', ((i.addr & ~3) + 8 + (imm8 * 4 if U else -imm8 * 4)) & 0xFFFFFFFF)
            else:
                self.e('%s w16, %s, #0x%x' % ('add' if U else 'sub', GR[rn], imm8 * 4))
            if dbl:
                self.multi([(op, self.S(2 * first)), (op, self.S(2 * first + 1))], 'w16', 2)
            else:
                self.access(op, self.S(first), 'w16')
            return
        if dbl:
            sregs = []
            for k in range(imm8 // 2):
                sregs += [2 * (first + k), 2 * (first + k) + 1]
        else:
            sregs = [first + k for k in range(imm8)]
        nbytes = imm8 * 4
        if not sregs or any(v > 31 for v in sregs):
            raise Unsupported('vldm range')
        base = self.src(i, rn, 'w5')
        if P and not U:
            self.e('sub w16, %s, #0x%x' % (base, nbytes))
            new = 'w16'
        elif not P and U:
            self.e('mov w16, %s' % base)
            new = None
        else:
            raise Unsupported('vldm mode')
        self.multi([(op, self.S(v)) for v in sregs], 'w16', len(sregs))
        if Wb:
            if new:
                self.wset(rn, 'w16')
            else:
                self.e('add %s, %s, #0x%x' % (self.dst(rn), base, nbytes))

    def ins_vfp_xfer64(self, i, w, live):
        Lb, rt2, rt, cp, M, Vm = (w >> 20) & 1, (w >> 16) & 15, (w >> 12) & 15, (w >> 8) & 15, (w >> 5) & 1, w & 15
        a, b = (2 * Vm, 2 * Vm + 1) if cp == 11 else (arm.sreg(Vm, M), arm.sreg(Vm, M) + 1)
        if Lb:
            self.e('fmov w16, %s' % self.S(a))
            self.e('fmov w17, %s' % self.S(b))
            self.wset(rt, 'w16')
            self.wset(rt2, 'w17')
        else:
            self.e('fmov %s, %s' % (self.S(a), self.src(i, rt, 'w16')))
            self.e('fmov %s, %s' % (self.S(b), self.src(i, rt2, 'w17')))

    def lower(self, i, live):
        """the instruction's own work (what its C does before the control flow gen.py adds)"""
        w = i.word
        if i.thumb:
            raise Unsupported('thumb')
        cond = w >> 28
        if cond == 15:
            if (w >> 25) & 7 == 5:  # blx imm
                self.mov_imm(GR[14], i.addr + 4)
                return
            if (w & 0x0D700000) == 0x05500000 or w == 0xF57FF01F or (w & 0xFFFFFFF0) in (0xF57FF040, 0xF57FF050, 0xF57FF060) \
                    or (w & 0xFFF10020) == 0xF1000000 or (w & 0xFFFFFDFF) == 0xF1010000:
                return
            raise Unsupported('uncond')
        t = (w >> 25) & 7
        if t == 0:
            if (w & 0x90) == 0x90:
                if (w >> 5) & 3 == 0:
                    if (w >> 24) & 1:
                        return self.ins_sync(i, w, live)
                    return self.ins_mul(i, w, live)
                return self.ins_extra(i, w, live)
            if (w >> 23) & 3 == 2 and not (w >> 20) & 1:
                return self.ins_misc(i, w, live)
            return self.ins_dp(i, w, live)
        if t == 1:
            if (w >> 23) & 3 == 2 and not (w >> 20) & 1:
                if (w >> 21) & 1:
                    if (w >> 16) & 15 == 0 and not (w >> 22) & 1:
                        return  # nop / hint
                    v = arm.ror(w & 0xFF, ((w >> 8) & 15) * 2)
                    if v:
                        self.mov_imm('w6', v)
                    return self.msr(i, w, 'w6' if v else 'wzr', live)
                raise Unsupported('movw')
            return self.ins_dp(i, w, live)
        if t == 2:
            return self.ins_ldst(i, w, live)
        if t == 3:
            if (w >> 4) & 1:
                return self.ins_media(i, w, live)
            return self.ins_ldst(i, w, live)
        if t == 4:
            return self.ins_ldm(i, w, live)
        if t == 5:
            if (w >> 24) & 1:
                self.mov_imm(GR[14], i.addr + 4)
            return
        if t == 6:
            cp = (w >> 8) & 15
            if cp not in (10, 11):
                raise Unsupported('ldc/stc')
            if (w >> 21) & 0x7F == 0x62:
                return self.ins_vfp_xfer64(i, w, live)
            return self.ins_vfp_ldst(i, w, live)
        if (w >> 24) & 1:
            return  # svc: gen's control flow
        cp = (w >> 8) & 15
        if cp in (10, 11):
            if (w >> 4) & 1:
                return self.ins_vfp_xfer(i, w, live)
            return self.ins_vfp_dp(i, w, live)
        if cp == 15 and (w >> 4) & 1:
            return self.ins_cp15(i, w, live)
        raise Unsupported('cp%d' % cp)

    # ------------------------------------------------------------ the C protocol
    def regs_in(self, which):
        return [r for r in self.fr['regs'] if r in which]

    def store_regs(self, regs):
        regs = sorted(regs)
        k = 0
        while k < len(regs):
            r = regs[k]
            if k + 1 < len(regs) and regs[k + 1] == r + 1:
                self.e('stp %s, %s, [x19, #%d]' % (GR[r], GR[r + 1], 4 * r))
                k += 2
            else:
                self.e('str %s, [x19, #%d]' % (GR[r], 4 * r))
                k += 1

    def load_regs(self, regs):
        regs = sorted(regs)
        k = 0
        while k < len(regs):
            r = regs[k]
            if k + 1 < len(regs) and regs[k + 1] == r + 1:
                self.e('ldp %s, %s, [x19, #%d]' % (GR[r], GR[r + 1], 4 * r))
                k += 2
            else:
                self.e('ldr %s, [x19, #%d]' % (GR[r], 4 * r))
                k += 1

    def store_vregs(self, vs, load=False):
        vs = sorted(vs)
        k = 0
        op = 'ld' if load else 'st'
        while k < len(vs):
            v = vs[k]
            if k + 1 < len(vs) and vs[k + 1] == v + 1:
                self.e('%sp %s, %s, [x19, #%d]' % (op, self.S(v), self.S(v + 1), O_S + 4 * v))
                k += 2
            else:
                self.e('%sr %s, [x19, #%d]' % (op, self.S(v), O_S + 4 * v))
                k += 1

    def SO(self):
        self.store_regs(self.fr['regs'])
        if self.fr['uses_flags']:
            self.flags_store()
        self.store_vregs(self.fr['vregs'])

    def SI(self):
        self.load_regs(self.fr['regs'])
        if self.fr['uses_flags']:
            self.flags_load()
        self.store_vregs(self.fr['vregs'], load=True)

    def SOC(self):
        self.store_regs(self.regs_in({0, 1, 2, 3, 12, 13, 14}))
        self.store_vregs([v for v in self.fr['vregs'] if v < 16])

    def SIC(self):
        self.load_regs(self.regs_in({0, 1, 2, 3, 12}))
        self.store_vregs([v for v in self.fr['vregs'] if v < 4], load=True)

    def SOR(self):
        self.store_regs(self.regs_in({0, 1, 2, 3} | gen_mask_regs(self.fr['out_mask'])))
        if self.fr['uses_flags'] and self.key in self.em.flag_returning:
            self.flags_store()
        self.store_vregs([v for v in self.fr['vregs'] if v < 4 or v >= 16 or v in gen_mask_vregs(self.fr['out_mask'])])

    def restore(self):
        self.out.append('@RESTORE')  # (the saved registers are known only once the whole body is written)

    def restore_lines(self):
        return ['\tldp x%d, x%d, [sp, #%d]' % (a, b, 16 * k) for k, (a, b) in enumerate(CALLEE) if k in self.saved] + \
            ['\tldp d%d, d%d, [sp, #%d]' % (8 + 2 * k, 9 + 2 * k, F_DSAVE + 16 * k) for k in sorted(self.dsaved)] + \
            ['\tadd sp, sp, #%d' % FRAME]

    def ret_plain(self):
        self.e('b .L%s_ret' % self.name[2:])

    def tail(self, target_name, entry):
        """leave for another function as a tail call (x0 = c, w1 = entry)"""
        self.e('mov x0, x19')
        if entry:
            self.mov_imm('w1', entry)
        else:
            self.e('mov w1, wzr')
        self.restore()
        self.e('b ' + target_name)

    def call(self, target_name, entry=0):
        self.calls = True
        self.e('mov x0, x19')
        if entry:
            self.mov_imm('w1', entry)
        else:
            self.e('mov w1, wzr')
        self.e('bl ' + target_name)

    def check_pc(self, link):
        self.e('ldr w16, [x19, #%d]' % O_PC)
        self.mov_imm('w17', link)
        self.e('eor w16, w16, w17')
        self.e('cbnz w16, .L%s_ret' % self.name[2:])

    def store_lr0_pad(self):
        self.e('ldr w16, [sp, #%d]' % F_LR0)
        self.e('str w16, [x19, #%d]' % O_PAD)

    def save_nzcv(self):
        self.e('mrs x16, nzcv')
        self.e('str x16, [sp, #%d]' % F_NZCV)

    def load_nzcv(self):
        self.e('ldr x16, [sp, #%d]' % F_NZCV)
        self.e('msr nzcv, x16')

    def custom(self, target):
        em = self.em
        mi, mo = em.custom_in.get(target, 0), em.custom_out.get(target, 0)
        give = [r for r in self.fr['regs'] if r in gen_mask_regs(mi | mo)]
        take = [r for r in self.fr['regs'] if r in gen_mask_regs(mo)]
        if gen_mask_vregs(mi | mo) & set(self.fr['vregs']):
            raise Unsupported('custom VFP sync')
        return give, take

    def emit_call(self, i, live, target=None, dispatch=False):
        """a call protocol: SOC (or SO), the call, SIC (or SICF), the return check"""
        em = self.em
        th = self.th
        full = dispatch == 'full'
        keep_flags = live and not (target is not None and target in em.flag_returning)
        if keep_flags:
            self.save_nzcv()
        if 14 in self.fr['regs']:
            self.e('str w14, [sp, #%d]' % F_R14)
        if not full:
            self.vfp_spill(self.vfp_survivors(), False)
        if full:
            self.SO()
        elif target is not None and (target in em.flag_reading_entries or target in em.flag_returning):
            self.SO()
        else:
            self.SOC()
        give, take = self.custom(target) if target is not None else ([], [])
        self.store_regs(give)
        if dispatch:
            if dispatch == 'full':
                self.mov_imm('w16', i.target)
                self.e('str w16, [x19, #%d]' % O_PC)
            else:
                self.e('str %s, [x19, #%d]' % (TPC, O_PC))
            self.call('rt_dispatch')
        else:
            self.call(gen_fname(target))
        if full:
            self.SI()
        else:
            self.SIC()
        if 14 in self.fr['regs'] and not full:
            self.e('ldr w14, [sp, #%d]' % F_R14)
        if not full:
            self.vfp_spill(self.vfp_survivors(), True)
        self.load_regs(take)
        self.check_pc(i.link | th)
        if target is not None and target in em.flag_returning and not full:
            if self.fr['uses_flags']:
                self.flags_load()
        elif keep_flags and not full:
            self.load_nzcv()

    def icall_maybe_safe(self, i, live):
        """a call through a register in a build with safe ranges, as gen.py's C has it: a target inside a safe range gets every
        register (SO), the dispatcher until the call is back at its return address, and every register back (SI); any other
        target the usual call protocol. Without this every such function was C (in a large game, 35706 of its 39461 C functions, 2026-12-16)."""
        th = self.th
        link = i.link | th
        safe, done = self.label(), self.label()
        if live:
            self.e('mrs x7, nzcv')
        for lo, hi in self.em.safe_ranges:
            self.mov_imm('w16', lo)
            self.e('and w17, %s, #0xfffffffe' % TPC)
            self.e('sub w16, w17, w16')
            self.mov_imm('w17', hi - lo)
            self.e('cmp w16, w17')
            self.e('b.lo ' + safe)
        if live:
            self.e('msr nzcv, x7')
        self.emit_call(i, live, dispatch=True)
        self.e('b ' + done)
        self.out.append(safe + ':')
        if live:
            self.e('msr nzcv, x7')
        self.SO()
        self.e('str %s, [x19, #%d]' % (TPC, O_PC))
        self.call('rt_dispatch')
        loop, back = self.label(), self.label()
        self.out.append(loop + ':')
        self.e('ldr w16, [x19, #%d]' % O_PC)
        self.mov_imm('w17', link)
        self.e('eor w16, w16, w17')
        self.e('cbz w16, ' + back)
        self.call('rt_dispatch')
        self.e('b ' + loop)
        self.out.append(back + ':')
        self.SI()
        self.out.append(done + ':')
        self.stats['calls_into_safe'] = self.stats.get('calls_into_safe', 0) + 1

    def defined_flags(self):
        """{addr: the flags that hold the same value in this code and in the C's on every path into the instruction}. Not so after a
        call that doesn't return flags, after a write the C drops as dead (flags.strip_dead), and for a flag written on one path
        only. Only for the differential test: a call into an entry that reads flags notes these (a '// flags-in' line), and the
        test compares only them there."""
        insts, th, an, em = self.insts, self.th, self.an, self.em
        succ = {}
        for a, i in insts.items():
            s = []
            if i.kind == B and not ((i.target | th) in an.funcs and i.target != self.start):
                s.append(i.target)
            if i.kind == JMP and i.jt:
                s += [t & ~1 for t in i.jt if (t & 1) == th]
            if i.falls_through:
                s.append(a + i.size)
            succ[a] = [b for b in s if b in insts]
        inn = dict.fromkeys(insts, ALL)  # (a must-analysis: from all, down to what every path gives)
        changed = True
        while changed:
            changed = False
            for a in sorted(insts):
                i = insts[a]
                d = inn[a]  # (the entry gives all: both start from c's, or from zero)
                if i.kind == CALL and i.target in an.funcs and i.target in em.flag_returning or i.kind == SVC:
                    out = ALL if i.cond == 14 else d
                elif i.kind in (CALL, ICALL):
                    # (flags are dead into a call, so the C may have dropped or fused (slt) the writes before it that this code
                    # makes and keeps across it)
                    out = 0
                else:
                    # a write the C keeps (live after it) gives the flag; one it drops as dead leaves the C's old value against this
                    # code's new one; a conditional one gives it only where it was already
                    w = F.rw(i)[1]
                    out = (d & ~w) | (w & self.lo[a] & (ALL if i.cond == 14 else d))
                for b in succ[a]:
                    if inn[b] & ~out:
                        inn[b] &= out
                        changed = True
        return inn

    def emit_ins(self, i):
        an, em = self.an, self.em
        th, key = self.th, self.key
        live = self.lo[i.addr]
        t = i.target
        if (i.kind == CALL or i.kind == B and (t | th) in an.funcs and t != self.start) and (t | th) in em.flag_reading_entries:
            self.e('// flags-in %x %x' % (t | th, self.dfl[i.addr]))
        skip = None
        if i.cond != 14:
            skip = self.label()
            self.e('b.%s %s' % (COND[i.cond ^ 1], skip))
        if i.kind != UDF:  # (an undefined instruction's C is only the call that reports it)
            self.lower(i, live)
        k = i.kind
        if k == OP:
            pass
        elif k == B:
            t = i.target
            if (t | th) in an.funcs and t != self.start:
                self.store_lr0_pad()
                self.SO()
                self.tail(gen_fname(t | th), 0x80000000)
            elif t <= i.addr:
                self.back_edges = True
                cold = self.label()
                self.e('ldr x16, [sp, #%d]' % F_PFLAG)
                self.e('ldr w16, [x16]')
                self.e('cbnz w16, %s' % cold)
                self.e('b ' + self.L(t))
                # (the registers stay where they are, as the C's locals do: only pc goes to the CPU; the call keeps the guest's
                # caller-saved registers and flags in the frame)
                spill = ['w9', 'w10', 'w11', 'w12', 'w13', 'w14', 'w15']
                c = [cold + ':', '\tmrs x16, nzcv', '\tstr x16, [sp, #%d]' % F_NZCV]
                c += ['\tstr %s, [sp, #%d]' % (r, F_SPILL + 4 * n) for n, r in enumerate(spill)]
                c += ['\tmovz w16, #0x%x' % ((t | th) & 0xFFFF), '\tmovk w16, #0x%x, lsl #16' % ((t | th) >> 16),
                      '\tstr w16, [x19, #%d]' % O_PC, '\tmov x0, x19', '\tbl rt_preempt']
                c += ['\tldr %s, [sp, #%d]' % (r, F_SPILL + 4 * n) for n, r in enumerate(spill)]
                cs = sorted(v for v, h in self.hs.items() if h not in FP_CALLEE)
                c[3:3] = ['\tstr s%d, [sp, #%d]' % (self.hs[v], F_VSPILL + 4 * v) for v in cs]
                c += ['\tldr s%d, [sp, #%d]' % (self.hs[v], F_VSPILL + 4 * v) for v in cs]
                c += ['\tldr x16, [sp, #%d]' % F_NZCV, '\tmsr nzcv, x16', '\tb ' + self.L(t)]
                self.cold += c
                self.calls = True
            else:
                self.e('b ' + self.L(t))
        elif k == CALL and i.target not in an.funcs:
            self.emit_call(i, live, dispatch='full')
        elif k == CALL:
            self.emit_call(i, live, target=i.target)
        elif k == ICALL and self.em.safe_ranges:
            self.icall_maybe_safe(i, live)
        elif k == ICALL:
            self.emit_call(i, live, dispatch=True)
        elif k == JMP:
            if i.jt:
                self.jump_table(i, live)
            if i.ret:
                self.e('str %s, [x19, #%d]' % (TPC, O_PC))
                self.SOR()
                self.ret_plain()
            else:
                other = self.label()
                self.e('ldr w16, [sp, #%d]' % F_LR0)
                self.e('eor w16, w16, %s' % TPC)
                self.e('cbnz w16, %s' % other)
                self.e('str %s, [x19, #%d]' % (TPC, O_PC))
                self.SOR()
                self.ret_plain()
                self.out.append(other + ':')
                self.e('str %s, [x19, #%d]' % (TPC, O_PC))
                self.SO()
                back = gen_mask_regs(self.fr['out_mask']) & set(range(4, 12))
                if back:  # its callers read these back from the CPU: what this leaves into isn't known to keep them there (emit.cpp, hands_back)
                    self.call('rt_dispatch')
                    self.store_regs(self.regs_in(back))
                    self.ret_plain()
                else:
                    self.tail('rt_dispatch', 0)
        elif k == SVC:
            self.SO()
            self.mov_imm('w16', i.addr + i.size)
            self.e('str w16, [x19, #%d]' % O_PC)
            self.calls = True
            self.e('mov x0, x19')
            self.mov_imm('w1', i.imm)
            self.e('bl rt_svc')
            self.SI()
        elif k == UDF:
            self.SO()
            self.calls = True
            self.e('mov x0, x19')
            self.mov_imm('w1', i.addr | th)
            self.mov_imm('w2', i.word)
            self.e('bl rt_undefined')
            self.SI()
            self.undefined.append((i.addr, i.word, i.note))
        if skip:
            self.out.append(skip + ':')

    def jump_table(self, i, live):
        ts = sorted({t & ~1 for t in i.jt if (t & 1) == self.th})
        if not ts:
            return
        if live:
            self.e('mrs x7, nzcv')
        lo_, hi_ = ts[0], ts[-1]
        span = (hi_ - lo_) // 4 + 1
        miss = self.label()
        if span <= 4 * len(ts) + 32 and all(t % 4 == 0 for t in ts):
            tab = self.label()
            self.mov_imm('w16', lo_)
            self.e('sub w16, %s, w16' % TPC)
            self.e('ror w16, w16, #2')
            self.mov_imm('w17', span)
            self.e('cmp w16, w17')
            self.e('b.hs ' + miss)
            if live:
                self.e('msr nzcv, x7')
            self.e('adr x17, ' + tab)
            self.e('add x17, x17, x16, lsl #2')
            self.e('br x17')
            self.out.append(tab + ':')
            have = set(ts)
            for k in range(span):
                a = lo_ + 4 * k
                self.e('b ' + (self.L(a) if a in have else miss))
        elif len(ts) <= 24:
            hit = []
            for t in ts:
                h = self.label()
                self.mov_imm('w16', t)
                self.e('cmp %s, w16' % TPC)
                self.e('b.eq ' + h)
                hit.append((h, t))
            self.e('b ' + miss)
            for h, t in hit:
                self.out.append(h + ':')
                if live:
                    self.e('msr nzcv, x7')
                self.e('b ' + self.L(t))
        else:
            raise Unsupported('jump table shape')
        self.out.append(miss + ':')
        if live:
            self.e('msr nzcv, x7')

    # ------------------------------------------------------------ the function
    def emit(self):
        em, an, fr = self.em, self.an, self.fr
        insts, addrs, th, start, key = self.insts, self.addrs, self.th, self.start, self.key
        if th:
            raise Unsupported('thumb')
        self.alloc_vfp(fr['vregs'])
        if em.probes and any(a in em.probes for a in addrs):
            raise Unsupported('probe')
        for i in insts.values():
            if i.kind == CALL and i.target in an.funcs and em.is_safe(i.target):
                raise Unsupported('call into safe code')
        self.lo = F.liveness(insts, th, start, an.funcs, key in em.flag_returning, em.flag_reading_entries)
        self.dfl = self.defined_flags()
        labels = {start}
        for a in addrs:
            i = insts[a]
            if i.kind == B and ((i.target | th) not in an.funcs or i.target == start):
                labels.add(i.target)
            if i.kind == JMP and i.jt:
                labels |= {t & ~1 for t in i.jt if (t & 1) == th}
        body = []
        self.out = body
        if addrs and addrs[0] != start:
            self.e('b ' + self.L(start))
        prev_falls = None
        for a in addrs:
            i = insts[a]
            if prev_falls is not None and prev_falls != a:
                self.e('b ' + self.L(prev_falls))
            if a in labels:
                self.out.append(self.L(a) + ':')
            self.emit_ins(i)
            prev_falls = None
            if i.falls_through:
                nxt = a + i.size
                if nxt in insts:
                    prev_falls = nxt
                else:
                    if i.kind == CALL and i.target in an.setjmp:
                        self.store_lr0_pad()
                        self.SO()
                        self.e('adrp x1, :got:' + gen_fname(nxt | th))
                        self.e('ldr x1, [x1, :got_lo12:%s]' % gen_fname(nxt | th))
                        self.call_raw('rt_jmp_tail')
                        self.ret_plain()
                        self.stats['setjmp_calls'] = self.stats.get('setjmp_calls', 0) + 1
                    else:
                        self.store_lr0_pad()
                        self.SO()
                        self.tail(gen_fname(nxt | th), 0x80000000)
                    self.stats['fallthrough_tail'] = self.stats.get('fallthrough_tail', 0) + 1
        if prev_falls is not None:
            self.e('b ' + self.L(prev_falls))
        # prologue, now that what the body needs is known
        self.saved = {0}
        self.dsaved = {(h - 8) // 2 for h in self.hs.values() if h in FP_CALLEE}
        regs = fr['regs']
        for r in regs:
            if r in HOST_OF:
                self.saved.add((HOST_OF[r] - 19) // 2)
        if self.calls or self.back_edges:
            self.saved.add(5)
        if self.uses_mem:
            self.saved.add(0)
        head = []
        self.out = head
        self.e('sub sp, sp, #%d' % FRAME)
        for k, (a, b) in enumerate(CALLEE):
            if k in self.saved:
                self.e('stp x%d, x%d, [sp, #%d]' % (a, b, 16 * k))
        for k in sorted(self.dsaved):
            self.e('stp d%d, d%d, [sp, #%d]' % (8 + 2 * k, 9 + 2 * k, F_DSAVE + 16 * k))
        self.e('mov x19, x0')
        if self.uses_mem:
            self.e('adrp x20, :got:g_mem')
            self.e('ldr x20, [x20, :got_lo12:g_mem]')
            self.e('ldr x20, [x20]')
        if self.back_edges:
            self.e('adrp x16, :got:rt_preempt_flag')
            self.e('ldr x16, [x16, :got_lo12:rt_preempt_flag]')
            self.e('str x16, [sp, #%d]' % F_PFLAG)
        # lr0 = entry == 0x80000000 ? c->pad : c->r[14]
        self.e('ldr w16, [x19, #%d]' % O_PAD)
        self.e('ldr w17, [x19, #%d]' % (4 * 14))
        self.e('mov w2, #0x80000000')
        self.e('cmp w1, w2')
        self.e('csel w16, w16, w17, eq')
        self.e('str w16, [sp, #%d]' % F_LR0)
        unloaded = fr['unloaded']
        self.load_regs([r for r in regs if r not in unloaded])
        for r in regs:
            if r in unloaded:
                self.e('mov %s, wzr' % GR[r])
        self.store_vregs(fr['vregs'], load=True)
        if fr['uses_flags']:
            if em.abi and key not in em.flag_returning and key not in em.flag_reading_entries:
                self.e('msr nzcv, xzr')
            else:
                self.flags_load()
        tail_ = []
        self.out = tail_
        self.out.append('.L%s_ret:' % self.name[2:])
        self.out += self.restore_lines()
        self.e('ret')
        text = ['\t.p2align 4', '\t.global %s' % self.name, '\t.type %s, %%function' % self.name, self.name + ':']
        if len(body) + len(self.cold) > 200000:  # (cbnz and b.cond reach 1 MB: past that a cold stub could be out of range)
            raise Unsupported('function too large')
        rl = self.restore_lines()
        for part in (head, body, tail_, self.cold):
            for line in part:
                if line == '@RESTORE':
                    text += rl
                else:
                    text.append(line)
        text.append('\t.size %s, .-%s' % (self.name, self.name))
        for k_, v_ in (('functions', 1), ('a64_functions', 1), ('instructions', len(insts))):
            self.stats[k_] = self.stats.get(k_, 0) + v_
        return '\n'.join(text)

    def call_raw(self, name):
        self.calls = True
        self.e('mov x0, x19')
        self.e('bl ' + name)


def gen_fname(key):
    return ('t_%08x' if key & 1 else 'f_%08x') % (key & ~1)


def gen_mask_regs(m):
    return {r for r in range(16) if m >> r & 1}


def gen_mask_vregs(m):
    return {v for v in range(32) if m >> (16 + v) & 1}


def emit_function(em, key, insts, addrs, fr):
    """the function's assembly text, or Unsupported"""
    return Fn(em, key, insts, addrs, fr).emit()
