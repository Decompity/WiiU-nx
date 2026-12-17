"""Differential test of the AArch64 backend (a64.py) against gcc's code from the recompiler's C.

    python -m tools.recomp.difftest.difftest <C folder> <a64 folder> <work folder> [--every N] [--batch N] [--jobs N] [--only addr,..]

<C folder>: the recompiler's output without RECOMP_A64; <a64 folder>: the same program with RECOMP_A64=1 (its a64_marks.txt too).
Every function the a64 folder has as assembly is built twice into a bare-metal test program, its C (renamed C_f_...) and its
assembly (A_f_...), with stubs for whatever it calls; harness.c runs both from the same random states under QEMU (the Android
SDK's qemu-system-aarch64, -M virt) and compares what they leave and every call they make. Needs devkitA64 and that QEMU.

What is not compared, as the two may differ there without either being wrong: flags no reader can count on (at a call into an
entry that reads flags only those a64.py's '// flags-in' line names; at the end only for flag-returning functions), qf, ge and
fpscr at a preempt check (the C stores pc alone there) and after a case stopped at one, and which NaN a float operation gives
(gcc may swap its operands).
"""
import argparse
import concurrent.futures
import glob
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RT = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'runtime'))
DKP = os.environ.get('DEVKITPRO', 'C:/devkitPro')
if not os.path.isdir(DKP + '/devkitA64'):  # (MSYS2's /opt/devkitpro, from a Windows Python)
    DKP = 'C:/devkitPro'
A64 = DKP + '/devkitA64/bin/aarch64-none-elf-'
EXE = '.exe' if os.name == 'nt' else ''
EMU = os.path.expandvars(r'%LOCALAPPDATA%\Android\Sdk\emulator') if os.name == 'nt' else os.path.expanduser('~/Android/Sdk/emulator')
QEMU = os.path.join(EMU, 'qemu', 'windows-x86_64', 'qemu-system-aarch64-headless.exe')
CFLAGS = ['-march=armv8-a+crc+crypto', '-mtune=cortex-a57', '-mtp=soft', '-fPIE', '-D__SWITCH__', '-O2', '-ffp-contract=off',
          '-fno-math-errno', '-fno-strict-aliasing', '-std=gnu11', '-w', '-I' + RT]

C_FN = re.compile(r'^void ([ft]_[0-9a-f]{8})\(CPU \*c, u32 entry\) \{$.*?^#undef SOR\n\}$', re.M | re.S)
FLAGS_IN = re.compile(r'^\t// flags-in ([0-9a-f]+) ([0-9a-f]+)$', re.M)
S_FN = re.compile(r'^\t\.p2align 4\n\t\.global ([ft]_[0-9a-f]{8})\n.*?^\t\.size \1, \.-\1$', re.M | re.S)
NAME = re.compile(r'\b[ft]_[0-9a-f]{8}\b')


def functions(folder, pattern, ext, keep=None):
    """{name: text} of a folder's functions; keep(name, text): only those it says yes to (a big game's whole code doesn't fit in
    memory twice: a large one is 1.6 GB of text)"""
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, 'code_*' + ext))):
        text = open(path).read()
        for m in pattern.finditer(text):
            if keep is None or keep(m.group(1), m.group(0)):
                out[m.group(1)] = m.group(0)
        del text
    return out


def batch_sources(names, cfns, sfns, fr, fre, d):
    os.makedirs(d, exist_ok=True)
    called = set()
    c_parts, s_parts = [], ['\t.text']
    for n in names:
        c = cfns[n]
        s = sfns[n]
        called |= set(NAME.findall(c)) | set(NAME.findall(s))
        c_parts.append(c.replace('void %s(CPU *c, u32 entry) {' % n, 'void C_%s(CPU *c, u32 entry) {' % n, 1))
        s = s.replace('\t.global %s\n' % n, '\t.global A_%s\n' % n, 1).replace('\t.type %s, %%function\n' % n, '\t.type A_%s, %%function\n' % n, 1)
        s = s.replace('\n%s:\n' % n, '\nA_%s:\n' % n, 1).replace('\t.size %s, .-%s' % (n, n), '\t.size A_%s, .-A_%s' % (n, n))
        s_parts.append(s)
    head = '#include "cpu.h"\n' + ''.join('void %s(CPU *c, u32 entry);\n' % n for n in sorted(called))
    open(os.path.join(d, 'c.c'), 'w', newline='\n').write(head + '\n\n'.join(c_parts) + '\n')
    open(os.path.join(d, 'a.s'), 'w', newline='\n').write('\n\n'.join(s_parts) + '\n')
    stubs = ['#include "cpu.h"', 'void stub_call(CPU *c, u32 id, u32 entry);']
    for n in sorted(called):
        key = int(n[2:], 16) | (n[0] == 't')
        stubs.append('void %s(CPU *c, u32 entry) { stub_call(c, 0x%xu, entry); }' % (n, key))
    stubs.append('typedef struct { u32 addr; GuestFn cf, af; u32 flags; const u32 *flags_in; } Test;')
    stubs += ['void C_%s(CPU *, u32); void A_%s(CPU *, u32);' % (n, n) for n in names]
    for n in names:
        # the flags that mean something at each call into an entry that reads them (a64.py's '// flags-in' lines; flags.py's
        # NF ZF CF VF bits made the harness's N<<3 | Z<<2 | C<<1 | V), the same for every call of this function to that callee
        masks = {}
        for callee, m in FLAGS_IN.findall(sfns[n]):
            m = int(m, 16)
            m = (m & 1) << 3 | (m & 2) << 1 | (m & 4) >> 1 | (m & 8) >> 3
            masks[int(callee, 16)] = masks.get(int(callee, 16), 15) & m
        stubs.append('static const u32 fin_%s[] = {%s0, 0};' % (n, ''.join('0x%xu, %d, ' % kv for kv in sorted(masks.items()))))
    stubs.append('const Test tests[] = {')
    stubs += ['  {0x%xu, C_%s, A_%s, %d, fin_%s},' % (int(n[2:], 16), n, n, int(n[2:], 16) in fr, n) for n in names]
    stubs.append('};\nconst u32 test_count = %d;' % len(names))
    open(os.path.join(d, 'stubs.c'), 'w', newline='\n').write('\n'.join(stubs) + '\n')


def run(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', **kw)
    if r.returncode:
        raise RuntimeError(' '.join(cmd[:3]) + '...\n' + r.stdout[-3000:])
    return r.stdout


def harness_objects(work, safe=None):
    """safe: (lo, hi), the build's safe range: then some registers and memory words hold addresses inside it, so the calls through
    a register take their way into safe code too"""
    d = os.path.join(work, 'harness')
    os.makedirs(d, exist_ok=True)
    run([A64 + 'gcc' + EXE, '-c', os.path.join(HERE, 'start.S'), '-o', os.path.join(d, 'start.o')])
    extra = ['-DSAFE_LO=0x%xu' % safe[0], '-DSAFE_HI=0x%xu' % safe[1]] if safe else []
    run([A64 + 'gcc' + EXE] + CFLAGS + extra + ['-fno-tree-loop-distribute-patterns', '-c', os.path.join(HERE, 'harness.c'), '-o', os.path.join(d, 'harness.o')])
    return [os.path.join(d, 'start.o'), os.path.join(d, 'harness.o')]


def qemu(elf, env, timeout, log):
    """the harness's DIFF and DONE lines (QEMU's whole output in log)"""
    # (The SDK's QEMU wants -fuchsia to run without an Android device; it does not end on semihosting's exit, so it is
    # stopped here once the harness has printed its last line.)
    p = subprocess.Popen([QEMU, '-fuchsia', '-M', 'virt', '-cpu', 'cortex-a57', '-m', '1024', '-nographic', '-monitor', 'none',
                          '-semihosting', '-kernel', elf], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors='replace', env=env, stdin=subprocess.DEVNULL)
    timer = threading.Timer(timeout, p.kill)
    timer.start()
    lines = []
    with open(log, 'w') as f:
        try:
            for l in p.stdout:
                f.write(l)
                if l.startswith(('DIFF', 'DONE')):
                    lines.append(l.rstrip())
                    if l.startswith('DONE'):
                        break
        finally:
            timer.cancel()
            p.kill()
            p.wait()
    return lines


def build_and_run(d, harness, timeout):
    objs = []
    for src, cmd in (('c.c', [A64 + 'gcc' + EXE] + CFLAGS), ('stubs.c', [A64 + 'gcc' + EXE] + CFLAGS), ('a.s', [A64 + 'gcc' + EXE])):
        o = os.path.join(d, src + '.o')
        run(cmd + ['-c', os.path.join(d, src), '-o', o])
        objs.append(o)
    elf = os.path.join(d, 'test.elf')
    run([A64 + 'gcc' + EXE, '-nostartfiles', '-static', '-T', os.path.join(HERE, 'link.ld'), '-o', elf] + harness + objs + ['-lm', '-lc', '-lgcc'])
    env = dict(os.environ)
    env['PATH'] = os.pathsep.join([os.path.join(EMU, 'lib64'), os.path.join(EMU, 'lib64', 'qt', 'lib'), EMU, env.get('PATH', '')])
    t = time.time()
    for attempt in range(3):  # (under load the SDK's QEMU sometimes never starts the guest: once more, then a failure)
        lines = qemu(elf, env, timeout, os.path.join(d, 'qemu.log'))
        if any(l.startswith('DONE') for l in lines):
            break
    return lines, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cdir')
    ap.add_argument('adir')
    ap.add_argument('work')
    ap.add_argument('--every', type=int, default=1, help='test every Nth function')
    ap.add_argument('--batch', type=int, default=400)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--only', default='')
    ap.add_argument('--timeout', type=int, default=300, help='seconds for one QEMU run (a batch takes seconds)')
    ap.add_argument('--safe-range', default='', help='lo-hi (hex): the build\'s safe range, so the random states also call into it')
    ap.add_argument('--grep', default='', help='only the functions whose assembly has this text')
    args = ap.parse_args()
    want = {'f_%08x' % int(a, 16) for a in args.only.split(',')} if args.only else None
    pick = lambda n, t: (want is None or n in want) and (not args.grep or args.grep in t)
    sfns = functions(args.adir, S_FN, '.s', pick if want or args.grep else None)
    cfns = functions(args.cdir, C_FN, '.c', (lambda n, t: n in sfns) if want or args.grep else None)
    fr, fre = set(), set()
    for line in open(os.path.join(args.adir, 'a64_marks.txt')):
        k, v = line.split()
        (fr if k == 'fr' else fre).add(int(v, 16))
    names = sorted(n for n in sfns if n in cfns)
    if args.only:
        want = {'f_%08x' % int(a, 16) for a in args.only.split(',')}
        names = [n for n in names if n in want]
    if args.grep:
        names = [n for n in names if args.grep in sfns[n]]
    names = names[::args.every]
    print('functions as assembly: %d, with C: %d, testing %d' % (len(sfns), len([n for n in sfns if n in cfns]), len(names)), flush=True)
    safe = tuple(int(x, 16) for x in args.safe_range.split('-')) if args.safe_range else None
    harness = harness_objects(args.work, safe)
    batches = [names[k:k + args.batch] for k in range(0, len(names), args.batch)]
    failed, done, took = [], 0, 0.0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as ex:
        futs = {}
        for n, b in enumerate(batches):
            d = os.path.join(args.work, 'b%03d' % n)
            batch_sources(b, cfns, sfns, fr, fre, d)
            futs[ex.submit(build_and_run, d, harness, args.timeout)] = (n, b)
        for f in concurrent.futures.as_completed(futs):
            n, b = futs[f]
            try:
                lines, t = f.result()
            except Exception as e:  # (a build that failed, or a run that never ended)
                print('batch %d: %s' % (n, str(e)[:2000]), flush=True)
                failed.append(('batch', n))
                continue
            took += t
            for l in lines:
                print('batch %d: %s' % (n, l), flush=True)
                if l.startswith('DIFF'):
                    failed.append(l)
            if not any(l.startswith('DONE') for l in lines):
                print('batch %d: no result (the program stopped?)' % n, flush=True)
                failed.append(('batch', n))
            done += len(b)
    print('tested %d functions, %d failures, %.0f s in QEMU' % (done, len(failed), took))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
