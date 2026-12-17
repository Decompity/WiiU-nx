// Bare-metal start for the a64 differential test (QEMU -M virt, EL1, semihosting).
// Turns on the FPU and the MMU (identity map of RAM as normal memory: the guest's code does unaligned loads, which fault with
// the MMU off), then calls main and exits through semihosting with its result.
	.section .text.start, "ax"
	.global _start
_start:
	ldr	x0, =__stack_top
	mov	sp, x0
	mov	x0, #(3 << 20)
	msr	cpacr_el1, x0
	isb
	adr	x0, vectors
	msr	vbar_el1, x0
	isb
	bl	mmu_tables
	ldr	x0, =0xff00		// attr0: device nGnRnE, attr1: normal write-back
	msr	mair_el1, x0
	// T0SZ 25 (39-bit VA, walks start at level 1), inner/outer write-back, inner shareable, 4 KB granule, no TTBR1 walks
	ldr	x0, =(25 | (1 << 8) | (1 << 10) | (3 << 12) | (1 << 23))
	msr	tcr_el1, x0
	adrp	x0, l1_table
	msr	ttbr0_el1, x0
	tlbi	vmalle1
	dsb	sy
	isb
	mrs	x0, sctlr_el1
	orr	x0, x0, #1		// M
	orr	x0, x0, #(1 << 2)	// C
	orr	x0, x0, #(1 << 12)	// I
	bic	x0, x0, #2		// A: no alignment faults
	msr	sctlr_el1, x0
	isb
	bl	main
	// SYS_EXIT with ADP_Stopped_ApplicationExit and main's result
	adrp	x1, exit_block
	add	x1, x1, :lo12:exit_block
	str	x0, [x1, #8]
	mov	w0, #0x18
	hlt	#0xf000
1:	b	1b

	// Any exception: print ESR, ELR and FAR, then exit with 1 (else a fault would spin forever in QEMU)
	.p2align 11
vectors:
	.rept 16
	b	fault
	.p2align 7
	.endr
fault:
	ldr	x0, =__stack_top
	mov	sp, x0
	mrs	x0, esr_el1
	mrs	x1, elr_el1
	mrs	x2, far_el1
	bl	fault_report
	adrp	x1, exit_block
	add	x1, x1, :lo12:exit_block
	mov	x0, #1
	str	x0, [x1, #8]
	mov	w0, #0x18
	hlt	#0xf000
2:	b	2b

	.global semi_write0
semi_write0:
	mov	x1, x0
	mov	w0, #0x04
	hlt	#0xf000
	ret

	.data
	.p2align 3
exit_block:
	.quad	0x20026
	.quad	0
