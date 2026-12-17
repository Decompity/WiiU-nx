ENTRY(_start)
SECTIONS
{
	. = 0x40200000;
	.text : { *(.text.start) *(.text .text.*) }
	.rodata : { *(.rodata .rodata.*) }
	.data : { *(.data .data.*) }
	.got : { *(.got .got.*) }
	.bss (NOLOAD) : { __bss_start = .; *(.bss .bss.* COMMON) __bss_end = .; }
	. = ALIGN(4096);
	l1_table = .; . += 4096;
	l2_guest = .; . += 4096;
	l3_alias = .; . += 4096;
	l3_stray = .; . += 4096;
	. += 0x100000;
	__stack_top = .;
	__heap_start = .;
}
