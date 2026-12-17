#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Replay a single Intel PIN trace: RCX -> RAX (Windows x64).

Expected records: mr:<address>:<size>:<value>, r:<16 registers>,
i:<address>:<size>:<hex bytes>, in that order for each instruction.
The recorded trace must be from one contiguous thread/path.
"""

import argparse
import sys
from pathlib import Path

from triton import ARCH, EXCEPTION, MODE, Instruction, MemoryAccess, TritonContext

REGS = (
    "rax", "rbx", "rcx", "rdx", "rdi", "rsi", "rbp", "rsp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
INPUTS = {1: "cl", 2: "cx", 4: "ecx", 8: "rcx"}
OUTPUTS = {1: "al", 2: "ax", 4: "eax", 8: "rax"}


def records(path):
    regs = None
    reads = []
    with open(path, "r", encoding="utf-8-sig") as src:
        for lineno, raw in enumerate(src, 1):
            fields = raw.strip().split(":")
            kind = fields[0]
            try:
                if kind == "mr":
                    if len(fields) != 4:
                        raise ValueError("expected mr:addr:size:value")
                    addr, size, value = int(fields[1], 16), int(fields[2]), int(fields[3], 16)
                    if size not in (1, 2, 4, 8) or not 0 <= value < 1 << (size * 8):
                        raise ValueError("invalid memory read")
                    reads.append((addr, size, value))
                elif kind == "r":
                    if regs is not None or len(fields) != 17:
                        raise ValueError("expected one snapshot with 16 GPRs")
                    regs = [int(v, 16) for v in fields[1:]]
                    if any(not 0 <= v < 1 << 64 for v in regs):
                        raise ValueError("invalid x64 register value")
                elif kind == "i":
                    if regs is None or len(fields) != 4:
                        raise ValueError("instruction is missing a register snapshot")
                    addr, size = int(fields[1], 16), int(fields[2])
                    opcode = bytes.fromhex(fields[3])
                    if len(opcode) != size or not 1 <= size <= 15:
                        raise ValueError("invalid instruction size")
                    yield lineno, addr, opcode, regs, reads
                    regs = None
                    reads = []
                # Ignore blank lines and unrelated launcher messages.
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    if regs is not None or reads:
        raise ValueError("incomplete record at end of trace")


class Replay:
    def __init__(self, args):
        self.args = args
        self.ctx = TritonContext(ARCH.X86_64)
        self.ctx.setMode(MODE.AST_OPTIMIZATIONS, True)
        self.ctx.setMode(MODE.CONSTANT_FOLDING, True)
        # Keep byte-level synchronization explicit.
        self.ctx.setMode(MODE.ALIGNED_MEMORY, False)
        self.count = 0
        self.reg_mismatches = 0
        self.mem_mismatches = 0
        self.rip_mismatches = 0
        self.last_ip = None
        self.input_value = None

    def warn(self, kind, where, expected, actual):
        if kind == "REG":
            self.reg_mismatches += 1
        elif kind == "MEM":
            self.mem_mismatches += 1
        else:
            self.rip_mismatches += 1
        total = self.reg_mismatches + self.mem_mismatches + self.rip_mismatches
        message = (
            f"[!] {kind} mismatch at step {self.count + 1}, "
            f"{where}: Triton={actual:#x}, PIN={expected:#x}"
        )
        if self.args.strict:
            raise RuntimeError(message)
        if total <= 20:
            print(message)

    def sync_regs(self, regs, ip):
        ctx = self.ctx
        for name, value in zip(REGS, regs):
            reg = getattr(ctx.registers, name)
            if self.count == 0:
                ctx.setConcreteRegisterValue(reg, value)
                continue

            # Validate the actual symbolic expression, not just its seed.
            node = ctx.getRegisterAst(reg)
            actual = node.evaluate()
            if actual != value:
                if node.isSymbolized():
                    raise RuntimeError(
                        f"Symbolic register mismatch before {ip:#x}: {name}, "
                        f"Triton={actual:#x}, PIN={value:#x}. "
                        "Stopping instead of destroying the symbolic dependency."
                    )
                self.warn("REG", f"{ip:#x}/{name}", value, actual)
                ctx.setConcreteRegisterValue(reg, value)
                ctx.concretizeRegister(reg)

    def sync_memory(self, reads, ip):
        ctx = self.ctx
        for addr, size, value in reads:
            # Little endian: preserve symbolic bytes in overlapping reads.
            for offset in range(size):
                a = addr + offset
                byte = (value >> (offset * 8)) & 0xFF
                cell = MemoryAccess(a, 1)
                if ctx.isMemorySymbolized(cell):
                    actual = ctx.getMemoryAst(cell).evaluate()
                    if actual != byte:
                        raise RuntimeError(
                            f"Symbolic memory mismatch before {ip:#x} at {a:#x}: "
                            f"Triton={actual:#x}, PIN={byte:#x}."
                        )
                    continue

                defined = ctx.isConcreteMemoryValueDefined(cell)
                if defined:
                    actual = ctx.getMemoryAst(cell).evaluate()
                    if actual == byte:
                        continue
                    self.warn("MEM", f"{ip:#x}/{a:#x}", byte, actual)
                ctx.setConcreteMemoryValue(a, byte)
                ctx.concretizeMemory(cell)

    def step(self, ip, opcode, regs, reads):
        ctx = self.ctx
        if self.count:
            predicted = ctx.getRegisterAst(ctx.registers.rip).evaluate()
            if predicted != ip:
                self.warn("RIP", f"after {self.last_ip:#x}", ip, predicted)
                ctx.setConcreteRegisterValue(ctx.registers.rip, ip)
                ctx.concretizeRegister(ctx.registers.rip)
        else:
            ctx.setConcreteRegisterValue(ctx.registers.rip, ip)
            if self.args.rflags is not None:
                ctx.setConcreteRegisterValue(ctx.registers.eflags, self.args.rflags & 0xFFFFFFFF)

        self.sync_regs(regs, ip)
        self.sync_memory(reads, ip)

        if not self.count:
            reg = getattr(ctx.registers, INPUTS[self.args.symsize])
            self.input_value = ctx.getConcreteRegisterValue(reg)
            ctx.symbolizeRegister(reg, "x")
            print(f"[+] Symbolic input: {reg.getName().upper()} = x ({self.input_value:#x})")

        inst = Instruction(ip, opcode)
        status = ctx.processing(inst)
        if status != EXCEPTION.NO_FAULT:
            raise RuntimeError(f"Triton fault at {ip:#x}: {inst}; status={status}")
        self.count += 1
        self.last_ip = ip

    def run(self):
        for lineno, ip, opcode, regs, reads in records(self.args.trace1):
            try:
                self.step(ip, opcode, regs, reads)
            except Exception as exc:
                raise RuntimeError(f"Trace line {lineno}: {exc}") from exc
        if not self.count:
            raise RuntimeError("No complete instructions in trace")

    def result(self):
        ctx = self.ctx
        reg = getattr(ctx.registers, OUTPUTS[self.args.out_size])
        expr = ctx.getRegisterAst(reg)
        expanded = ctx.getAstContext().unroll(expr)
        prefix = Path(self.args.out_prefix) if self.args.out_prefix else Path(self.args.trace1).with_suffix("")
        prefix.parent.mkdir(parents=True, exist_ok=True)

        print(f"[+] Instructions executed: {self.count}")
        print(f"[+] Output register: {reg.getName().upper()}")
        print(f"[+] Return value: {expr.evaluate():#x}")
        print(f"[+] Mismatches: REG={self.reg_mismatches}, MEM={self.mem_mismatches}, RIP={self.rip_mismatches}")

        if self.reg_mismatches or self.mem_mismatches or self.rip_mismatches:
            print("[!] Concrete resynchronizations occurred. Treat the result as provisional.")
        if not expanded.isSymbolized():
            print("[!] Output is constant on this replay; no dependency on x was recovered.")

        def save(suffix, data):
            path = Path(str(prefix) + suffix)
            path.write_text(str(data) + "\n", encoding="utf-8")
            print(f"[+] Saved: {path}")

        save(".ast.txt", expanded)
        chosen = expr
        if expanded.isSymbolized() and not self.args.no_synth:
            try:
                synth = ctx.synthesize(expr)
                if synth is not None:
                    # Do not silently accept even a seed-inconsistent synthesis.
                    if synth.evaluate() == expr.evaluate():
                        chosen = synth
                        save(".synth.txt", synth)
                    else:
                        print("[!] Synthesis returned a different concrete value; discarded")
            except Exception as exc:
                print(f"[!] Synthesis unavailable: {exc}")

        display = str(expanded)
        print("[+] Devirt expr:", display if len(display) <= 500 else display[:500] + " ...")
        try:
            llvm = ctx.liftToLLVM(chosen)
            save(".ll", llvm)
            print("\n[+] LLVM IR ==============================\n")
            print(llvm)
        except Exception as exc:
            print(f"[!] LLVM lifting unavailable: {exc}")

        print("[!] Single recorded path only. Final register is emulated, not independently logged.")
        if self.args.rflags is None:
            print("[!] Initial RFLAGS absent; dependencies on incoming flags are not validated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace1", required=True, help="Intel PIN trace")
    parser.add_argument("--symsize", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--out-size", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--out-prefix", help="Prefix for AST / LLVM files")
    parser.add_argument("--strict", action="store_true", help="Stop at any replay mismatch")
    parser.add_argument("--no-synth", action="store_true", help="Skip synthesis")
    parser.add_argument("--rflags", type=lambda x: int(x, 0), help="Known initial RFLAGS")
    args = parser.parse_args()
    try:
        replay = Replay(args)
        replay.run()
        replay.result()
    except Exception as exc:
        print(f"[-] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
