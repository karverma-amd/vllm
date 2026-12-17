# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at cb55b491b, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/runtime/code_objects.py
"""A compiled FlyDSL launcher's code objects: the ELF objects of the binary a
launcher compiled last, read through FlyDSL's MLIR bindings (`_last_compiled`,
its module text `_ir_text`: FlyDSL keeps no public handle on them). A reader
right after a compile reads that compile's code objects and no other
specialization's."""

from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu


class CodeObjectError(RuntimeError):
    """A compiled binary the reader cannot find or read."""


def code_objects(module_text: str) -> list[bytes]:
    """Every object of every `gpu.binary` of a compiled module, each an ELF
    code object; raises if there is none."""
    out = []

    def visit(op):
        if op.name == "gpu.binary":
            for obj in ir.ArrayAttr(op.attributes["objects"]):
                out.append(gpu.ObjectAttr(obj).object)
        return ir.WalkResult.ADVANCE

    with ir.Context() as ctx:
        ctx.enable_multithreading(False)
        ctx.load_all_available_dialects()
        ir.Module.parse(module_text).operation.walk(visit)
    if not out:
        raise CodeObjectError("no gpu.binary object in the compiled module")
    for obj in out:
        if not isinstance(obj, (bytes, bytearray)) or not obj.startswith(b"\x7fELF"):
            raise CodeObjectError("a gpu.binary object is not an ELF code object")
    return [bytes(obj) for obj in out]


def launcher_code_objects(launcher) -> list[bytes]:
    """`code_objects` of a launcher's last compiled artifact. Raises if the
    launcher compiled none: an unread binary must not pass for a clean one."""
    last = getattr(launcher, "_last_compiled", None)
    if last is None:
        raise CodeObjectError(f"{launcher!r}: no compiled binary to read")
    return code_objects(last[1]._ir_text)
