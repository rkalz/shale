#!/usr/bin/env python3
"""Refine `rag_retro_sdks.txt` with alias expansion and per-platform SDK cards.

Idempotent transformations:
  1. Enrich the 16 console/handheld hardware cards with index-time abbreviations
     (Doc2Query-lite: PS1/PSX, PS2, PS3, N64, GCN/NGC, X360, GBA, NDS, PSP, etc.)
     and core lookup terms (`hardware`, `libraries`, `SDK`, `toolchain`).
  2. Split the multi-console umbrella cards (`Open Console SDKs I` and
     `Open Console & Handheld SDKs II`) into concise per-platform SDK cards so
     no platform sits past the per-document retrieval cutoff.
  3. Preserve every other curated card and all Wikipedia CC-BY-SA passages.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_PACK = Path("/mnt/f/shale-data/rag_retro_sdks.txt")

# Map substring in hardware card header -> (header_alias_tag, opening_alias_line)
HARDWARE_ALIASES: List[Tuple[str, str, str]] = [
    (
        "PlayStation 1 (MIPS R3000A",
        "PS1 / PSX",
        "Aliases: PS1, PSX, PlayStation 1, Sony PlayStation hardware, libraries, SDK, toolchain.",
    ),
    (
        "Nintendo 64 (MIPS R4300i",
        "N64",
        "Aliases: N64, Nintendo 64 hardware, libraries, SDK, toolchain.",
    ),
    (
        "Sega Saturn (Dual SH-2",
        "Saturn",
        "Aliases: Sega Saturn, Saturn hardware, libraries, SDK, toolchain.",
    ),
    (
        "Dreamcast (SH-4",
        "DC",
        "Aliases: DC, Dreamcast, Sega Dreamcast hardware, libraries, SDK, toolchain.",
    ),
    (
        "PlayStation 2 (EE R5900",
        "PS2",
        "Aliases: PS2, PlayStation 2, Sony PlayStation 2 hardware, libraries, SDK, toolchain.",
    ),
    (
        "GameCube (Gekko PPC",
        "GCN / NGC",
        "Aliases: GCN, NGC, GameCube, Nintendo GameCube hardware, libraries, SDK, toolchain.",
    ),
    (
        "Original Xbox (Celeron SSE",
        "OG Xbox",
        "Aliases: OG Xbox, Original Xbox, Microsoft Xbox hardware, libraries, SDK, toolchain.",
    ),
    (
        "Wii (Broadway PPC",
        "Wii",
        "Aliases: Nintendo Wii, Wii hardware, libraries, SDK, toolchain.",
    ),
    (
        "Wii U (Espresso 3-Core PPC",
        "Wii U",
        "Aliases: Nintendo Wii U, Wii U hardware, libraries, SDK, toolchain.",
    ),
    (
        "Xbox 360 (Xenon 3-Core PPC",
        "X360",
        "Aliases: X360, Xbox 360, Microsoft Xbox 360 hardware, libraries, SDK, toolchain.",
    ),
    (
        "PlayStation 3 (Cell BE PPU",
        "PS3",
        "Aliases: PS3, PlayStation 3, Sony PlayStation 3 hardware, libraries, SDK, toolchain.",
    ),
    (
        "Game Boy Advance (ARM7TDMI",
        "GBA",
        "Aliases: GBA, Game Boy Advance hardware, libraries, SDK, toolchain.",
    ),
    (
        "Nintendo DS (ARM946E-S",
        "NDS",
        "Aliases: NDS, Nintendo DS hardware, libraries, SDK, toolchain.",
    ),
    (
        "PlayStation Portable (MIPS Allegrex",
        "PSP",
        "Aliases: PSP, PlayStation Portable, Sony PSP hardware, libraries, SDK, toolchain.",
    ),
    (
        "Nintendo 3DS (ARM11 MPCore",
        "3DS",
        "Aliases: 3DS, Nintendo 3DS hardware, libraries, SDK, toolchain.",
    ),
    (
        "PlayStation Vita (Cortex-A9",
        "PS Vita",
        "Aliases: PS Vita, PSVita, PlayStation Vita hardware, libraries, SDK, toolchain.",
    ),
]

SPLIT_SDK_CARDS: List[str] = [
    (
        "[Retro-SDK | Open SDK | devkitARM (GBA, NDS, Nintendo 3DS Toolchain)]\n"
        "Aliases: devkitARM, devkitPro, GBA, NDS, 3DS, arm-none-eabi-gcc, SDK, libraries, toolchain.\n"
        "Distributed via devkitPro (dkp-pacman), devkitARM is an open-source GCC cross-toolchain targeting "
        "Game Boy Advance (GBA), Nintendo DS (NDS), and Nintendo 3DS (3DS) with zero proprietary SDK code. "
        "Pairs with tonclib/libgba (GBA), libnds (NDS), and libctru/citro3d (3DS)."
    ),
    (
        "[Retro-SDK | Open SDK | devkitPPC (GameCube, Wii, Wii U Toolchain)]\n"
        "Aliases: devkitPPC, devkitPro, GCN, NGC, GameCube, Wii, Wii U, powerpc-eabi-gcc, SDK, libraries, toolchain.\n"
        "Distributed via devkitPro (dkp-pacman), devkitPPC is an open-source PowerPC GCC cross-toolchain for "
        "Nintendo GameCube (GCN), Wii, and Wii U. Pairs with libogc (GCN/Wii .dol) and wut (Wii U .rpx/.wuhb) "
        "using standard Make/CMake build workflows."
    ),
    (
        "[Retro-SDK | Open SDK | libdragon (Nintendo 64 / N64 Homebrew SDK)]\n"
        "Aliases: libdragon, N64, Nintendo 64, mips64-elf-gcc, SDK, libraries, toolchain, hardware.\n"
        "MIT/Unlicense open-source Nintendo 64 (N64) SDK using mips64-elf-gcc (CLI or Docker) to build .z64 ROMs. "
        "Provides modern rspq/rdpq command queues, tiny3d (t3d) RSP microcode, asset compression, audio/controller "
        "drivers, and n64tool/rom64 packaging."
    ),
    (
        "[Retro-SDK | Open SDK | libyaul (Sega Saturn Homebrew SDK)]\n"
        "Aliases: libyaul, Saturn, Sega Saturn, sh2eb-elf-gcc, SDK, libraries, toolchain, hardware.\n"
        "MIT-licensed open-source Sega Saturn bare-metal SDK using sh2eb-elf-gcc to build ISO/CUE images. "
        "Exposes low-level Dual SH-2 SMP helpers, VDP1/VDP2 graphics, DMAC, SMPC, and cache-coherent IPC libraries."
    ),
    (
        "[Retro-SDK | Open SDK | KallistiOS / KOS (Sega Dreamcast / DC SDK)]\n"
        "Aliases: KallistiOS, KOS, DC, Dreamcast, Sega Dreamcast, sh-elf-gcc, SDK, libraries, toolchain.\n"
        "BSD-licensed open-source Sega Dreamcast (DC) operating system and SDK using sh-elf-gcc to build .elf/.cdi "
        "images. Includes PowerVR2 (pvr_*), Maple input, AICA audio streaming, VMU/GD-ROM I/O, and dc-tool-ip/serial loading."
    ),
    (
        "[Retro-SDK | Open SDK | PSn00bSDK (PlayStation 1 / PS1 / PSX SDK)]\n"
        "Aliases: PSn00bSDK, PS1, PSX, PlayStation 1, mipsel-none-elf-gcc, SDK, libraries, toolchain, hardware.\n"
        "Open-source PlayStation 1 (PS1 / PSX) SDK using CMake and mipsel-none-elf-gcc with zero proprietary Sony code. "
        "Provides psxetc, psxgpu, psxgte, psxpad, psxcd, and psxspu libraries plus mkpsxiso to emit bootable BIN/CUE images."
    ),
    (
        "[Retro-SDK | Open SDK | ps2sdk / ps2dev (PlayStation 2 / PS2 SDK)]\n"
        "Aliases: ps2sdk, ps2dev, PS2, PlayStation 2, EE, IOP, gsKit, dmaKit, SDK, libraries, toolchain, hardware.\n"
        "AFL/BSD-licensed open-source PlayStation 2 (PS2) SDK using mips64r5900el-ps2-elf-gcc (EE), iop-gcc (IOP), "
        "and dvp-as (VU0/VU1 microcode). Includes dmaKit, gsKit, padman, fileXio, and SIF RPC libraries building .elf/.iso "
        "images for PCSX2 or OPL hardware testing."
    ),
    (
        "[Retro-SDK | Open SDK | nxdk (Original Xbox / OG Xbox Homebrew SDK)]\n"
        "Aliases: nxdk, OG Xbox, Original Xbox, NV2A, pbkit, clang, SDK, libraries, toolchain, hardware.\n"
        "MIT/BSD open-source Original Xbox (OG Xbox) SDK using clang/lld targeting i686-pc-win32 and cxbe to emit "
        "unsigned .xbe executables with zero Microsoft XDK code. Includes pbkit NV2A 3D pushbuffer drivers and SDL2 ports."
    ),
    (
        "[Retro-SDK | Open SDK | libxenon (Xbox 360 / X360 Homebrew SDK)]\n"
        "Aliases: libxenon, X360, Xbox 360, xenon-gcc, Xenos, XeLL, SDK, libraries, toolchain, hardware.\n"
        "Open-source Xbox 360 (X360) homebrew SDK using xenon-gcc to build XeLL ELF executables. Provides low-level "
        "Xenon PowerPC helpers, xe_gpu command buffers, Xenos shader support, and USB/storage/input drivers."
    ),
    (
        "[Retro-SDK | Open SDK | ps3toolchain / PSL1GHT (PlayStation 3 / PS3 SDK)]\n"
        "Aliases: ps3toolchain, PSL1GHT, PS3, PlayStation 3, Cell, PPU, SPU, RSX, SDK, libraries, toolchain, hardware.\n"
        "Open-source PlayStation 3 (PS3) SDK pairing ppu-gcc and spu-gcc with zero proprietary Sony SDK code. "
        "Provides spu-embed, rsxutil/GCM command buffers, shader assembly, SPU DMA helpers, and .self/.pkg packaging."
    ),
    (
        "[Retro-SDK | Open SDK | pspdev / pspsdk (PlayStation Portable / PSP SDK)]\n"
        "Aliases: pspdev, pspsdk, PSP, PlayStation Portable, Allegrex, VFPU, psp-gcc, SDK, libraries, toolchain.\n"
        "BSD-licensed open-source PlayStation Portable (PSP) SDK using psp-gcc to build PRX and EBOOT.PBP packages "
        "via mksfoex/pack-pbp. Includes sceGu/sceGum graphics and VFPU matrix libraries plus kernel/audio/input APIs."
    ),
    (
        "[Retro-SDK | Open SDK | VitaSDK (PlayStation Vita / PS Vita Homebrew SDK)]\n"
        "Aliases: VitaSDK, PS Vita, PSVita, PlayStation Vita, vitaGL, arm-vita-eabi-gcc, SDK, libraries, toolchain.\n"
        "Open-source PlayStation Vita (PS Vita) SDK using arm-vita-eabi-gcc (-Wl,-q) with SceGxm low-level graphics "
        "and the vitaGL OpenGL/ES wrapper. Packages installable .vpk archives via vita-elf-create, vita-make-fself, "
        "vita-mksfoex, and vita-pack-vpk."
    ),
    (
        "[Retro-SDK | Open SDK | wut (Nintendo Wii U Homebrew SDK)]\n"
        "Aliases: wut, Wii U, Nintendo Wii U, devkitPPC, GX2, Espresso, SDK, libraries, toolchain, hardware.\n"
        "zlib-licensed open-source Wii U Toolchain (wut) built on devkitPPC and CMake (wut_create_rpx / wut_create_wuhb). "
        "Exposes GX2 graphics, VPADRead GamePad input, core/audio/FS APIs for Aroma hardware or Cemu testing."
    ),
    (
        "[Retro-SDK | Open SDK | libctru / citro3d (Nintendo 3DS Homebrew SDK)]\n"
        "Aliases: libctru, citro3d, citro2d, 3DS, Nintendo 3DS, devkitARM, PICA200, picasso, SDK, libraries, toolchain.\n"
        "zlib-licensed open-source Nintendo 3DS (3DS) SDK built on devkitARM (arm-none-eabi-gcc). Provides system/UI "
        "services (libctru), PICA200 3D/2D rendering (citro3d/citro2d), picasso vertex-shader assembly (.shbin), "
        "and 3dsxtool/makerom packaging (.3dsx/.cia)."
    ),
]

_UMBRELLA_MARKERS = (
    "Open Console SDKs I (",
    "Open Console & Handheld SDKs II (",
)
_SPLIT_MARKER = "[Retro-SDK | Open SDK | "


def enrich_hardware_card(block: str) -> Tuple[str, bool]:
    lines = block.splitlines()
    if not lines:
        return block, False
    hdr = lines[0]
    for match_sub, alias_tag, alias_line in HARDWARE_ALIASES:
        if match_sub in hdr:
            changed = False
            if alias_tag not in hdr and hdr.endswith("]"):
                # Insert alias tag cleanly before closing bracket
                hdr = re.sub(r"\]$", f" | {alias_tag}]", hdr)
                lines[0] = hdr
                changed = True
            if len(lines) < 2 or not lines[1].startswith("Aliases: "):
                lines.insert(1, alias_line)
                changed = True
            return "\n".join(lines), changed
    return block, False


def refine_pack(path: Path) -> Dict[str, int]:
    raw = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]

    out_blocks: List[str] = []
    aliased_count = 0
    umbrella_removed = 0
    already_split = any(b.startswith(_SPLIT_MARKER) for b in blocks)
    inserted_split = False

    for blk in blocks:
        hdr = blk.splitlines()[0]
        if any(m in hdr for m in _UMBRELLA_MARKERS):
            umbrella_removed += 1
            if not inserted_split and not already_split:
                out_blocks.extend(SPLIT_SDK_CARDS)
                inserted_split = True
            continue
        new_blk, changed = enrich_hardware_card(blk)
        if changed:
            aliased_count += 1
        out_blocks.append(new_blk)

    # If umbrella cards were absent and split cards were not yet present, append them.
    if not already_split and not inserted_split:
        out_blocks.extend(SPLIT_SDK_CARDS)
        inserted_split = True

    body = "\n\n".join(out_blocks) + "\n\n"
    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text(body, encoding="utf-8", newline="\n")
    tmp.replace(path)

    return {
        "in_passages": len(blocks),
        "out_passages": len(out_blocks),
        "aliased_cards": aliased_count,
        "umbrella_removed": umbrella_removed,
        "split_cards_added": len(SPLIT_SDK_CARDS) if inserted_split else 0,
        "out_bytes": path.stat().st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Refine rag_retro_sdks.txt with aliases and split SDK cards.")
    ap.add_argument("--path", default=str(DEFAULT_PACK))
    args = ap.parse_args()
    p = Path(args.path)
    if not p.exists():
        raise SystemExit(f"Missing pack: {p}")
    stats = refine_pack(p)
    print(f"[RETRO-REFINE] {p}: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
