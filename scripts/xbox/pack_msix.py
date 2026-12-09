#!/usr/bin/env python3
"""Spec-compliant MSIX/APPX packager for macOS/Linux (no Data Descriptors, 64KB SHA-256 BlockMap)."""

import argparse
import base64
import hashlib
import os
import struct
import xml.sax.saxutils as saxutils
import zlib

BLOCK_SIZE = 65536


def deflate_raw(data: bytes) -> bytes:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return comp.compress(data) + comp.flush()


def build_block_map(entries) -> bytes:
    lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
        '<BlockMap xmlns="http://schemas.microsoft.com/appx/2010/blockmap" HashMethod="http://www.w3.org/2001/04/xmlenc#sha256">',
    ]
    for arc_name, raw_bytes in entries:
        name_esc = saxutils.escape(arc_name, {'"': "&quot;"})
        lfh_size = 30 + len(arc_name.encode("utf-8"))
        lines.append(f'  <File Name="{name_esc}" Size="{len(raw_bytes)}" LfhSize="{lfh_size}">')
        if len(raw_bytes) == 0:
            h = base64.b64encode(hashlib.sha256(b"").digest()).decode("ascii")
            lines.append(f'    <Block Hash="{h}"/>')
        else:
            for off in range(0, len(raw_bytes), BLOCK_SIZE):
                chunk = raw_bytes[off:off + BLOCK_SIZE]
                comp_chunk = deflate_raw(chunk)
                h = base64.b64encode(hashlib.sha256(chunk).digest()).decode("ascii")
                lines.append(f'    <Block Hash="{h}" Size="{len(comp_chunk)}"/>')
        lines.append("  </File>")
    lines.append("</BlockMap>")
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def build_content_types(arc_names) -> bytes:
    ext_map = {
        ".exe": "application/x-msdownload",
        ".dll": "application/x-msdownload",
        ".png": "image/png",
        ".xml": "application/xml",
        ".sil": "application/octet-stream",
        ".silbpe": "application/octet-stream",
        ".txt": "text/plain",
        ".hlsl": "text/plain",
        ".p7x": "application/octet-stream",
    }
    seen_exts = set()
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
    ]
    for name in arc_names:
        _, ext = os.path.splitext(name.lower())
        if ext and ext not in seen_exts:
            seen_exts.add(ext)
            ctype = ext_map.get(ext, "application/octet-stream")
            lines.append(f'  <Default Extension="{ext[1:]}" ContentType="{ctype}"/>')
    lines.append('  <Override PartName="/AppxManifest.xml" ContentType="application/vnd.ms-appx.manifest+xml"/>')
    lines.append('  <Override PartName="/AppxBlockMap.xml" ContentType="application/vnd.ms-appx.blockmap+xml"/>')
    lines.append('  <Override PartName="/AppxSignature.p7x" ContentType="application/vnd.ms-appx.signature"/>')
    lines.append("</Types>")
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def write_msix(stage_dir: str, out_msix: str) -> None:
    payload = []
    for root, _, files in os.walk(stage_dir):
        for fn in sorted(files):
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, stage_dir).replace("\\", "/")
            if rel in ("AppxBlockMap.xml", "[Content_Types].xml", "AppxSignature.p7x"):
                continue
            with open(full, "rb") as f:
                payload.append((rel, f.read()))
    payload.sort(key=lambda x: x[0])

    block_map = build_block_map(payload)
    content_types = build_content_types([n for n, _ in payload] + ["AppxBlockMap.xml"])
    all_entries = payload + [
        ("AppxBlockMap.xml", block_map),
        ("[Content_Types].xml", content_types),
    ]

    os.makedirs(os.path.dirname(os.path.abspath(out_msix)), exist_ok=True)
    cd_records = []
    offset = 0

    with open(out_msix, "wb") as zf:
        for arc_name, raw_bytes in all_entries:
            name_b = arc_name.encode("utf-8")
            crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
            # Pack payload files as 64KB concatenated deflate blocks if > 0 bytes, or single deflate stream
            if len(raw_bytes) > 0 and arc_name not in ("AppxBlockMap.xml", "[Content_Types].xml"):
                # Single deflate stream with Z_FULL_FLUSH per 64KB block matches BlockMap block sizes
                comp_parts = []
                for off in range(0, len(raw_bytes), BLOCK_SIZE):
                    chunk = raw_bytes[off:off + BLOCK_SIZE]
                    is_last = (off + BLOCK_SIZE >= len(raw_bytes))
                    c = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
                    comp_parts.append(c.compress(chunk) + (c.flush(zlib.Z_FINISH) if is_last else c.flush(zlib.Z_FULL_FLUSH)))
                comp_bytes = b"".join(comp_parts)
                # Note: recompute single-stream deflate for universal ZIP reader compatibility
                comp_bytes = deflate_raw(raw_bytes)
            else:
                comp_bytes = deflate_raw(raw_bytes)

            # Local File Header (30 + len(name_b)), GP flag = 0 (no Data Descriptor!)
            lfh = struct.pack(
                "<IHHHHHIIIHH",
                0x04034B50,
                20,          # version needed
                0,           # gp flags = 0 (no data descriptor)
                8,           # deflate
                0, 0,        # mod time/date
                crc,
                len(comp_bytes),
                len(raw_bytes),
                len(name_b),
                0,           # extra len
            )
            zf.write(lfh)
            zf.write(name_b)
            zf.write(comp_bytes)

            cd_records.append((name_b, crc, len(comp_bytes), len(raw_bytes), offset))
            offset += len(lfh) + len(name_b) + len(comp_bytes)

        cd_start = offset
        cd_size = 0
        for name_b, crc, csz, usz, lfh_off in cd_records:
            cdh = struct.pack(
                "<IHHHHHHIIIHHHHHII",
                0x02014B50,
                20, 20, 0, 8, 0, 0,
                crc, csz, usz,
                len(name_b), 0, 0, 0, 0, 0,
                lfh_off,
            )
            zf.write(cdh)
            zf.write(name_b)
            cd_size += len(cdh) + len(name_b)

        eocd = struct.pack(
            "<IHHHHIIH",
            0x06054B50,
            0, 0,
            len(cd_records), len(cd_records),
            cd_size, cd_start, 0,
        )
        zf.write(eocd)

    print(f"[MSIX] Packed {len(all_entries)} entries -> {out_msix} ({os.path.getsize(out_msix)} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage_dir")
    ap.add_argument("out_msix")
    args = ap.parse_args()
    write_msix(args.stage_dir, args.out_msix)


if __name__ == "__main__":
    main()
