#!/usr/bin/env python3
"""Generate an unsigned Windows Security Catalog (CodeIntegrity.cat) for a PE executable."""

import argparse
import hashlib
import os
import struct
import time


def der_len(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(b)]) + b


def der_tlv(tag: int, val: bytes) -> bytes:
    return bytes([tag]) + der_len(len(val)) + val


def der_oid(oid_str: str) -> bytes:
    parts = [int(x) for x in oid_str.split(".")]
    out = bytearray([40 * parts[0] + parts[1]])
    for p in parts[2:]:
        if p == 0:
            out.append(0)
        else:
            chunks = []
            while p > 0:
                chunks.append(p & 0x7F)
                p >>= 7
            for idx in range(len(chunks) - 1, -1, -1):
                b = chunks[idx] | (0x80 if idx > 0 else 0)
                out.append(b)
    return der_tlv(0x06, bytes(out))


def pe_authenticode_sha256(pe_path: str) -> bytes:
    data = open(pe_path, "rb").read()
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    opt_off = e_lfanew + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    checksum_off = opt_off + 64
    cert_dd_off = opt_off + (144 if magic == 0x20B else 128)
    cert_off, cert_sz = struct.unpack_from("<II", data, cert_dd_off)
    end_off = cert_off if (cert_off > 0 and cert_sz > 0) else len(data)

    h = hashlib.sha256()
    h.update(data[:checksum_off])
    h.update(data[checksum_off + 4:cert_dd_off])
    h.update(data[cert_dd_off + 8:end_off])
    return h.digest()


def build_unsigned_cat(pe_digest: bytes, list_id: bytes) -> bytes:
    oid_pkcs7_signed_data = der_oid("1.2.840.113549.1.7.2")
    oid_sha256 = der_oid("2.16.840.1.101.3.4.2.1")
    oid_ctl = der_oid("1.3.6.1.4.1.311.10.1")
    oid_cat_list = der_oid("1.3.6.1.4.1.311.12.1.1")
    oid_cat_member2 = der_oid("1.3.6.1.4.1.311.12.1.3")
    oid_memberinfo2 = der_oid("1.3.6.1.4.1.311.12.2.3")
    oid_spc_indirect = der_oid("1.3.6.1.4.1.311.2.1.4")
    oid_spc_pe_image = der_oid("1.3.6.1.4.1.311.2.1.15")

    der_null = der_tlv(0x05, b"")
    sha256_alg = der_tlv(0x30, oid_sha256 + der_null)

    # SubjectUsage: SEQUENCE { OID 1.3.6.1.4.1.311.12.1.1 }
    subject_usage = der_tlv(0x30, oid_cat_list)
    # EffectiveDate: UTCTime YYMMDDHHMMSSZ
    utc_str = time.strftime("%y%m%d%H%M%SZ", time.gmtime()).encode("ascii")
    eff_date = der_tlv(0x17, utc_str)
    # SubjectAlgorithm: SEQUENCE { OID 1.3.6.1.4.1.311.12.1.3, NULL }
    subj_alg = der_tlv(0x30, oid_cat_member2 + der_null)

    # Attribute 1: CAT_MEMBERINFO2_OBJID (1.3.6.1.4.1.311.12.2.3) -> SET { [0] "" }
    attr_memberinfo2 = der_tlv(0x30, oid_memberinfo2 + der_tlv(0x31, der_tlv(0x80, b"")))

    # Attribute 2: SPC_INDIRECT_DATA_OBJID (1.3.6.1.4.1.311.2.1.4)
    # SpcPeImageData: SEQUENCE { BIT STRING 0 (00), [0] { [2] { [0] "" } } }
    spc_pe_data = der_tlv(0x30, der_tlv(0x03, b"\x00") + der_tlv(0xA0, der_tlv(0xA2, der_tlv(0x80, b""))))
    spc_attr_type_val = der_tlv(0x30, oid_spc_pe_image + spc_pe_data)
    digest_info = der_tlv(0x30, sha256_alg + der_tlv(0x04, pe_digest))
    spc_indirect = der_tlv(0x30, spc_attr_type_val + digest_info)
    attr_spc = der_tlv(0x30, oid_spc_indirect + der_tlv(0x31, spc_indirect))

    # TrustedSubject: SEQUENCE { OCTET STRING pe_digest, SET { attr_memberinfo2, attr_spc } }
    trusted_subj = der_tlv(0x30, der_tlv(0x04, pe_digest) + der_tlv(0x31, attr_memberinfo2 + attr_spc))
    trusted_subjects = der_tlv(0x30, trusted_subj)

    # CertificateTrustList
    ctl = der_tlv(0x30, subject_usage + der_tlv(0x04, list_id) + eff_date + subj_alg + trusted_subjects)
    encap_content = der_tlv(0x30, oid_ctl + der_tlv(0xA0, ctl))

    # Unsigned PKCS#7 SignedData ContentInfo
    signed_data = der_tlv(
        0x30,
        der_tlv(0x02, b"\x01")          # version = 1
        + der_tlv(0x31, sha256_alg)     # digestAlgorithms
        + encap_content                 # contentInfo (CTL)
        + der_tlv(0x31, b""),           # signerInfos = empty
    )
    return der_tlv(0x30, oid_pkcs7_signed_data + der_tlv(0xA0, signed_data))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pe_path")
    ap.add_argument("out_cat")
    args = ap.parse_args()

    digest = pe_authenticode_sha256(args.pe_path)
    list_id = hashlib.md5(digest).digest()
    cat_bytes = build_unsigned_cat(digest, list_id)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_cat)), exist_ok=True)
    with open(args.out_cat, "wb") as f:
        f.write(cat_bytes)
    print(f"[CAT] Generated {args.out_cat} ({len(cat_bytes)} bytes, PE SHA256={digest.hex()})")


if __name__ == "__main__":
    main()