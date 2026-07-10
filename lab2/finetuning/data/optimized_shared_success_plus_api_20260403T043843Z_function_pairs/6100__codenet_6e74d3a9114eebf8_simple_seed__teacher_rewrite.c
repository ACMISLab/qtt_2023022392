/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6100
 * Dataset record id: teacher::codenet_6e74d3a9114eebf8_simple_seed::whitelist_strict_v1
 * sample_id: codenet_6e74d3a9114eebf8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int parse_int_simple(const char *s) {
    int i = 0;
    int ret = 0;
    int m = 0;

    while (s[i] && (s[i] < '0' || s[i] > '9')) {
        if (s[i] == '-') m = 1;
        i++;
    }
    while (s[i] >= '0' && s[i] <= '9') {
        ret = ret * 10 + (s[i] - '0');
        i++;
    }
    if (m) ret = -ret;
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_int_simple(const char *s)
{
    size_t len = 0;
    while (s[len]) {
        len++;
    }

    size_t pos = 0;
    size_t start = len;
    while (pos < len) {
        size_t vl = __riscv_vsetvl_e8m1(len - pos);
        vuint8m1_t vc = __riscv_vle8_v_u8m1((const uint8_t *)(s + pos), vl);
        vuint8m1_t vd = __riscv_vsub_vx_u8m1(vc, (uint8_t)'0', vl);
        vbool8_t mdig = __riscv_vmsleu_vx_u8m1_b8(vd, 9u, vl);
        long first = __riscv_vfirst_m_b8(mdig, vl);
        if (first >= 0) {
            start = pos + (size_t)first;
            break;
        }
        pos += vl;
    }

    int m = 0;
    {
        size_t vlmax = __riscv_vsetvlmax_e8m1();
        vbool8_t macc = __riscv_vmclr_m_b8(vlmax);

        size_t off = 0;
        while (off + vlmax <= start) {
            vuint8m1_t vc = __riscv_vle8_v_u8m1((const uint8_t *)(s + off), vlmax);
            vbool8_t mm = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'-', vlmax);
            macc = __riscv_vmor_mm_b8(macc, mm, vlmax);
            off += vlmax;
        }

        if (__riscv_vcpop_m_b8(macc, vlmax) != 0) {
            m = 1;
        }
        for (; off < start; ++off) {
            if (s[off] == '-') {
                m = 1;
                break;
            }
        }
    }

    int ret = 0;
    size_t i = start;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        if (c < (unsigned char)'0' || c > (unsigned char)'9') {
            break;
        }
        ret = ret * 10 + (int)(c - (unsigned char)'0');
        i++;
    }

    if (m) {
        ret = -ret;
    }
    return ret;
}
