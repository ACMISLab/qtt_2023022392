/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5967
 * Dataset record id: teacher::codenet_fff391b07bb09ac5_simple_seed::grounded_direct_v1
 * sample_id: codenet_fff391b07bb09ac5_simple_seed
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
int parse_unit_sum(const char *s, const char unit[4]) {
    int sum = 0;
    for (int i = 0, d = 1; i < 4; ++i, d *= 10) {
        int p = -1;
        for (int j = 0; s[j] != '\0'; ++j) {
            if (s[j] == unit[i]) {
                p = j;
                break;
            }
        }
        if (p == 0) {
            sum += d;
        } else if (p > 0) {
            char c = s[p - 1];
            if (c >= '0' && c <= '9') {
                sum += (c - '0') * d;
            } else {
                sum += d;
            }
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_unit_sum(const char *s, const char unit[4])
{
    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }

    const uint8_t u0 = (uint8_t)unit[0];
    const uint8_t u1 = (uint8_t)unit[1];
    const uint8_t u2 = (uint8_t)unit[2];
    const uint8_t u3 = (uint8_t)unit[3];

    int p0 = -1;
    int p1 = -1;
    int p2 = -1;
    int p3 = -1;

    const size_t nbytes = (size_t)len;
    for (size_t off = 0; off < nbytes && (p0 < 0 || p1 < 0 || p2 < 0 || p3 < 0); ) {
        const size_t vl = __riscv_vsetvl_e8m8(nbytes - off);
        const vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(s + off), vl);

        if (p0 < 0) {
            const vbool1_t m0 = __riscv_vmseq_vx_u8m8_b1(v, u0, vl);
            const long idx0 = __riscv_vfirst_m_b1(m0, vl);
            if (idx0 >= 0) p0 = (int)(off + (size_t)idx0);
        }
        if (p1 < 0) {
            const vbool1_t m1 = __riscv_vmseq_vx_u8m8_b1(v, u1, vl);
            const long idx1 = __riscv_vfirst_m_b1(m1, vl);
            if (idx1 >= 0) p1 = (int)(off + (size_t)idx1);
        }
        if (p2 < 0) {
            const vbool1_t m2 = __riscv_vmseq_vx_u8m8_b1(v, u2, vl);
            const long idx2 = __riscv_vfirst_m_b1(m2, vl);
            if (idx2 >= 0) p2 = (int)(off + (size_t)idx2);
        }
        if (p3 < 0) {
            const vbool1_t m3 = __riscv_vmseq_vx_u8m8_b1(v, u3, vl);
            const long idx3 = __riscv_vfirst_m_b1(m3, vl);
            if (idx3 >= 0) p3 = (int)(off + (size_t)idx3);
        }

        off += vl;
    }

    int sum = 0;
    int d = 1;

    if (p0 == 0) {
        sum += d;
    } else if (p0 > 0) {
        const char c = s[p0 - 1];
        if (c >= '0' && c <= '9') sum += (c - '0') * d;
        else sum += d;
    }
    d *= 10;

    if (p1 == 0) {
        sum += d;
    } else if (p1 > 0) {
        const char c = s[p1 - 1];
        if (c >= '0' && c <= '9') sum += (c - '0') * d;
        else sum += d;
    }
    d *= 10;

    if (p2 == 0) {
        sum += d;
    } else if (p2 > 0) {
        const char c = s[p2 - 1];
        if (c >= '0' && c <= '9') sum += (c - '0') * d;
        else sum += d;
    }
    d *= 10;

    if (p3 == 0) {
        sum += d;
    } else if (p3 > 0) {
        const char c = s[p3 - 1];
        if (c >= '0' && c <= '9') sum += (c - '0') * d;
        else sum += d;
    }

    return sum;
}
