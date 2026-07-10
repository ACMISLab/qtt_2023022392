/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3455
 * Dataset record id: teacher::codenet_831ab1e2f58a21f5_simple_seed::grounded_direct_v1
 * sample_id: codenet_831ab1e2f58a21f5_simple_seed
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
int mcxi_value(const char *m, const char mcxi[4], const int mcxiK[4]) {
    int res = 0;
    int index, x;

    for (int i = 0; i < 4; ++i) {
        x = 1;
        index = -1;
        for (int j = 0; m[j] != '\0'; ++j) {
            if (m[j] == mcxi[i]) {
                index = j;
                break;
            }
        }
        if (index != -1) {
            if (index != 0) {
                x = m[index - 1] - '0';
                if (x >= 10) {
                    x = 1;
                }
            }
            res += mcxiK[i] * x;
        }
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mcxi_value(const char *m, const char mcxi[4], const int mcxiK[4])
{
    int res = 0;

    int n = 0;
    while (m[n] != '\0') {
        ++n;
    }
    if (n == 0) {
        return 0;
    }

    const uint8_t t0 = (uint8_t)mcxi[0];
    const uint8_t t1 = (uint8_t)mcxi[1];
    const uint8_t t2 = (uint8_t)mcxi[2];
    const uint8_t t3 = (uint8_t)mcxi[3];

    int idx0 = -1;
    int idx1 = -1;
    int idx2 = -1;
    int idx3 = -1;

    const uint8_t *s = (const uint8_t *)m;
    for (int pos = 0; pos < n && (idx0 < 0 || idx1 < 0 || idx2 < 0 || idx3 < 0);) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - pos));
        vuint8m1_t v = __riscv_vle8_v_u8m1(s + pos, vl);

        if (idx0 < 0) {
            vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(v, t0, vl);
            long first = __riscv_vfirst_m_b8(m0, vl);
            if (first >= 0) idx0 = pos + (int)first;
        }
        if (idx1 < 0) {
            vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(v, t1, vl);
            long first = __riscv_vfirst_m_b8(m1, vl);
            if (first >= 0) idx1 = pos + (int)first;
        }
        if (idx2 < 0) {
            vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(v, t2, vl);
            long first = __riscv_vfirst_m_b8(m2, vl);
            if (first >= 0) idx2 = pos + (int)first;
        }
        if (idx3 < 0) {
            vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(v, t3, vl);
            long first = __riscv_vfirst_m_b8(m3, vl);
            if (first >= 0) idx3 = pos + (int)first;
        }

        pos += (int)vl;
    }

    if (idx0 != -1) {
        int x = 1;
        if (idx0 != 0) {
            x = (int)m[idx0 - 1] - (int)'0';
            if (x >= 10) x = 1;
        }
        res += mcxiK[0] * x;
    }
    if (idx1 != -1) {
        int x = 1;
        if (idx1 != 0) {
            x = (int)m[idx1 - 1] - (int)'0';
            if (x >= 10) x = 1;
        }
        res += mcxiK[1] * x;
    }
    if (idx2 != -1) {
        int x = 1;
        if (idx2 != 0) {
            x = (int)m[idx2 - 1] - (int)'0';
            if (x >= 10) x = 1;
        }
        res += mcxiK[2] * x;
    }
    if (idx3 != -1) {
        int x = 1;
        if (idx3 != 0) {
            x = (int)m[idx3 - 1] - (int)'0';
            if (x >= 10) x = 1;
        }
        res += mcxiK[3] * x;
    }

    return res;
}
