/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7029
 * Dataset record id: teacher::codenet_b1164f2956fab40f_simple_seed::grounded_direct_v1
 * sample_id: codenet_b1164f2956fab40f_simple_seed
 * split: val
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
void calcB(const char *s2, int n, const char mcxi[4], int b[4]) {
    for (int i = n - 1; i >= 0; --i) {
        for (int j = 0; j < 4; ++j) {
            if (s2[i] == mcxi[j]) {
                if (i > 0 && s2[i - 1] >= '2' && s2[i - 1] <= '9') {
                    b[j] = s2[i - 1] - '0';
                } else {
                    b[j] = 1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calcB(const char *s2, int n, const char mcxi[4], int b[4])
{
    if (n <= 0) return;

    const uint8_t mc0 = (uint8_t)mcxi[0];
    const uint8_t mc1 = (uint8_t)mcxi[1];
    const uint8_t mc2 = (uint8_t)mcxi[2];
    const uint8_t mc3 = (uint8_t)mcxi[3];

    long pos0 = -1, pos1 = -1, pos2 = -1, pos3 = -1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vs = __riscv_vle8_v_u8m1((const uint8_t *)(s2 + i), vl);

        if (pos0 < 0) {
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vs, mc0, vl);
            long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) pos0 = (long)i + idx;
        }
        if (pos1 < 0) {
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vs, mc1, vl);
            long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) pos1 = (long)i + idx;
        }
        if (pos2 < 0) {
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vs, mc2, vl);
            long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) pos2 = (long)i + idx;
        }
        if (pos3 < 0) {
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vs, mc3, vl);
            long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) pos3 = (long)i + idx;
        }

        if (pos0 >= 0 && pos1 >= 0 && pos2 >= 0 && pos3 >= 0) break;
        i += (int)vl;
    }

    if (pos0 >= 0) {
        int i0 = (int)pos0;
        int v = 1;
        if (i0 > 0) {
            char p = s2[i0 - 1];
            if (p >= '2' && p <= '9') v = (int)(p - '0');
        }
        b[0] = v;
    }
    if (pos1 >= 0) {
        int i1 = (int)pos1;
        int v = 1;
        if (i1 > 0) {
            char p = s2[i1 - 1];
            if (p >= '2' && p <= '9') v = (int)(p - '0');
        }
        b[1] = v;
    }
    if (pos2 >= 0) {
        int i2 = (int)pos2;
        int v = 1;
        if (i2 > 0) {
            char p = s2[i2 - 1];
            if (p >= '2' && p <= '9') v = (int)(p - '0');
        }
        b[2] = v;
    }
    if (pos3 >= 0) {
        int i3 = (int)pos3;
        int v = 1;
        if (i3 > 0) {
            char p = s2[i3 - 1];
            if (p >= '2' && p <= '9') v = (int)(p - '0');
        }
        b[3] = v;
    }
}
