/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1680
 * Dataset record id: teacher::codenet_3be77dfec587db07_simple_seed::grounded_direct_v1
 * sample_id: codenet_3be77dfec587db07_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int solve(const char *m, int h, int w, int n) {
    int bx = -1;
    int by = -1;

    for (int i = 0; i < h && bx < 0; ++i) {
        for (int j = 0; j < w; ++j) {
            if (m[i * w + j] == 'S') {
                bx = i;
                by = j;
                break;
            }
        }
    }

    if (bx < 0) {
        return 0;
    }

    int ans = 0;
    for (int i = 1; i <= n && by + i < w; ++i) {
        ans += (m[bx * w + (by + i)] != '#');
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const char *m, int h, int w, int n)
{
    int bx = -1;
    int by = -1;

    for (int i = 0; i < h && bx < 0; ++i) {
        const char *row = m + (size_t)i * (size_t)w;
        for (int j = 0; j < w; ++j) {
            if (row[j] == 'S') {
                bx = i;
                by = j;
                break;
            }
        }
    }

    if (bx < 0) {
        return 0;
    }

    int len = w - by - 1;
    if (len > n) len = n;
    if (len <= 0) {
        return 0;
    }

    const uint8_t *p = (const uint8_t *)(m + (size_t)bx * (size_t)w + (size_t)by + 1u);

    size_t vl = __riscv_vsetvl_e8m1((size_t)len);
    if (vl >= 2) {
        const int vl_i = (int)vl;
        const int full_len = (len / vl_i) * vl_i;

        vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0u, vl);
        vuint32m4_t vzero = __riscv_vmv_v_x_u32m4(0u, vl);

        for (int i = 0; i < full_len; i += vl_i) {
            vuint8m1_t vb = __riscv_vle8_v_u8m1(p + i, vl);
            vbool8_t m_ne = __riscv_vmsne_vx_u8m1_b8(vb, (uint8_t)'#', vl);
            vuint32m4_t inc = __riscv_vmerge_vxm_u32m4(vzero, 1u, m_ne, vl);
            vacc = __riscv_vadd_vv_u32m4(vacc, inc, vl);
        }

        vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0u, 1);
        vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(vacc, vinit, vl);
        uint32_t vec_sum = __riscv_vmv_x_s_u32m1_u32(red);

        int ans = (int)vec_sum;
        for (int i = full_len; i < len; ++i) {
            ans += (p[i] != (uint8_t)'#');
        }
        return ans;
    }

    int ans = 0;
    for (int i = 0; i < len; ++i) {
        ans += (p[i] != (uint8_t)'#');
    }
    return ans;
}
