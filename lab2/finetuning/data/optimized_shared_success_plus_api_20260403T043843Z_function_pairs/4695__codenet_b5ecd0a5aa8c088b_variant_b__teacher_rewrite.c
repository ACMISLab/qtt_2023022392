/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4695
 * Dataset record id: teacher::codenet_b5ecd0a5aa8c088b_variant_b::grounded_direct_v1
 * sample_id: codenet_b5ecd0a5aa8c088b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long neighborhood_step_score(const int *mat, int rows, int cols, int stride, int step) {
    if (mat == 0 || rows < 3 || cols < 3 || stride < cols || step <= 0) {
        return 0;
    }

    long long score = 0;
    int r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            const int *p = mat + r * stride + c;
            long long ring = 0;
            ring += p[-stride - 1];
            ring += p[-stride];
            ring += p[-stride + 1];
            ring += p[-1];
            ring += p[1];
            ring += p[stride - 1];
            ring += p[stride];
            ring += p[stride + 1];

            long long center = p[0];
            long long diff = center * 8 - ring;
            score += diff * diff;
            c += step;
        }
        r += step;
    }

    return score * step;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long neighborhood_step_score(const int *mat, int rows, int cols, int stride, int step)
{
    if (mat == 0 || rows < 3 || cols < 3 || stride < cols || step <= 0) {
        return 0;
    }

    const int count_c = ((cols - 3) / step) + 1;
    if (count_c < 2) {
        long long score = 0;
        for (int r = 1; r < rows - 1; r += step) {
            for (int c = 1; c < cols - 1; c += step) {
                const int *p = mat + r * stride + c;
                long long ring = 0;
                ring += p[-stride - 1];
                ring += p[-stride];
                ring += p[-stride + 1];
                ring += p[-1];
                ring += p[1];
                ring += p[stride - 1];
                ring += p[stride];
                ring += p[stride + 1];
                long long center = p[0];
                long long diff = center * 8 - ring;
                score += diff * diff;
            }
        }
        return score * step;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)count_c);
    const int block = (int)vl;
    const int full = count_c - (count_c % block);
    const ptrdiff_t col_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
    vint64m2_t vacc = vzero64;
    long long scalar_tail = 0;

    for (int r = 1; r < rows - 1; r += step) {
        const int *row_up = mat + (r - 1) * stride;
        const int *row_md = mat + r * stride;
        const int *row_dn = mat + (r + 1) * stride;

        int k = 0;
        int c_base = 1;
        for (; k < full; k += block, c_base += block * step) {
            const int32_t *up = (const int32_t *)(row_up + c_base);
            const int32_t *md = (const int32_t *)(row_md + c_base);
            const int32_t *dn = (const int32_t *)(row_dn + c_base);

            vint32m1_t tL = __riscv_vlse32_v_i32m1(up - 1, col_stride, vl);
            vint32m1_t tC = __riscv_vlse32_v_i32m1(up, col_stride, vl);
            vint32m1_t tR = __riscv_vlse32_v_i32m1(up + 1, col_stride, vl);
            vint32m1_t mL = __riscv_vlse32_v_i32m1(md - 1, col_stride, vl);
            vint32m1_t mR = __riscv_vlse32_v_i32m1(md + 1, col_stride, vl);
            vint32m1_t bL = __riscv_vlse32_v_i32m1(dn - 1, col_stride, vl);
            vint32m1_t bC = __riscv_vlse32_v_i32m1(dn, col_stride, vl);
            vint32m1_t bR = __riscv_vlse32_v_i32m1(dn + 1, col_stride, vl);

            vint64m2_t ring = vzero64;
            ring = __riscv_vadd_vv_i64m2(ring, __riscv_vwadd_vx_i64m2(tL, 0, vl), vl);
            ring = __riscv_vadd_vv_i64m2(ring, __riscv_vwadd_vx_i64m2(tC, 0, vl), vl);
            ring = __riscv_vadd_vv_i64m2(ring, __riscv_vwadd_vx_i64m2(tR, 0, vl), vl);
            ring = __riscv_vadd_vv_i64m2(ring, __riscv_vwadd_vx_i64m2(mL, 0, vl), vl);
            ring = __riscv_vadd_vv_i64m2(ring, __riscv_vwadd_vx_i64m2(mR, 0, vl), vl);
            ring = __riscv_vadd_vv_i64m2(ring, __riscv_vwadd_vx_i64m2(bL, 0, vl), vl);
            ring = __riscv_vadd_vv_i64m2(ring, __riscv_vwadd_vx_i64m2(bC, 0, vl), vl);
            ring = __riscv_vadd_vv_i64m2(ring, __riscv_vwadd_vx_i64m2(bR, 0, vl), vl);

            vint32m1_t c32 = __riscv_vlse32_v_i32m1(md, col_stride, vl);
            vint64m2_t center = __riscv_vwadd_vx_i64m2(c32, 0, vl);
            center = __riscv_vmul_vx_i64m2(center, 8, vl);

            vint64m2_t diff = __riscv_vsub_vv_i64m2(center, ring, vl);
            vint64m2_t diff2 = __riscv_vmul_vv_i64m2(diff, diff, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, diff2, vl);
        }

        for (; k < count_c; ++k) {
            const int c = 1 + k * step;
            const int *p = mat + r * stride + c;
            long long ring = 0;
            ring += p[-stride - 1];
            ring += p[-stride];
            ring += p[-stride + 1];
            ring += p[-1];
            ring += p[1];
            ring += p[stride - 1];
            ring += p[stride];
            ring += p[stride + 1];
            long long center = p[0];
            long long diff = center * 8 - ring;
            scalar_tail += diff * diff;
        }
    }

    const vint64m1_t vzero64m1 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64m1, vl);
    long long score = __riscv_vmv_x_s_i64m1_i64(vres) + scalar_tail;
    return score * step;
}
