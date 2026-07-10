/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1988
 * Dataset record id: teacher::codenet_47bb7663a15cdf2d_variant_b::grounded_direct_v1
 * sample_id: codenet_47bb7663a15cdf2d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int block_neighborhood_mismatch_score(const int *mat1, const int *mat2, int rows, int cols, int stride)
{
    if (mat1 == 0 || mat2 == 0 || rows < 3 || cols < 3 || stride < cols) {
        return -1;
    }

    int r = 1;
    int score = 0;

    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int idx = r * stride + c;

            int center_diff = mat1[idx] - mat2[idx];
            if (center_diff < 0) {
                center_diff = -center_diff;
            }
            if (center_diff != 0) {
                score += 1;
            }

            int sum1 = mat1[idx] + mat1[idx - 1] + mat1[idx + 1] + mat1[idx - stride] + mat1[idx + stride];
            int sum2 = mat2[idx] + mat2[idx - 1] + mat2[idx + 1] + mat2[idx - stride] + mat2[idx + stride];

            int neighborhood_diff = sum1 - sum2;
            if (neighborhood_diff < 0) {
                neighborhood_diff = -neighborhood_diff;
            }

            if (neighborhood_diff > 6) {
                score += 2;
            }

            c++;
        }
        r++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_mismatch_score(const int *mat1, const int *mat2, int rows, int cols, int stride)
{
    if (mat1 == 0 || mat2 == 0 || rows < 3 || cols < 3 || stride < cols) {
        return -1;
    }

    int inner_cols = cols - 2;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_cols);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *row1 = (const int32_t *)(mat1 + (ptrdiff_t)r * (ptrdiff_t)stride + 1);
        const int32_t *row2 = (const int32_t *)(mat2 + (ptrdiff_t)r * (ptrdiff_t)stride + 1);

        for (int c = 0; c < inner_cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - c));

            const int32_t *p1 = row1 + c;
            const int32_t *p2 = row2 + c;

            vint32m1_t v1c = __riscv_vle32_v_i32m1(p1, vl);
            vint32m1_t v2c = __riscv_vle32_v_i32m1(p2, vl);

            vbool32_t mcenter = __riscv_vmsne_vv_i32m1_b32(v1c, v2c, vl);

            vint32m1_t v1l = __riscv_vle32_v_i32m1(p1 - 1, vl);
            vint32m1_t v1r = __riscv_vle32_v_i32m1(p1 + 1, vl);
            vint32m1_t v1u = __riscv_vle32_v_i32m1(p1 - stride, vl);
            vint32m1_t v1d = __riscv_vle32_v_i32m1(p1 + stride, vl);

            vint32m1_t v2l = __riscv_vle32_v_i32m1(p2 - 1, vl);
            vint32m1_t v2r = __riscv_vle32_v_i32m1(p2 + 1, vl);
            vint32m1_t v2u = __riscv_vle32_v_i32m1(p2 - stride, vl);
            vint32m1_t v2d = __riscv_vle32_v_i32m1(p2 + stride, vl);

            vint32m1_t vsum1 = __riscv_vadd_vv_i32m1(v1c, v1l, vl);
            vsum1 = __riscv_vadd_vv_i32m1(vsum1, v1r, vl);
            vsum1 = __riscv_vadd_vv_i32m1(vsum1, v1u, vl);
            vsum1 = __riscv_vadd_vv_i32m1(vsum1, v1d, vl);

            vint32m1_t vsum2 = __riscv_vadd_vv_i32m1(v2c, v2l, vl);
            vsum2 = __riscv_vadd_vv_i32m1(vsum2, v2r, vl);
            vsum2 = __riscv_vadd_vv_i32m1(vsum2, v2u, vl);
            vsum2 = __riscv_vadd_vv_i32m1(vsum2, v2d, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vsum1, vsum2, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

            vbool32_t mneigh = __riscv_vmsgt_vx_i32m1_b32(vabs, 6, vl);

            vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
            vcontrib = __riscv_vadd_vx_i32m1_m(mcenter, vcontrib, 1, vl);
            vcontrib = __riscv_vadd_vx_i32m1_m(mneigh, vcontrib, 2, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t mall = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vl, vl);
            vacc = __riscv_vadd_vv_i32m1_m(mall, vacc, vcontrib, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero2, vlmax);
    int score = __riscv_vmv_x_s_i32m1_i32(vred);

    return score;
}
