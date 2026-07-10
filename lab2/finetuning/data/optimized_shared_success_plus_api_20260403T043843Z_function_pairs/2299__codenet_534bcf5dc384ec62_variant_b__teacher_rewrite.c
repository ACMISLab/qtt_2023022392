/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2299
 * Dataset record id: teacher::codenet_534bcf5dc384ec62_variant_b::grounded_direct_v1
 * sample_id: codenet_534bcf5dc384ec62_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void tiled_neighbor_filter(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) return;
    if (src_stride < cols || dst_stride < cols) return;
    if (tile_h <= 0) tile_h = 8;
    if (tile_w <= 0) tile_w = 16;

    for (int i = 0; i < rows; ++i) {
        const float *srow = src + i * src_stride;
        float *drow = dst + i * dst_stride;
        for (int j = 0; j < cols; ++j) {
            drow[j] = srow[j];
        }
    }

    if (rows < 3 || cols < 3) return;

    for (int bi = 1; bi < rows - 1; bi += tile_h) {
        int i_end = bi + tile_h;
        if (i_end > rows - 1) i_end = rows - 1;

        for (int bj = 1; bj < cols - 1; bj += tile_w) {
            int j_end = bj + tile_w;
            if (j_end > cols - 1) j_end = cols - 1;

            for (int i = bi; i < i_end; ++i) {
                const float *top = src + (i - 1) * src_stride;
                const float *mid = src + i * src_stride;
                const float *bot = src + (i + 1) * src_stride;
                float *out = dst + i * dst_stride;

                for (int j = bj; j < j_end; ++j) {
                    float cross = top[j] + bot[j] + mid[j - 1] + mid[j + 1];
                    float diag = top[j - 1] + top[j + 1] + bot[j - 1] + bot[j + 1];
                    float lap = (mid[j - 1] - 2.0f * mid[j] + mid[j + 1]) +
                                (top[j] - 2.0f * mid[j] + bot[j]);
                    out[j] = 0.35f * mid[j] + 0.10f * cross + 0.05f * diag - 0.15f * lap;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighbor_filter(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int tile_h, int tile_w)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) return;
    if (src_stride < cols || dst_stride < cols) return;
    if (tile_h <= 0) tile_h = 8;
    if (tile_w <= 0) tile_w = 16;

    for (int i = 0; i < rows; ++i) {
        const float *srow = src + i * src_stride;
        float *drow = dst + i * dst_stride;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - j));
            vfloat32m4_t v = __riscv_vle32_v_f32m4(srow + j, vl);
            __riscv_vse32_v_f32m4(drow + j, v, vl);
            j += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) return;

    for (int i = 1; i < rows - 1; ++i) {
        const float *top = src + (i - 1) * src_stride;
        const float *mid = src + i * src_stride;
        const float *bot = src + (i + 1) * src_stride;
        float *out = dst + i * dst_stride;

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - 1 - j));

            vfloat32m4_t v_top = __riscv_vle32_v_f32m4(top + j, vl);
            vfloat32m4_t v_bot = __riscv_vle32_v_f32m4(bot + j, vl);
            vfloat32m4_t v_mid = __riscv_vle32_v_f32m4(mid + j, vl);
            vfloat32m4_t v_ml = __riscv_vle32_v_f32m4(mid + (j - 1), vl);
            vfloat32m4_t v_mr = __riscv_vle32_v_f32m4(mid + (j + 1), vl);

            vfloat32m4_t v_tl = __riscv_vle32_v_f32m4(top + (j - 1), vl);
            vfloat32m4_t v_tr = __riscv_vle32_v_f32m4(top + (j + 1), vl);
            vfloat32m4_t v_bl = __riscv_vle32_v_f32m4(bot + (j - 1), vl);
            vfloat32m4_t v_br = __riscv_vle32_v_f32m4(bot + (j + 1), vl);

            vfloat32m4_t cross = __riscv_vfadd_vv_f32m4(v_top, v_bot, vl);
            cross = __riscv_vfadd_vv_f32m4(cross, v_ml, vl);
            cross = __riscv_vfadd_vv_f32m4(cross, v_mr, vl);

            vfloat32m4_t diag = __riscv_vfadd_vv_f32m4(v_tl, v_tr, vl);
            diag = __riscv_vfadd_vv_f32m4(diag, v_bl, vl);
            diag = __riscv_vfadd_vv_f32m4(diag, v_br, vl);

            vfloat32m4_t v2mid = __riscv_vfmul_vf_f32m4(v_mid, 2.0f, vl);

            vfloat32m4_t lap1 = __riscv_vfsub_vv_f32m4(v_ml, v2mid, vl);
            lap1 = __riscv_vfadd_vv_f32m4(lap1, v_mr, vl);

            vfloat32m4_t lap2 = __riscv_vfsub_vv_f32m4(v_top, v2mid, vl);
            lap2 = __riscv_vfadd_vv_f32m4(lap2, v_bot, vl);

            vfloat32m4_t lap = __riscv_vfadd_vv_f32m4(lap1, lap2, vl);

            vfloat32m4_t outv = __riscv_vfmul_vf_f32m4(v_mid, 0.35f, vl);
            outv = __riscv_vfadd_vv_f32m4(outv, __riscv_vfmul_vf_f32m4(cross, 0.10f, vl), vl);
            outv = __riscv_vfadd_vv_f32m4(outv, __riscv_vfmul_vf_f32m4(diag, 0.05f, vl), vl);
            outv = __riscv_vfsub_vv_f32m4(outv, __riscv_vfmul_vf_f32m4(lap, 0.15f, vl), vl);

            __riscv_vse32_v_f32m4(out + j, outv, vl);
            j += (int)vl;
        }
    }
}
