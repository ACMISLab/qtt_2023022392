/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1518
 * Dataset record id: teacher::codenet_366b8d3998fb18ee_variant_b::grounded_direct_v1
 * sample_id: codenet_366b8d3998fb18ee_variant_b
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
int find_min_ssd_block(const float *src, int rows, int cols,
                       const float *kernel, int krows, int kcols, int stride)
{
    if (src == 0 || kernel == 0 || rows <= 0 || cols <= 0 ||
        krows <= 0 || kcols <= 0 || krows > rows || kcols > cols) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    float best_ssd = 0.0f;
    int best_index = -1;
    int initialized = 0;

    for (int r = 0; r + krows <= rows; r += stride) {
        for (int c = 0; c + kcols <= cols; c += stride) {
            float ssd = 0.0f;

            for (int i = 0; i < krows; ++i) {
                const float *src_row = src + (r + i) * cols + c;
                const float *ker_row = kernel + i * kcols;

                for (int j = 0; j < kcols; ++j) {
                    float diff = src_row[j] - ker_row[j];
                    ssd += diff * diff;
                }
            }

            if (!initialized || ssd < best_ssd) {
                best_ssd = ssd;
                best_index = r * cols + c;
                initialized = 1;
            }
        }
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_ssd_block(const float *src, int rows, int cols, const float *kernel, int krows, int kcols, int stride)
{
    if (src == 0 || kernel == 0 || rows <= 0 || cols <= 0 ||
        krows <= 0 || kcols <= 0 || krows > rows || kcols > cols) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    float best_ssd = 0.0f;
    int best_index = -1;
    int initialized = 0;

    const int max_r = rows - krows;
    const int max_c = cols - kcols;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)kcols);
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int r = 0; r <= max_r; r += stride) {
        for (int c = 0; c <= max_c; c += stride) {
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            for (int i = 0; i < krows; ++i) {
                const float *src_row = src + (r + i) * cols + c;
                const float *ker_row = kernel + i * kcols;

                for (int j = 0; j < kcols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(kcols - j));

                    vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src_row + j, vl);
                    vfloat32m1_t vker = __riscv_vle32_v_f32m1(ker_row + j, vl);
                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vsrc, vker, vl);
                    vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vsq, vl);

                    j += (int)vl;
                }
            }

            vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            float ssd = __riscv_vfmv_f_s_f32m1_f32(vred);

            if (!initialized || ssd < best_ssd) {
                best_ssd = ssd;
                best_index = r * cols + c;
                initialized = 1;
            }
        }
    }

    return best_index;
}
