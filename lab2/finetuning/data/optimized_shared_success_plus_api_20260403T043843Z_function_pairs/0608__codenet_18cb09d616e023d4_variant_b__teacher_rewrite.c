/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0608
 * Dataset record id: teacher::codenet_18cb09d616e023d4_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18cb09d616e023d4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
void hstack_block_energy(const float *left,
                         const float *right,
                         float *out,
                         float *row_energy,
                         int rows,
                         int cols_left,
                         int cols_right,
                         int block_cols) {
    if (!left || !right || !out || !row_energy) {
        return;
    }
    if (rows <= 0 || cols_left <= 0 || cols_right <= 0) {
        return;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

    int total_cols = cols_left + cols_right;

    for (int r = 0; r < rows; ++r) {
        const float *lrow = left + r * cols_left;
        const float *rrow = right + r * cols_right;
        float *orow = out + r * total_cols;
        double energy = 0.0;

        for (int c0 = 0; c0 < cols_left; c0 += block_cols) {
            int c1 = c0 + block_cols;
            if (c1 > cols_left) {
                c1 = cols_left;
            }
            for (int c = c0; c < c1; ++c) {
                float v = lrow[c];
                orow[c] = v;
                energy += (double)v * (double)v;
            }
        }

        for (int c0 = 0; c0 < cols_right; c0 += block_cols) {
            int c1 = c0 + block_cols;
            if (c1 > cols_right) {
                c1 = cols_right;
            }
            for (int c = c0; c < c1; ++c) {
                float v = rrow[c];
                orow[cols_left + c] = v;
                energy += (double)v * (double)v;
            }
        }

        row_energy[r] = (float)energy;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void hstack_block_energy(const float *left, const float *right, float *out, float *row_energy, int rows, int cols_left, int cols_right, int block_cols)
{
    if (!left || !right || !out || !row_energy) {
        return;
    }
    if (rows <= 0 || cols_left <= 0 || cols_right <= 0) {
        return;
    }
    if (block_cols <= 0) {
        block_cols = 8;
    }

    int total_cols = cols_left + cols_right;

    for (int r = 0; r < rows; ++r) {
        const float *lrow = left + (size_t)r * (size_t)cols_left;
        const float *rrow = right + (size_t)r * (size_t)cols_right;
        float *orow = out + (size_t)r * (size_t)total_cols;
        double energy = 0.0;

        for (int c = 0; c < cols_left; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols_left - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(lrow + c, vl);
            __riscv_vse32_v_f32m1(orow + c, v, vl);

            vfloat64m2_t vd = __riscv_vfwcvt_f_f_v_f64m2(v, vl);
            vfloat64m2_t vsq = __riscv_vfmul_vv_f64m2(vd, vd, vl);

            vfloat64m1_t v_init = __riscv_vfmv_v_f_f64m1(energy, 1);
            vfloat64m1_t v_sum = __riscv_vfredosum_vs_f64m2_f64m1(vsq, v_init, vl);
            energy = __riscv_vfmv_f_s_f64m1_f64(v_sum);

            c += (int)vl;
        }

        for (int c = 0; c < cols_right; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols_right - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(rrow + c, vl);
            __riscv_vse32_v_f32m1(orow + cols_left + c, v, vl);

            vfloat64m2_t vd = __riscv_vfwcvt_f_f_v_f64m2(v, vl);
            vfloat64m2_t vsq = __riscv_vfmul_vv_f64m2(vd, vd, vl);

            vfloat64m1_t v_init = __riscv_vfmv_v_f_f64m1(energy, 1);
            vfloat64m1_t v_sum = __riscv_vfredosum_vs_f64m2_f64m1(vsq, v_init, vl);
            energy = __riscv_vfmv_f_s_f64m1_f64(v_sum);

            c += (int)vl;
        }

        row_energy[r] = (float)energy;
    }
}
