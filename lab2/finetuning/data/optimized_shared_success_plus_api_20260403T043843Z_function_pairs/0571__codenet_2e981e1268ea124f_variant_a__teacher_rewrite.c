/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0571
 * Dataset record id: teacher::codenet_2e981e1268ea124f_variant_a::grounded_direct_v1
 * sample_id: codenet_2e981e1268ea124f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int eliminate_pivot_column(float *aug, int n, int col, float eps)
{
    int width = n + 1;
    int pivot = col;
    float max_abs = aug[col * width + col];

    if (max_abs < 0.0f) {
        max_abs = -max_abs;
    }

    for (int r = col + 1; r < n; ++r) {
        float v = aug[r * width + col];
        if (v < 0.0f) {
            v = -v;
        }
        if (v > max_abs) {
            max_abs = v;
            pivot = r;
        }
    }

    if (max_abs <= eps) {
        return 0;
    }

    if (pivot != col) {
        for (int c = col; c < width; ++c) {
            float tmp = aug[col * width + c];
            aug[col * width + c] = aug[pivot * width + c];
            aug[pivot * width + c] = tmp;
        }
    }

    float pivot_value = aug[col * width + col];
    for (int c = col; c < width; ++c) {
        aug[col * width + c] /= pivot_value;
    }

    for (int r = col + 1; r < n; ++r) {
        float factor = aug[r * width + col];
        if (factor == 0.0f) {
            continue;
        }
        aug[r * width + col] = 0.0f;
        for (int c = col + 1; c < width; ++c) {
            aug[r * width + c] -= factor * aug[col * width + c];
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int eliminate_pivot_column(float *aug, int n, int col, float eps)
{
    int width = n + 1;
    int pivot = col;
    float max_abs = aug[col * width + col];

    if (max_abs < 0.0f) {
        max_abs = -max_abs;
    }

    for (int r = col + 1; r < n; ++r) {
        float v = aug[r * width + col];
        if (v < 0.0f) {
            v = -v;
        }
        if (v > max_abs) {
            max_abs = v;
            pivot = r;
        }
    }

    if (max_abs <= eps) {
        return 0;
    }

    float *col_row = aug + col * width;
    float *pivot_row = aug + pivot * width;

    if (pivot != col) {
        int c = col;
        while (c < width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
            vfloat32m1_t vcol = __riscv_vle32_v_f32m1(col_row + c, vl);
            vfloat32m1_t vpiv = __riscv_vle32_v_f32m1(pivot_row + c, vl);
            __riscv_vse32_v_f32m1(col_row + c, vpiv, vl);
            __riscv_vse32_v_f32m1(pivot_row + c, vcol, vl);
            c += (int)vl;
        }
    }

    float pivot_value = col_row[col];
    {
        int c = col;
        while (c < width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
            vfloat32m1_t vrow = __riscv_vle32_v_f32m1(col_row + c, vl);
            vrow = __riscv_vfdiv_vf_f32m1(vrow, pivot_value, vl);
            __riscv_vse32_v_f32m1(col_row + c, vrow, vl);
            c += (int)vl;
        }
    }

    for (int r = col + 1; r < n; ++r) {
        float *row_r = aug + r * width;
        float factor = row_r[col];
        if (factor == 0.0f) {
            continue;
        }

        row_r[col] = 0.0f;

        int c = col + 1;
        while (c < width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
            vfloat32m1_t vr = __riscv_vle32_v_f32m1(row_r + c, vl);
            vfloat32m1_t vp = __riscv_vle32_v_f32m1(col_row + c, vl);
            vr = __riscv_vfmacc_vf_f32m1(vr, -factor, vp, vl);
            __riscv_vse32_v_f32m1(row_r + c, vr, vl);
            c += (int)vl;
        }
    }

    return 1;
}
