/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1143
 * Dataset record id: teacher::codenet_28a0fb9d3c9c794d_variant_a::grounded_direct_v1
 * sample_id: codenet_28a0fb9d3c9c794d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void strided_row_reduce_update(const float *a, const float *x, float *y, int rows, int cols, int x_stride, float threshold, float damp) {
    if (a == 0 || x == 0 || y == 0 || rows <= 0 || cols <= 0 || x_stride <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        const float *row = a + i * cols;
        float acc = 0.0f;

        for (int k = 0; k < cols; ++k) {
            acc += row[k] * x[k * x_stride];
        }

        if (acc > threshold) {
            y[i] = acc;
        } else {
            y[i] = y[i] * damp + acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void strided_row_reduce_update(const float *a, const float *x, float *y, int rows, int cols, int x_stride,
                               float threshold, float damp)
{
    if (a == 0 || x == 0 || y == 0 || rows <= 0 || cols <= 0 || x_stride <= 0) {
        return;
    }

    const ptrdiff_t x_byte_stride = (ptrdiff_t)x_stride * (ptrdiff_t)sizeof(float);

    for (int i = 0; i < rows; ++i) {
        const float *row = a + (ptrdiff_t)i * (ptrdiff_t)cols;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        const int vec_end = cols - (cols % (int)vlmax);
        int k = 0;
        while (k < vec_end) {
            vfloat32m1_t va = __riscv_vle32_v_f32m1(row + k, vlmax);
            const float *x_base = x + (ptrdiff_t)k * (ptrdiff_t)x_stride;
            vfloat32m1_t vx = __riscv_vlse32_v_f32m1(x_base, x_byte_stride, vlmax);
            vfloat32m1_t vprod = __riscv_vfmul_vv_f32m1(va, vx, vlmax);
            vacc = __riscv_vfadd_vv_f32m1(vacc, vprod, vlmax);
            k += (int)vlmax;
        }

        float tail = 0.0f;
        for (; k < cols; ++k) {
            tail += row[k] * x[k * x_stride];
        }

        size_t vl1 = __riscv_vsetvl_e32m1(1);
        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, vl1);
        vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vinit, vlmax);
        float acc = __riscv_vfmv_f_s_f32m1_f32(vred) + tail;

        if (acc > threshold) {
            y[i] = acc;
        } else {
            y[i] = y[i] * damp + acc;
        }
    }
}
