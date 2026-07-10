/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4791
 * Dataset record id: teacher::codenet_bab486694c946b7c_variant_b::grounded_direct_v1
 * sample_id: codenet_bab486694c946b7c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void box_filter_2d(const float *src, float *dst, int rows, int cols, int radius) {
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int r_begin = r - radius;
        int r_end = r + radius;
        if (r_begin < 0) r_begin = 0;
        if (r_end >= rows) r_end = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c_begin = c - radius;
            int c_end = c + radius;
            if (c_begin < 0) c_begin = 0;
            if (c_end >= cols) c_end = cols - 1;

            float sum = 0.0f;
            int count = 0;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                int row_base = rr * cols;
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    sum += src[row_base + cc];
                    ++count;
                }
            }

            dst[r * cols + c] = sum / (float)count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void box_filter_2d(const float *src, float *dst, int rows, int cols, int radius)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    float reduce_buf[1];

    for (int r = 0; r < rows; ++r) {
        int r_begin = r - radius;
        int r_end = r + radius;
        if (r_begin < 0) r_begin = 0;
        if (r_end >= rows) r_end = rows - 1;
        int r_span = r_end - r_begin + 1;

        for (int c = 0; c < cols; ++c) {
            int c_begin = c - radius;
            int c_end = c + radius;
            if (c_begin < 0) c_begin = 0;
            if (c_end >= cols) c_end = cols - 1;

            int width = c_end - c_begin + 1;
            int count = r_span * width;
            vfloat32m1_t vacc = vzero;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                const float *p = src + rr * cols + c_begin;
                int rem = width;

                while (rem >= (int)vlmax) {
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(p, vlmax);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
                    p += vlmax;
                    rem -= (int)vlmax;
                }

                if (rem > 0) {
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                    vfloat32m1_t v = __riscv_vle32_v_f32m1_m(m, p, vlmax);
                    vacc = __riscv_vfadd_vv_f32m1_m(m, vacc, v, vlmax);
                }
            }

            vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            __riscv_vse32_v_f32m1(reduce_buf, vred, (size_t)1);
            dst[r * cols + c] = reduce_buf[0] / (float)count;
        }
    }
}
