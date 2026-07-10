/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0342
 * Dataset record id: teacher::codenet_03e86a789e1f10f1_variant_b::grounded_direct_v1
 * sample_id: codenet_03e86a789e1f10f1_variant_b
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
void checkerboard_relax(const float *src, float *dst, int rows, int cols, int steps)
{
    int r, c, step, phase;
    if (!src || !dst || rows <= 0 || cols <= 0 || steps < 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            dst[r * cols + c] = src[r * cols + c];
        }
    }

    if (steps == 0 || rows < 3 || cols < 3) {
        return;
    }

    for (step = 0; step < steps; ++step) {
        for (phase = 0; phase < 2; ++phase) {
            for (r = 1; r < rows - 1; ++r) {
                int c_start = 1 + ((r + phase) & 1);
                for (c = c_start; c < cols - 1; c += 2) {
                    int idx = r * cols + c;
                    float sum4 = dst[idx - 1] + dst[idx + 1] + dst[idx - cols] + dst[idx + cols];
                    dst[idx] = 0.55f * dst[idx] + 0.1125f * sum4;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void checkerboard_relax(const float *src, float *dst, int rows, int cols, int steps)
{
    int r, c, step, phase;
    if (!src || !dst || rows <= 0 || cols <= 0 || steps < 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int base = r * cols;
        int c0 = 0;
        while (c0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + base + c0, vl);
            __riscv_vse32_v_f32m1(dst + base + c0, v, vl);
            c0 += (int)vl;
        }
    }

    if (steps == 0 || rows < 3 || cols < 3) {
        return;
    }

    for (step = 0; step < steps; ++step) {
        for (phase = 0; phase < 2; ++phase) {
            for (r = 1; r < rows - 1; ++r) {
                int c_start = 1 + ((r + phase) & 1);
                int base = r * cols;
                ptrdiff_t stride_bytes = (ptrdiff_t)(2 * sizeof(float));
                int cc = c_start;
                while (cc < cols - 1) {
                    int rem = cols - 2 - cc;
                    if (rem < 0) {
                        break;
                    }
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(rem / 2 + 1));

                    float *p = dst + base + cc;
                    vfloat32m1_t center = __riscv_vlse32_v_f32m1(p, stride_bytes, vl);
                    vfloat32m1_t left = __riscv_vlse32_v_f32m1(p - 1, stride_bytes, vl);
                    vfloat32m1_t right = __riscv_vlse32_v_f32m1(p + 1, stride_bytes, vl);
                    vfloat32m1_t up = __riscv_vlse32_v_f32m1(p - cols, stride_bytes, vl);
                    vfloat32m1_t down = __riscv_vlse32_v_f32m1(p + cols, stride_bytes, vl);

                    vfloat32m1_t sum4 = __riscv_vfadd_vv_f32m1(left, right, vl);
                    sum4 = __riscv_vfadd_vv_f32m1(sum4, up, vl);
                    sum4 = __riscv_vfadd_vv_f32m1(sum4, down, vl);

                    vfloat32m1_t out = __riscv_vfmul_vf_f32m1(center, 0.55f, vl);
                    sum4 = __riscv_vfmul_vf_f32m1(sum4, 0.1125f, vl);
                    out = __riscv_vfadd_vv_f32m1(out, sum4, vl);
                    __riscv_vsse32_v_f32m1(p, stride_bytes, out, vl);

                    cc += (int)vl * 2;
                }
            }
        }
    }
}
