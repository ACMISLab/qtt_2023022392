/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3603
 * Dataset record id: teacher::codenet_8a6cd044b859f62b_variant_b::grounded_direct_v1
 * sample_id: codenet_8a6cd044b859f62b_variant_b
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
void periodic_neighborhood_accumulate(int rows, int cols, const float *src, float *dst) {
    int r, c, rr, cc, nr, nc;

    if (rows <= 0 || cols <= 0 || src == 0 || dst == 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (c = 0; c < cols; ++c) {
            dst[row_base + c] = 0.0f;
        }
    }

    for (r = 1; r < rows; ++r) {
        for (c = 1; c < cols; ++c) {
            float seed = src[r * cols + c];
            int row_step = r + 1;
            int col_step = c + 1;

            if (seed <= 0.0f) {
                continue;
            }

            for (rr = r; rr < rows; rr += row_step) {
                int r0 = (rr > 0) ? (rr - 1) : 0;
                int r1 = (rr + 1 < rows) ? (rr + 1) : (rows - 1);

                for (cc = c; cc < cols; cc += col_step) {
                    int c0 = (cc > 0) ? (cc - 1) : 0;
                    int c1 = (cc + 1 < cols) ? (cc + 1) : (cols - 1);
                    float local_sum = 0.0f;
                    int count = 0;

                    for (nr = r0; nr <= r1; ++nr) {
                        int nbase = nr * cols;
                        for (nc = c0; nc <= c1; ++nc) {
                            local_sum += src[nbase + nc];
                            ++count;
                        }
                    }

                    dst[rr * cols + cc] += seed * (local_sum / (float)count);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void periodic_neighborhood_accumulate(int rows, int cols, const float *src, float *dst)
{
    int r, c, rr, cc, nr, nc;

    if (rows <= 0 || cols <= 0 || src == 0 || dst == 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(dst + row_base + c, vzero, vl);
            c += (int)vl;
        }
    }

    for (r = 1; r < rows; ++r) {
        int rbase = r * cols;
        for (c = 1; c < cols; ++c) {
            float seed = src[rbase + c];
            int row_step = r + 1;
            int col_step = c + 1;

            if (seed <= 0.0f) {
                continue;
            }

            for (rr = r; rr < rows; rr += row_step) {
                int r0 = (rr > 0) ? (rr - 1) : 0;
                int r1 = (rr + 1 < rows) ? (rr + 1) : (rows - 1);

                for (cc = c; cc < cols; cc += col_step) {
                    int c0 = (cc > 0) ? (cc - 1) : 0;
                    int c1 = (cc + 1 < cols) ? (cc + 1) : (cols - 1);
                    int w = c1 - c0 + 1;
                    int h = r1 - r0 + 1;
                    int count = w * h;

                    size_t vl = __riscv_vsetvl_e32m1((size_t)w);
                    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                    for (nr = r0; nr <= r1; ++nr) {
                        int nbase = nr * cols;
                        vfloat32m1_t v = __riscv_vle32_v_f32m1(src + nbase + c0, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, v, vl);
                    }

                    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                    vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vl);
                    float local_sum = __riscv_vfmv_f_s_f32m1_f32(red);

                    dst[rr * cols + cc] += seed * (local_sum / (float)count);
                }
            }
        }
    }
}
