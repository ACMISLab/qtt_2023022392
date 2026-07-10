/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3005
 * Dataset record id: teacher::codenet_6f77b79654a92438_variant_b::grounded_direct_v1
 * sample_id: codenet_6f77b79654a92438_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void diamond_weighted_accumulate(const int *src, int rows, int cols, int radius, long long *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long acc = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int abs_dr = dr < 0 ? -dr : dr;
                int span = radius - abs_dr;
                int weight = 2 * span + 1;

                for (int dc = -span; dc <= span; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += (long long)src[rr * cols + cc] * (long long)weight;
                }
            }

            dst[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void diamond_weighted_accumulate(const int *src, int rows, int cols, int radius, long long *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long acc = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int abs_dr = dr < 0 ? -dr : dr;
                int span = radius - abs_dr;
                int weight = 2 * span + 1;

                int start_dc = -span;
                if (start_dc < -c) {
                    start_dc = -c;
                }
                int end_dc = span;
                int right_limit = (cols - 1) - c;
                if (end_dc > right_limit) {
                    end_dc = right_limit;
                }
                if (start_dc > end_dc) {
                    continue;
                }

                int count = end_dc - start_dc + 1;
                int base_col = c + start_dc;
                const int *row_ptr = src + rr * cols + base_col;

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                int done = 0;
                while (done < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(row_ptr + done, vl);
                    vint64m2_t vsrc64 = __riscv_vsext_vf2_i64m2(vsrc, vl);
                    vint64m2_t vprod = __riscv_vmul_vx_i64m2(vsrc64, (long long)weight, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                    done += (int)vl;
                }

                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
                acc += __riscv_vmv_x_s_i64m1_i64(vsum);
            }

            dst[r * cols + c] = acc;
        }
    }
}
