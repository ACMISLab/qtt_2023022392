/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2631
 * Dataset record id: teacher::codenet_5fe60e2ba2ddb689_variant_b::grounded_direct_v1
 * sample_id: codenet_5fe60e2ba2ddb689_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long max_sum_submatrix_scalar(const int *matrix, int rows, int cols, int stride, long long *row_accum) {
    if (!matrix || !row_accum || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    long long best = (long long)matrix[0];

    for (int left = 0; left < cols; ++left) {
        for (int r = 0; r < rows; ++r) {
            row_accum[r] = 0;
        }

        for (int right = left; right < cols; ++right) {
            for (int r = 0; r < rows; ++r) {
                row_accum[r] += (long long)matrix[r * stride + right];
            }

            long long running = row_accum[0];
            long long best_for_band = row_accum[0];

            for (int r = 1; r < rows; ++r) {
                long long v = row_accum[r];
                if (running < 0) {
                    running = v;
                } else {
                    running += v;
                }
                if (best_for_band < running) {
                    best_for_band = running;
                }
            }

            if (best < best_for_band) {
                best = best_for_band;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_sum_submatrix_scalar(const int *matrix, int rows, int cols, int stride, long long *row_accum)
{
    if (!matrix || !row_accum || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    long long best = (long long)matrix[0];
    ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int left = 0; left < cols; ++left) {
        int r0 = 0;
        while (r0 < rows) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(rows - r0));
            vint64m2_t vz = __riscv_vmv_v_x_i64m2(0, vl);
            __riscv_vse64_v_i64m2((int64_t *)(row_accum + r0), vz, vl);
            r0 += (int)vl;
        }

        for (int right = left; right < cols; ++right) {
            const int *col_ptr = matrix + right;

            int r = 0;
            while (r < rows) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(rows - r));

                vint64m2_t vacc = __riscv_vle64_v_i64m2((const int64_t *)(row_accum + r), vl);
                vint32m1_t vcol32 = __riscv_vlse32_v_i32m1(
                    (const int32_t *)(col_ptr + (ptrdiff_t)r * (ptrdiff_t)stride),
                    stride_bytes,
                    vl
                );
                vint64m2_t vcol64 = __riscv_vwadd_vx_i64m2(vcol32, 0, vl);

                vacc = __riscv_vadd_vv_i64m2(vacc, vcol64, vl);
                __riscv_vse64_v_i64m2((int64_t *)(row_accum + r), vacc, vl);
                r += (int)vl;
            }

            long long running = row_accum[0];
            long long best_for_band = row_accum[0];

            for (int rr = 1; rr < rows; ++rr) {
                long long v = row_accum[rr];
                if (running < 0) {
                    running = v;
                } else {
                    running += v;
                }
                if (best_for_band < running) {
                    best_for_band = running;
                }
            }

            if (best < best_for_band) {
                best = best_for_band;
            }
        }
    }

    return best;
}
