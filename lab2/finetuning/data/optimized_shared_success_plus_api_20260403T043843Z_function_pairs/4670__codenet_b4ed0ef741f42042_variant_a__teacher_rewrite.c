/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4670
 * Dataset record id: teacher::codenet_b4ed0ef741f42042_variant_a::grounded_direct_v1
 * sample_id: codenet_b4ed0ef741f42042_variant_a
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
int max_strided_band_gain(const int *matrix, int rows, int cols, int row_stride, int cutoff, int *work) {
    if (!matrix || !work || rows <= 0 || cols <= 0 || row_stride < cols) {
        return 0;
    }

    int best = 0;
    int has_best = 0;

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            work[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row = matrix + bottom * row_stride;

            for (int c = 0; c < cols; ++c) {
                int v = row[c];
                if ((c & 1) && v > cutoff) {
                    v -= (v - cutoff) / 2;
                }
                work[c] += v;
            }

            int running = 0;
            for (int c = 0; c < cols; ++c) {
                int x = work[c];
                if (x < cutoff) {
                    x -= (cutoff - x);
                }

                if (running > 0) {
                    running += x;
                } else {
                    running = x;
                }

                if (!has_best || running > best) {
                    best = running;
                    has_best = 1;
                }
            }
        }
    }

    return has_best ? best : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_strided_band_gain(const int *matrix, int rows, int cols, int row_stride, int cutoff, int *work)
{
    if (!matrix || !work || rows <= 0 || cols <= 0 || row_stride < cols) {
        return 0;
    }

    int best = 0;
    int has_best = 0;

    for (int top = 0; top < rows; ++top) {
        int c0 = 0;
        while (c0 < cols) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - c0));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(work + c0), vz, vl);
            c0 += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row = matrix + bottom * row_stride;

            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - c));
                vint32m8_t vrow = __riscv_vle32_v_i32m8((const int32_t *)(row + c), vl);
                vint32m8_t vwork = __riscv_vle32_v_i32m8((const int32_t *)(work + c), vl);
                vint32m8_t vsum = __riscv_vadd_vv_i32m8(vwork, vrow, vl);
                __riscv_vse32_v_i32m8((int32_t *)(work + c), vsum, vl);
                c += (int)vl;
            }

            for (int c1 = 1; c1 < cols; c1 += 2) {
                int v = row[c1];
                if (v > cutoff) {
                    work[c1] -= (v - cutoff) / 2;
                }
            }

            int running = 0;
            for (int c2 = 0; c2 < cols; ++c2) {
                int x = work[c2];
                if (x < cutoff) {
                    x -= (cutoff - x);
                }

                if (running > 0) {
                    running += x;
                } else {
                    running = x;
                }

                if (!has_best || running > best) {
                    best = running;
                    has_best = 1;
                }
            }
        }
    }

    return has_best ? best : 0;
}
