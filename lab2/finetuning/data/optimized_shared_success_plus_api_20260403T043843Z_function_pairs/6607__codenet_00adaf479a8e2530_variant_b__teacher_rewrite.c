/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6607
 * Dataset record id: teacher::codenet_00adaf479a8e2530_variant_b::grounded_direct_v1
 * sample_id: codenet_00adaf479a8e2530_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int closest_3x3_window_sum(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int best = 0;
    int has_best = 0;

    int r = 0;
    while (r <= rows - 3) {
        int window_sum = 0;
        int rr = 0;
        while (rr < 3) {
            int base = (r + rr) * cols;
            int cc = 0;
            while (cc < 3) {
                window_sum += matrix[base + cc];
                cc++;
            }
            rr++;
        }

        int c = 0;
        while (c <= cols - 3) {
            int diff = target - window_sum;
            if (diff < 0) {
                diff = -diff;
            }

            if (!has_best) {
                best = window_sum;
                has_best = 1;
            } else {
                int best_diff = target - best;
                if (best_diff < 0) {
                    best_diff = -best_diff;
                }
                if (diff < best_diff) {
                    best = window_sum;
                }
            }

            if (window_sum == target) {
                return window_sum;
            }

            if (c < cols - 3) {
                int k = 0;
                while (k < 3) {
                    int row_base = (r + k) * cols;
                    window_sum -= matrix[row_base + c];
                    window_sum += matrix[row_base + c + 3];
                    k++;
                }
            }

            c++;
        }

        r++;
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int closest_3x3_window_sum(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 3 || cols < 3) return 0;

    int best = 0;
    int best_diff = 0;

    {
        int window_sum = 0;
        for (int rr = 0; rr < 3; ++rr) {
            int base = rr * cols;
            for (int cc = 0; cc < 3; ++cc) {
                window_sum += matrix[base + cc];
            }
        }
        best = window_sum;
        best_diff = target - best;
        if (best_diff < 0) best_diff = -best_diff;
        if (best == target) return best;
    }

    int r = 0;
    while (r <= rows - 3) {
        const int *row0 = matrix + (r + 0) * cols;
        const int *row1 = matrix + (r + 1) * cols;
        const int *row2 = matrix + (r + 2) * cols;

        int c = 0;
        int limit = cols - 2; /* number of window start columns */
        while (c < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));

            const int *p00 = row0 + c;
            const int *p10 = row1 + c;
            const int *p20 = row2 + c;

            vint32m1_t r0c0 = __riscv_vle32_v_i32m1((const int32_t *)p00, vl);
            vint32m1_t r0c1 = __riscv_vle32_v_i32m1((const int32_t *)(p00 + 1), vl);
            vint32m1_t r0c2 = __riscv_vle32_v_i32m1((const int32_t *)(p00 + 2), vl);
            vint32m1_t r1c0 = __riscv_vle32_v_i32m1((const int32_t *)p10, vl);
            vint32m1_t r1c1 = __riscv_vle32_v_i32m1((const int32_t *)(p10 + 1), vl);
            vint32m1_t r1c2 = __riscv_vle32_v_i32m1((const int32_t *)(p10 + 2), vl);
            vint32m1_t r2c0 = __riscv_vle32_v_i32m1((const int32_t *)p20, vl);
            vint32m1_t r2c1 = __riscv_vle32_v_i32m1((const int32_t *)(p20 + 1), vl);
            vint32m1_t r2c2 = __riscv_vle32_v_i32m1((const int32_t *)(p20 + 2), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(r0c0, r0c1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r0c2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r1c0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r1c1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r1c2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r2c0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r2c1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r2c2, vl);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(sum, target, vl);
            long first_eq = __riscv_vfirst_m_b32(meq, vl);
            if (first_eq >= 0) return target;

            vint32m1_t diff = __riscv_vsub_vx_i32m1(sum, target, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
            vint32m1_t dneg = __riscv_vneg_v_i32m1(diff, vl);
            vint32m1_t dabs = __riscv_vmerge_vvm_i32m1(diff, dneg, mneg, vl);

            vint32m1_t init = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
            vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(dabs, init, vl);
            int32_t min_diff = 0;
            __riscv_vse32_v_i32m1(&min_diff, red, 1);

            if ((int)min_diff < best_diff) {
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(dabs, min_diff, vl);
                long first_min = __riscv_vfirst_m_b32(mmin, vl);
                if (first_min >= 0) {
                    vint32m1_t slid = __riscv_vslidedown_vx_i32m1(sum, (size_t)first_min, vl);
                    int32_t new_best = 0;
                    __riscv_vse32_v_i32m1(&new_best, slid, 1);
                    best = (int)new_best;
                    best_diff = (int)min_diff;
                }
            }

            c += (int)vl;
        }

        r++;
    }

    return best;
}
