/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5009
 * Dataset record id: teacher::codenet_c449b74f7fdfc5c6_variant_b::grounded_direct_v1
 * sample_id: codenet_c449b74f7fdfc5c6_variant_b
 * split: train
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
int min_falling_band_cost(const int *matrix, int rows, int cols, int *dp_a, int *dp_b) {
    if (matrix == 0 || dp_a == 0 || dp_b == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int j = 0; j < cols; ++j) {
        dp_a[j] = matrix[j];
    }

    int *prev = dp_a;
    int *curr = dp_b;

    for (int i = 1; i < rows; ++i) {
        int row_base = i * cols;
        for (int j = 0; j < cols; ++j) {
            int best = prev[j];
            if (j > 0 && prev[j - 1] < best) {
                best = prev[j - 1];
            }
            if (j + 1 < cols && prev[j + 1] < best) {
                best = prev[j + 1];
            }
            curr[j] = matrix[row_base + j] + best;
        }

        int *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    int result = prev[0];
    for (int j = 1; j < cols; ++j) {
        if (prev[j] < result) {
            result = prev[j];
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_falling_band_cost(const int *matrix, int rows, int cols, int *dp_a, int *dp_b) {
    if (matrix == 0 || dp_a == 0 || dp_b == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int j = 0; j < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(matrix + j), vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp_a + j), v0, vl);
        j += (int)vl;
    }

    int *prev = dp_a;
    int *curr = dp_b;

    for (int i = 1; i < rows; ++i) {
        const int *row = matrix + i * cols;

        if (cols == 1) {
            curr[0] = row[0] + prev[0];
        } else {
            {
                int best = prev[0];
                if (prev[1] < best) {
                    best = prev[1];
                }
                curr[0] = row[0] + best;
            }

            for (int col = 1; col < cols - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - col));

                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(prev + (col - 1)), vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(prev + col), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(prev + (col + 1)), vl);

                vint32m1_t vbest = __riscv_vmin_vv_i32m1(vmid, vleft, vl);
                vbest = __riscv_vmin_vv_i32m1(vbest, vright, vl);

                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + col), vl);
                vint32m1_t vcurr = __riscv_vadd_vv_i32m1(vrow, vbest, vl);
                __riscv_vse32_v_i32m1((int32_t *)(curr + col), vcurr, vl);

                col += (int)vl;
            }

            {
                int last = cols - 1;
                int best = prev[last];
                if (prev[last - 1] < best) {
                    best = prev[last - 1];
                }
                curr[last] = row[last] + best;
            }
        }

        int *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    size_t vlmax_used = 0;
    vint32m1_t vminv;

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(prev + c), vl);
        if (vlmax_used == 0) {
            vlmax_used = vl;
            vminv = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
        }
        vminv = __riscv_vmin_vv_i32m1(vminv, v, vl);
        c += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e32m1(vlmax_used);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0x7fffffff, vlr);
    vint32m1_t vres = __riscv_vredmin_vs_i32m1_i32m1(vminv, vmax, vlr);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
