/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5132
 * Dataset record id: teacher::codenet_ca5bba868e376cb2_variant_b::grounded_direct_v1
 * sample_id: codenet_ca5bba868e376cb2_variant_b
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
int grid_band_relaxation_cost(const int *matrix, int rows, int cols, int transition_penalty, int *scratch0, int *scratch1) {
    if (!matrix || !scratch0 || !scratch1 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int c = 0; c < cols; ++c) {
        scratch0[c] = matrix[c];
    }

    for (int r = 1; r < rows; ++r) {
        const int *row = matrix + r * cols;

        for (int base = 0; base < cols; base += 16) {
            int end = base + 16;
            if (end > cols) {
                end = cols;
            }

            for (int c = base; c < end; ++c) {
                int best = scratch0[c];

                if (c > 0) {
                    int from_left = scratch0[c - 1] + transition_penalty;
                    if (from_left < best) {
                        best = from_left;
                    }
                }
                if (c + 1 < cols) {
                    int from_right = scratch0[c + 1] + transition_penalty;
                    if (from_right < best) {
                        best = from_right;
                    }
                }

                int cost = best + row[c];

                if (c > 0) {
                    int lateral = scratch1[c - 1] + 1;
                    if (lateral < cost) {
                        cost = lateral;
                    }
                }

                scratch1[c] = cost;
            }
        }

        for (int c = cols - 2; c >= 0; --c) {
            int lateral = scratch1[c + 1] + 1;
            if (lateral < scratch1[c]) {
                scratch1[c] = lateral;
            }
        }

        int *tmp = scratch0;
        scratch0 = scratch1;
        scratch1 = tmp;
    }

    int answer = scratch0[0];
    for (int c = 1; c < cols; ++c) {
        if (scratch0[c] < answer) {
            answer = scratch0[c];
        }
    }

    return answer;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_band_relaxation_cost(const int *matrix, int rows, int cols, int transition_penalty, int *scratch0, int *scratch1)
{
    if (!matrix || !scratch0 || !scratch1 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + c), vl);
        __riscv_vse32_v_i32m1((int32_t *)(scratch0 + c), v, vl);
        c += (int)vl;
    }

    for (int r = 1; r < rows; ++r) {
        const int *row = matrix + r * cols;

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(scratch0 + c), vl);
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
            vint32m1_t vcost = __riscv_vadd_vv_i32m1(vprev, vrow, vl);
            __riscv_vse32_v_i32m1((int32_t *)(scratch1 + c), vcost, vl);
            c += (int)vl;
        }

        for (c = 0; c < cols; ++c) {
            int cost = scratch1[c];
            int row_val = row[c];

            if (c > 0) {
                int from_left = scratch0[c - 1] + transition_penalty + row_val;
                if (from_left < cost) {
                    cost = from_left;
                }
            }
            if (c + 1 < cols) {
                int from_right = scratch0[c + 1] + transition_penalty + row_val;
                if (from_right < cost) {
                    cost = from_right;
                }
            }
            if (c > 0) {
                int lateral = scratch1[c - 1] + 1;
                if (lateral < cost) {
                    cost = lateral;
                }
            }

            scratch1[c] = cost;
        }

        for (c = cols - 2; c >= 0; --c) {
            int lateral = scratch1[c + 1] + 1;
            if (lateral < scratch1[c]) {
                scratch1[c] = lateral;
            }
        }

        int *tmp = scratch0;
        scratch0 = scratch1;
        scratch1 = tmp;
    }

    size_t n = (size_t)cols;
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);

    for (size_t base = 0; base < n; base += vl) {
        size_t remaining = n - base;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, (unsigned int)remaining, vl);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, scratch0 + base, vl);
        vmin = __riscv_vmin_vv_i32m1_m(m, vmin, v, vl);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
