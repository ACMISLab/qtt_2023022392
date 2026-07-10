/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4584
 * Dataset record id: teacher::codenet_b165ea48e192588a_variant_b::grounded_direct_v1
 * sample_id: codenet_b165ea48e192588a_variant_b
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
int build_monotone_column_sum_dp(const int *matrix, int rows, int cols, int max_depth, int max_sum, int *dp) {
    const int MAX_COLS = 48;
    const int MAX_SUM = 2048;
    int prev[48][2049];
    int curr[48][2049];

    if (!matrix || !dp || rows <= 0 || cols <= 0 || max_depth <= 0 || max_sum < 0) {
        return -1;
    }
    if (cols > MAX_COLS || max_sum > MAX_SUM) {
        return -2;
    }
    if (max_depth > rows) {
        max_depth = rows;
    }

    for (int d = 0; d <= max_depth; ++d) {
        for (int s = 0; s <= max_sum; ++s) {
            dp[d * (max_sum + 1) + s] = 0;
        }
    }

    for (int c = 0; c < cols; ++c) {
        for (int s = 0; s <= max_sum; ++s) {
            prev[c][s] = 0;
            curr[c][s] = 0;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[c];
        if (v >= 0 && v <= max_sum) {
            prev[c][v] += 1;
            dp[1 * (max_sum + 1) + v] += 1;
        }
    }

    for (int depth = 1; depth < max_depth; ++depth) {
        const int *row_ptr = matrix + depth * cols;

        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= max_sum; ++s) {
                curr[c][s] = 0;
            }
        }

        for (int last_col = 0; last_col < cols; ++last_col) {
            for (int s = 0; s <= max_sum; ++s) {
                int ways = prev[last_col][s];
                if (ways == 0) {
                    continue;
                }
                for (int next_col = last_col + 1; next_col < cols; ++next_col) {
                    int ns = s + row_ptr[next_col];
                    if (ns >= 0 && ns <= max_sum) {
                        curr[next_col][ns] += ways;
                    }
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= max_sum; ++s) {
                if (curr[c][s] != 0) {
                    dp[(depth + 1) * (max_sum + 1) + s] += curr[c][s];
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= max_sum; ++s) {
                prev[c][s] = curr[c][s];
            }
        }
    }

    int total = 0;
    for (int s = 0; s <= max_sum; ++s) {
        total += dp[max_depth * (max_sum + 1) + s];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_monotone_column_sum_dp(const int *matrix, int rows, int cols, int max_depth, int max_sum, int *dp)
{
    const int MAX_COLS = 48;
    const int MAX_SUM = 2048;
    int prev[48][2049];
    int curr[48][2049];

    if (!matrix || !dp || rows <= 0 || cols <= 0 || max_depth <= 0 || max_sum < 0) {
        return -1;
    }
    if (cols > MAX_COLS || max_sum > MAX_SUM) {
        return -2;
    }
    if (max_depth > rows) {
        max_depth = rows;
    }

    const int sum_span = max_sum + 1;

    for (int d = 0; d <= max_depth; ++d) {
        int *dp_row = dp + d * sum_span;
        int off = 0;
        int rem = sum_span;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp_row + off), z, vl);
            off += (int)vl;
            rem -= (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int off = 0;
        int rem = sum_span;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(&prev[c][off]), z, vl);
            __riscv_vse32_v_i32m1((int32_t *)(&curr[c][off]), z, vl);
            off += (int)vl;
            rem -= (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[c];
        if (v >= 0 && v <= max_sum) {
            prev[c][v] += 1;
            dp[sum_span + v] += 1;
        }
    }

    for (int depth = 1; depth < max_depth; ++depth) {
        const int *row_ptr = matrix + depth * cols;

        for (int c = 0; c < cols; ++c) {
            int off = 0;
            int rem = sum_span;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(&curr[c][off]), z, vl);
                off += (int)vl;
                rem -= (int)vl;
            }
        }

        for (int last_col = 0; last_col < cols; ++last_col) {
            for (int s = 0; s <= max_sum; ++s) {
                int ways = prev[last_col][s];
                if (ways == 0) {
                    continue;
                }
                for (int next_col = last_col + 1; next_col < cols; ++next_col) {
                    int ns = s + row_ptr[next_col];
                    if (ns >= 0 && ns <= max_sum) {
                        curr[next_col][ns] += ways;
                    }
                }
            }
        }

        int *dp_row = dp + (depth + 1) * sum_span;
        int off = 0;
        int rem = sum_span;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t vdp = __riscv_vle32_v_i32m1((const int32_t *)(dp_row + off), vl);
            for (int c = 0; c < cols; ++c) {
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(&curr[c][off]), vl);
                vdp = __riscv_vadd_vv_i32m1(vdp, vcur, vl);
            }
            __riscv_vse32_v_i32m1((int32_t *)(dp_row + off), vdp, vl);
            off += (int)vl;
            rem -= (int)vl;
        }

        for (int c = 0; c < cols; ++c) {
            int off = 0;
            int rem = sum_span;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(&curr[c][off]), vl);
                __riscv_vse32_v_i32m1((int32_t *)(&prev[c][off]), vcur, vl);
                off += (int)vl;
                rem -= (int)vl;
            }
        }
    }

    int *final_row = dp + max_depth * sum_span;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)sum_span);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int off = 0;
    int rem = sum_span;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(final_row + off), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        off += (int)vl;
        rem -= (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int total = __riscv_vmv_x_s_i32m1_i32(vred);

    return total;
}
