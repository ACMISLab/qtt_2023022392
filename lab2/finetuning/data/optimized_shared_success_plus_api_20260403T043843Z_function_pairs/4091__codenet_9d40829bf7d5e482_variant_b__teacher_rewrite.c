/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4091
 * Dataset record id: teacher::codenet_9d40829bf7d5e482_variant_b::grounded_direct_v1
 * sample_id: codenet_9d40829bf7d5e482_variant_b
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
long long count_banded_matrix_sum_paths(
    int rows,
    int cols,
    const int matrix[rows][cols],
    int start_col,
    int target,
    int max_sum,
    long long *workspace
) {
    if (rows <= 0 || cols <= 0 || start_col < 0 || start_col >= cols) {
        return 0;
    }
    if (target < 0 || target > max_sum || max_sum < 0 || workspace == 0) {
        return 0;
    }

    int span = max_sum + 1;
    int plane = cols * span;
    long long *prev = workspace;
    long long *curr = workspace + plane;

    for (int i = 0; i < plane; ++i) {
        prev[i] = 0;
        curr[i] = 0;
    }

    int first = matrix[0][start_col];
    if (first < 0 || first > max_sum) {
        return 0;
    }
    prev[start_col * span + first] = 1;

    for (int r = 1; r < rows; ++r) {
        for (int i = 0; i < plane; ++i) {
            curr[i] = 0;
        }

        for (int c = 0; c < cols; ++c) {
            int value = matrix[r][c];
            for (int s = 0; s <= max_sum; ++s) {
                long long ways = 0;
                for (int dc = -1; dc <= 1; ++dc) {
                    int pc = c + dc;
                    if (pc >= 0 && pc < cols) {
                        ways += prev[pc * span + s];
                    }
                }
                if (ways == 0) {
                    continue;
                }
                int ns = s + value;
                if (ns >= 0 && ns <= max_sum) {
                    curr[c * span + ns] += ways;
                }
            }
        }

        long long *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    long long total = 0;
    for (int c = 0; c < cols; ++c) {
        total += prev[c * span + target];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_banded_matrix_sum_paths(int rows, int cols, const int matrix[rows][cols], int start_col, int target, int max_sum, long long *workspace)
{
    if (rows <= 0 || cols <= 0 || start_col < 0 || start_col >= cols) {
        return 0;
    }
    if (target < 0 || target > max_sum || max_sum < 0 || workspace == 0) {
        return 0;
    }

    int span = max_sum + 1;
    int plane = cols * span;
    int64_t *prev = (int64_t *)workspace;
    int64_t *curr = (int64_t *)workspace + plane;

    for (int i = 0; i < plane; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(plane - i));
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1(prev + i, z, vl);
        __riscv_vse64_v_i64m1(curr + i, z, vl);
        i += (int)vl;
    }

    int first = matrix[0][start_col];
    if (first < 0 || first > max_sum) {
        return 0;
    }
    prev[start_col * span + first] = 1;

    for (int r = 1; r < rows; ++r) {
        for (int i = 0; i < plane; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(plane - i));
            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(curr + i, z, vl);
            i += (int)vl;
        }

        for (int c = 0; c < cols; ++c) {
            int value = matrix[r][c];
            int s_lo = value < 0 ? -value : 0;
            int s_hi = value > max_sum ? -1 : (max_sum - value);
            if (s_lo > s_hi) {
                continue;
            }

            int has_l = (c - 1 >= 0);
            int has_m = 1;
            int has_r = (c + 1 < cols);

            int base_l = (c - 1) * span;
            int base_m = c * span;
            int base_r = (c + 1) * span;
            int base_d = c * span + value;

            for (int s = s_lo; s <= s_hi; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(s_hi - s + 1));
                vint64m1_t ways = __riscv_vmv_v_x_i64m1(0, vl);

                if (has_l) {
                    vint64m1_t v = __riscv_vle64_v_i64m1(prev + base_l + s, vl);
                    ways = __riscv_vadd_vv_i64m1(ways, v, vl);
                }
                if (has_m) {
                    vint64m1_t v = __riscv_vle64_v_i64m1(prev + base_m + s, vl);
                    ways = __riscv_vadd_vv_i64m1(ways, v, vl);
                }
                if (has_r) {
                    vint64m1_t v = __riscv_vle64_v_i64m1(prev + base_r + s, vl);
                    ways = __riscv_vadd_vv_i64m1(ways, v, vl);
                }

                int ns = base_d + s;
                vint64m1_t oldv = __riscv_vle64_v_i64m1(curr + ns, vl);
                vint64m1_t newv = __riscv_vadd_vv_i64m1(oldv, ways, vl);
                __riscv_vse64_v_i64m1(curr + ns, newv, vl);

                s += (int)vl;
            }
        }

        int64_t *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    long long total;
    {
        size_t vlmax = __riscv_vsetvlmax_e64m1();
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
        long byte_stride = (long)span * (long)sizeof(int64_t);
        const int64_t *base = prev + target;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            vint64m1_t v = __riscv_vlse64_v_i64m1(base + (long)c * (long)span, byte_stride, vl);
            vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
            c += (int)vl;
        }

        vlmax = __riscv_vsetvlmax_e64m1();
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        int64_t sum;
        __riscv_vse64_v_i64m1(&sum, vred, 1);
        total = (long long)sum;
    }
    return total;
}
