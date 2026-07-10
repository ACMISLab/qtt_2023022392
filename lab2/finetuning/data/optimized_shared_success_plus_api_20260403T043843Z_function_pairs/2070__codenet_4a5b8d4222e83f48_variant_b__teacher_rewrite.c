/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2070
 * Dataset record id: teacher::codenet_4a5b8d4222e83f48_variant_b::grounded_direct_v1
 * sample_id: codenet_4a5b8d4222e83f48_variant_b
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
unsigned long long count_increasing_column_paths_with_target_sum(int rows, int cols, const int matrix[rows][cols], int target)
{
    if (rows <= 0 || cols <= 0 || target < 0 || rows > cols) {
        return 0ULL;
    }

    unsigned long long prev_storage[cols][target + 1];
    unsigned long long curr_storage[cols][target + 1];
    unsigned long long (*prev)[target + 1] = prev_storage;
    unsigned long long (*curr)[target + 1] = curr_storage;

    for (int c = 0; c < cols; ++c) {
        for (int s = 0; s <= target; ++s) {
            prev[c][s] = 0ULL;
            curr[c][s] = 0ULL;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[0][c];
        if (v >= 0 && v <= target) {
            prev[c][v] = 1ULL;
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            for (int s = 0; s <= target; ++s) {
                curr[c][s] = 0ULL;
            }
        }

        for (int c = 0; c < cols; ++c) {
            int v = matrix[r][c];
            if (v < 0 || v > target) {
                continue;
            }

            for (int s = v; s <= target; ++s) {
                unsigned long long ways = 0ULL;
                int remain = s - v;
                for (int p = 0; p < c; ++p) {
                    ways += prev[p][remain];
                }
                curr[c][s] = ways;
            }
        }

        unsigned long long (*tmp)[target + 1] = prev;
        prev = curr;
        curr = tmp;
    }

    unsigned long long total = 0ULL;
    for (int c = 0; c < cols; ++c) {
        total += prev[c][target];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long count_increasing_column_paths_with_target_sum(int rows, int cols, const int matrix[rows][cols], int target)
{
    if (rows <= 0 || cols <= 0 || target < 0 || rows > cols) {
        return 0ULL;
    }

    unsigned long long prev_storage[cols][target + 1];
    unsigned long long curr_storage[cols][target + 1];
    unsigned long long (*prev)[target + 1] = prev_storage;
    unsigned long long (*curr)[target + 1] = curr_storage;

    for (int c = 0; c < cols; ++c) {
        int s = 0;
        while (s <= target) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(target + 1 - s));
            vuint64m1_t z = __riscv_vmv_v_x_u64m1(0, vl);
            __riscv_vse64_v_u64m1((uint64_t *)&prev[c][s], z, vl);
            __riscv_vse64_v_u64m1((uint64_t *)&curr[c][s], z, vl);
            s += (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[0][c];
        if ((unsigned)v <= (unsigned)target) {
            prev[c][v] = 1ULL;
        }
    }

    unsigned long long prefix[target + 1];

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int s = 0;
            while (s <= target) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(target + 1 - s));
                vuint64m1_t z = __riscv_vmv_v_x_u64m1(0, vl);
                __riscv_vse64_v_u64m1((uint64_t *)&curr[c][s], z, vl);
                s += (int)vl;
            }
        }

        int s0 = 0;
        while (s0 <= target) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(target + 1 - s0));
            vuint64m1_t z = __riscv_vmv_v_x_u64m1(0, vl);
            __riscv_vse64_v_u64m1((uint64_t *)&prefix[s0], z, vl);
            s0 += (int)vl;
        }

        for (int c = 0; c < cols; ++c) {
            int v = matrix[r][c];
            if ((unsigned)v <= (unsigned)target) {
                int max_remain = target - v;
                int remain = 0;
                while (remain <= max_remain) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(max_remain + 1 - remain));
                    vuint64m1_t vp = __riscv_vle64_v_u64m1((const uint64_t *)&prefix[remain], vl);
                    __riscv_vse64_v_u64m1((uint64_t *)&curr[c][remain + v], vp, vl);
                    remain += (int)vl;
                }
            }

            int s = 0;
            while (s <= target) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(target + 1 - s));
                vuint64m1_t vp = __riscv_vle64_v_u64m1((const uint64_t *)&prefix[s], vl);
                vuint64m1_t vv = __riscv_vle64_v_u64m1((const uint64_t *)&prev[c][s], vl);
                vuint64m1_t vs = __riscv_vadd_vv_u64m1(vp, vv, vl);
                __riscv_vse64_v_u64m1((uint64_t *)&prefix[s], vs, vl);
                s += (int)vl;
            }
        }

        unsigned long long (*tmp)[target + 1] = prev;
        prev = curr;
        curr = tmp;
    }

    unsigned long long total = 0ULL;
    for (int c = 0; c < cols; ++c) {
        total += prev[c][target];
    }
    return total;
}
