/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0464
 * Dataset record id: teacher::codenet_0b80365518cb1e65_variant_b::grounded_direct_v1
 * sample_id: codenet_0b80365518cb1e65_variant_b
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
unsigned long long count_increasing_column_sum_ways(int rows, int cols, int target, const int mat[rows][cols]) {
    if (rows <= 0 || cols <= 0 || target < 0) return 0ULL;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (mat[r][c] < 0) return 0ULL;
        }
    }

    unsigned long long dp_a[cols + 1][target + 1];
    unsigned long long dp_b[cols + 1][target + 1];
    unsigned long long (*next)[target + 1] = dp_a;
    unsigned long long (*cur)[target + 1] = dp_b;

    for (int k = 0; k <= cols; ++k) {
        for (int s = 0; s <= target; ++s) {
            next[k][s] = (s == 0) ? 1ULL : 0ULL;
        }
    }

    for (int r = rows - 1; r >= 0; --r) {
        for (int k = 0; k <= cols; ++k) {
            for (int s = 0; s <= target; ++s) {
                cur[k][s] = 0ULL;
            }
        }

        for (int k = cols - 1; k >= 0; --k) {
            for (int s = 0; s <= target; ++s) {
                unsigned long long ways = 0ULL;
                for (int c = k; c < cols; ++c) {
                    int v = mat[r][c];
                    if (v <= s) {
                        ways += next[c + 1][s - v];
                    }
                }
                cur[k][s] = ways;
            }
        }

        unsigned long long (*tmp)[target + 1] = next;
        next = cur;
        cur = tmp;
    }

    return next[0][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long count_increasing_column_sum_ways(int rows, int cols, int target,
                                                    const int mat[rows][cols])
{
    if (rows <= 0 || cols <= 0 || target < 0) {
        return 0ULL;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (mat[r][c] < 0) {
                return 0ULL;
            }
        }
    }

    unsigned long dp_a[cols + 1][target + 1];
    unsigned long dp_b[cols + 1][target + 1];
    unsigned long(*next)[target + 1] = dp_a;
    unsigned long(*cur)[target + 1] = dp_b;

    for (int k = 0; k <= cols; ++k) {
        next[k][0] = 1UL;
        for (int s = 1; s <= target; ++s) {
            next[k][s] = 0UL;
        }
    }

    for (int r = rows - 1; r >= 0; --r) {
        for (int s = 0; s <= target; ++s) {
            cur[cols][s] = 0UL;
        }

        for (int k = cols - 1; k >= 0; --k) {
            unsigned long *dst = cur[k];
            const unsigned long *dst_next = cur[k + 1];
            const unsigned long *src_next = next[k + 1];
            const int v = mat[r][k];

            if (v <= 0) {
                int i = 0;
                const int n = target + 1;
                while (i < n) {
                    const size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
                    vuint64m1_t a = __riscv_vle64_v_u64m1(dst_next + i, vl);
                    vuint64m1_t b = __riscv_vle64_v_u64m1(src_next + i, vl);
                    vuint64m1_t sum = __riscv_vadd_vv_u64m1(a, b, vl);
                    __riscv_vse64_v_u64m1(dst + i, sum, vl);
                    i += (int)vl;
                }
                continue;
            }

            if (v > target) {
                int i = 0;
                const int n = target + 1;
                while (i < n) {
                    const size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
                    vuint64m1_t a = __riscv_vle64_v_u64m1(dst_next + i, vl);
                    __riscv_vse64_v_u64m1(dst + i, a, vl);
                    i += (int)vl;
                }
                continue;
            }

            int i = 0;
            while (i < v) {
                const size_t vl = __riscv_vsetvl_e64m1((size_t)(v - i));
                vuint64m1_t a = __riscv_vle64_v_u64m1(dst_next + i, vl);
                __riscv_vse64_v_u64m1(dst + i, a, vl);
                i += (int)vl;
            }

            int j = 0;
            const int n2 = target + 1 - v;
            while (j < n2) {
                const size_t vl = __riscv_vsetvl_e64m1((size_t)(n2 - j));
                vuint64m1_t a = __riscv_vle64_v_u64m1(dst_next + v + j, vl);
                vuint64m1_t b = __riscv_vle64_v_u64m1(src_next + j, vl);
                vuint64m1_t sum = __riscv_vadd_vv_u64m1(a, b, vl);
                __riscv_vse64_v_u64m1(dst + v + j, sum, vl);
                j += (int)vl;
            }
        }

        unsigned long(*tmp)[target + 1] = next;
        next = cur;
        cur = tmp;
    }

    return next[0][target];
}
