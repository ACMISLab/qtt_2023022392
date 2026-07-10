/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4422
 * Dataset record id: teacher::codenet_ab479a76c027489a_variant_b::grounded_direct_v1
 * sample_id: codenet_ab479a76c027489a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
long long count_increasing_digit_sums(int picks, int target, int max_digit) {
    long long curr[10][91];
    long long next[10][91];
    long long total = 0;
    int d, s, step, prev, nd;

    if (picks <= 0 || picks > 10) return 0;
    if (target < 0 || target > 90) return 0;
    if (max_digit < 0) return 0;
    if (max_digit > 9) max_digit = 9;

    for (d = 0; d < 10; ++d) {
        for (s = 0; s <= target; ++s) {
            curr[d][s] = 0;
        }
    }

    for (d = 0; d <= max_digit; ++d) {
        if (d <= target) curr[d][d] = 1;
    }

    for (step = 2; step <= picks; ++step) {
        for (d = 0; d < 10; ++d) {
            for (s = 0; s <= target; ++s) {
                next[d][s] = 0;
            }
        }

        for (prev = 0; prev <= max_digit; ++prev) {
            for (s = 0; s <= target; ++s) {
                long long ways = curr[prev][s];
                if (ways == 0) continue;
                for (nd = prev + 1; nd <= max_digit; ++nd) {
                    int ns = s + nd;
                    if (ns > target) break;
                    next[nd][ns] += ways;
                }
            }
        }

        for (d = 0; d < 10; ++d) {
            for (s = 0; s <= target; ++s) {
                curr[d][s] = next[d][s];
            }
        }
    }

    for (d = 0; d <= max_digit; ++d) {
        total += curr[d][target];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_increasing_digit_sums(int picks, int target, int max_digit)
{
    long long buf0[10][91];
    long long buf1[10][91];
    long long (*curr)[91] = buf0;
    long long (*next)[91] = buf1;
    long long total = 0;
    int d, step, prev, nd;

    if (picks <= 0 || picks > 10) return 0;
    if (target < 0 || target > 90) return 0;
    if (max_digit < 0) return 0;
    if (max_digit > 9) max_digit = 9;

    {
        int cols = target + 1;
        int rows = max_digit + 1;
        for (d = 0; d < rows; ++d) {
            int s = 0;
            while (s < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - s));
                vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(curr[d] + s), vz, vl);
                s += (int)vl;
            }
        }
    }

    for (d = 0; d <= max_digit; ++d) {
        if (d <= target) curr[d][d] = 1;
    }

    for (step = 2; step <= picks; ++step) {
        int cols = target + 1;
        int rows = max_digit + 1;

        for (d = 0; d < rows; ++d) {
            int s = 0;
            while (s < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - s));
                vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(next[d] + s), vz, vl);
                s += (int)vl;
            }
        }

        for (nd = 1; nd <= max_digit; ++nd) {
            int limit = target - nd;
            if (limit < 0) continue;
            for (prev = 0; prev < nd; ++prev) {
                int s = 0;
                while (s <= limit) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - s + 1));
                    vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)(curr[prev] + s), vl);
                    vint64m1_t vnext = __riscv_vle64_v_i64m1((const int64_t *)(next[nd] + s + nd), vl);
                    vint64m1_t vsum = __riscv_vadd_vv_i64m1(vnext, vcur, vl);
                    __riscv_vse64_v_i64m1((int64_t *)(next[nd] + s + nd), vsum, vl);
                    s += (int)vl;
                }
            }
        }

        long long (*tmp)[91] = curr;
        curr = next;
        next = tmp;
    }

    for (d = 0; d <= max_digit; ++d) {
        total += curr[d][target];
    }

    return total;
}
