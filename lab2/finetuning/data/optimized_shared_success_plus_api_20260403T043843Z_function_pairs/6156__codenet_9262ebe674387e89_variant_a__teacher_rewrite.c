/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6156
 * Dataset record id: teacher::codenet_9262ebe674387e89_variant_a::whitelist_strict_v1
 * sample_id: codenet_9262ebe674387e89_variant_a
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
int count_even_sum_combinations_stride(const int *arr, int len, int stride, int choose, int target, int *dp) {
    if (!arr || !dp || len <= 0 || stride <= 0 || choose < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int total_cells = (choose + 1) * width;
    for (int i = 0; i < total_cells; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int idx = 0; idx < len; idx += stride) {
        int v = arr[idx];
        if (v < 0 || v > target) {
            continue;
        }

        for (int used = choose - 1; used >= 0; --used) {
            int *from = dp + used * width;
            int *to = dp + (used + 1) * width;
            for (int s = 0; s <= target - v; ++s) {
                int ways = from[s];
                if (ways > 0) {
                    to[s + v] += ways;
                }
            }
        }
    }

    int result = 0;
    int *final_row = dp + choose * width;
    for (int s = 0; s <= target; ++s) {
        if ((s & 1) == 0 && final_row[s] > 0) {
            result += final_row[s];
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_even_sum_combinations_stride(const int *arr, int len, int stride, int choose, int target, int *dp)
{
    if (!arr || !dp || len <= 0 || stride <= 0 || choose < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int total_cells = (choose + 1) * width;
    for (int i = 0; i < total_cells; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_cells - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp + i, vzero, vl);
        i += (int)vl;
    }
    dp[0] = 1;

    for (int idx = 0; idx < len; idx += stride) {
        int v = arr[idx];
        if (v < 0 || v > target) {
            continue;
        }

        for (int used = choose - 1; used >= 0; --used) {
            int *from = dp + used * width;
            int *to = dp + (used + 1) * width;
            int limit = target - v + 1;

            for (int s = 0; s < limit; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - s));
                vint32m1_t vways = __riscv_vle32_v_i32m1(from + s, vl);
                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vways, 0, vl);
                vint32m1_t vto = __riscv_vle32_v_i32m1(to + s + v, vl);
                vto = __riscv_vadd_vv_i32m1_m(mpos, vto, vways, vl);
                __riscv_vse32_v_i32m1(to + s + v, vto, vl);

                s += (int)vl;
            }
        }
    }

    int *final_row = dp + choose * width;
    int n_even = (target / 2) + 1;

    size_t vl_sum = __riscv_vsetvl_e32m1((size_t)n_even);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_sum);

    for (int e = 0; e < n_even; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n_even - e));
        vint32m1_t vvals = __riscv_vlse32_v_i32m1(final_row + (size_t)e * 2u, (ptrdiff_t)8, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vvals, 0, vl);
        vacc = __riscv_vadd_vv_i32m1_m(mpos, vacc, vvals, vl);
        e += (int)vl;
    }

    vl_sum = __riscv_vsetvl_e32m1((size_t)n_even);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_sum);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_sum);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
