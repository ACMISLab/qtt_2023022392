/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7261
 * Dataset record id: teacher::codenet_3ab98372a090478b_variant_a::grounded_direct_v1
 * sample_id: codenet_3ab98372a090478b_variant_a
 * split: test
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
int count_strided_k_sum(const int *arr, int len, int pick_n, int target_sum, int stride, int *dp, int dp_len)
{
    if (target_sum < 0 || pick_n < 0 || stride <= 0) return 0;
    if (pick_n == 0 && target_sum == 0) return 1;
    if (pick_n == 0 || len <= 0 || arr == 0 || dp == 0) return 0;

    int cols = target_sum + 1;
    int need = (pick_n + 1) * cols;
    if (dp_len < need) return 0;

    for (int i = 0; i < need; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int i = 0; i < len; ++i) {
        int v = *(arr + i * stride);
        if (v < 0 || v > target_sum) {
            continue;
        }
        for (int used = pick_n; used >= 1; --used) {
            int *cur = dp + used * cols;
            int *prev = dp + (used - 1) * cols;
            for (int s = target_sum; s >= v; --s) {
                int add = prev[s - v];
                if (add != 0) {
                    cur[s] += add;
                }
            }
        }
    }

    return dp[pick_n * cols + target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum(const int *arr, int len, int pick_n, int target_sum, int stride, int *dp, int dp_len)
{
    if (target_sum < 0 || pick_n < 0 || stride <= 0) return 0;
    if (pick_n == 0 && target_sum == 0) return 1;
    if (pick_n == 0 || len <= 0 || arr == 0 || dp == 0) return 0;

    int cols = target_sum + 1;
    int need = (pick_n + 1) * cols;
    if (dp_len < need) return 0;

    {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vzmax = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;
        for (; i + (int)vlmax <= need; i += (int)vlmax) {
            __riscv_vse32_v_i32m1((int32_t *)(dp + i), vzmax, vlmax);
        }
        if (i < need) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(need - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp + i), vz, vl);
        }
    }
    dp[0] = 1;

    size_t vlmax32 = __riscv_vsetvlmax_e32m1();
    for (int i = 0; i < len; ++i) {
        int v = *(arr + (ptrdiff_t)i * (ptrdiff_t)stride);
        if (v < 0 || v > target_sum) {
            continue;
        }
        for (int used = pick_n; used >= 1; --used) {
            int *cur = dp + used * cols;
            int *prev = dp + (used - 1) * cols;
            int s = v;
            for (; s + (int)vlmax32 <= target_sum + 1; s += (int)vlmax32) {
                size_t vl = vlmax32;
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev + (s - v)), vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(cur + s), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
                __riscv_vse32_v_i32m1((int32_t *)(cur + s), vsum, vl);
            }
            if (s <= target_sum) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(target_sum - s + 1));
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev + (s - v)), vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(cur + s), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
                __riscv_vse32_v_i32m1((int32_t *)(cur + s), vsum, vl);
            }
        }
    }

    return dp[pick_n * cols + target_sum];
}
