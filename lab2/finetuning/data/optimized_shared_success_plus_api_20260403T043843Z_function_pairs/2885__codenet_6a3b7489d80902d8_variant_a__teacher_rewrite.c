/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2885
 * Dataset record id: teacher::codenet_6a3b7489d80902d8_variant_a::grounded_direct_v1
 * sample_id: codenet_6a3b7489d80902d8_variant_a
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
int count_strided_pick_sum(const int *arr, int length, int step, int picks, int target) {
    if (arr == 0 || length <= 0 || step <= 0 || picks <= 0 || target < 0) return 0;
    if (target > 4096 || picks > 128) return 0;

    int usable = (length + step - 1) / step;
    if (picks > usable) return 0;

    int width = target + 1;
    int total = (picks + 1) * width;
    int dp[(128 + 1) * (4096 + 1)];

    for (int i = 0; i < total; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    int seen = 0;
    for (int pos = 0; pos < length; pos += step) {
        int v = *(arr + pos);
        ++seen;

        if (v <= 0 || v > target) continue;

        int max_k = seen < picks ? seen : picks;
        for (int k = max_k; k >= 1; --k) {
            int *curr = dp + k * width;
            int *prev = dp + (k - 1) * width;
            for (int s = target; s >= v; --s) {
                int add = prev[s - v];
                if (add != 0) {
                    int merged = curr[s] + add;
                    curr[s] = (merged < 1000000000) ? merged : 1000000000;
                }
            }
        }
    }

    return dp[picks * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_pick_sum(const int *arr, int length, int step, int picks, int target)
{
    if (arr == 0 || length <= 0 || step <= 0 || picks <= 0 || target < 0) return 0;
    if (target > 4096 || picks > 128) return 0;

    int usable = (length + step - 1) / step;
    if (picks > usable) return 0;

    int width = target + 1;
    int total = (picks + 1) * width;
    int dp[(128 + 1) * (4096 + 1)];

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp + i, vz, vl);
        i += (int)vl;
    }
    dp[0] = 1;

    int seen = 0;
    for (int pos = 0; pos < length; pos += step) {
        int v = arr[pos];
        ++seen;

        if (v <= 0 || v > target) continue;

        int max_k = seen < picks ? seen : picks;
        for (int k = max_k; k >= 1; --k) {
            int *curr = dp + k * width;
            int *prev = dp + (k - 1) * width;

            int s = target;
            while (s >= v) {
                int rem = s - v + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                int start = s - (int)vl + 1;

                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + start, vl);
                vint32m1_t vadd = __riscv_vle32_v_i32m1(prev + (start - v), vl);

                vbool32_t m_nonzero = __riscv_vmsne_vx_i32m1_b32(vadd, 0, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcurr, vadd, vl);
                vint32m1_t vsat = __riscv_vmin_vx_i32m1(vsum, 1000000000, vl);
                __riscv_vse32_v_i32m1_m(m_nonzero, curr + start, vsat, vl);

                s -= (int)vl;
            }
        }
    }

    return dp[picks * width + target];
}
