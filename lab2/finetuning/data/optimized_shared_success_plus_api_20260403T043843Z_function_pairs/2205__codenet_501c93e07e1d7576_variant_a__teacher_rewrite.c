/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2205
 * Dataset record id: teacher::codenet_501c93e07e1d7576_variant_a::grounded_direct_v1
 * sample_id: codenet_501c93e07e1d7576_variant_a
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
int count_stride_limited_combinations(const int *arr, int n, int choose, int limit, int stride) {
    enum { MAX_CHOOSE = 16, MAX_LIMIT = 4096, INT_MAX_FALLBACK = 2147483647 };
    int dp[MAX_CHOOSE + 1][MAX_LIMIT + 1];
    int i, j;

    if (!arr || n <= 0 || choose <= 0 || limit < 0 || stride <= 0) return 0;
    if (choose > MAX_CHOOSE || limit > MAX_LIMIT) return 0;

    for (i = 0; i <= choose; ++i) {
        for (j = 0; j <= limit; ++j) {
            dp[i][j] = 0;
        }
    }
    dp[0][0] = 1;

    for (i = 0; i < n; i += stride) {
        int v = *(arr + i);
        int seen = i / stride + 1;
        int used_max = seen < choose ? seen : choose;

        if (v < 0 || v > limit) continue;

        for (j = used_max; j >= 1; --j) {
            int s;
            for (s = limit; s >= v; --s) {
                int add = dp[j - 1][s - v];
                if (add != 0) {
                    int old = dp[j][s];
                    int next = old + add;
                    dp[j][s] = (next < old) ? INT_MAX_FALLBACK : next;
                }
            }
        }
    }

    {
        int total = 0;
        for (i = 0; i <= limit; ++i) {
            int ways = dp[choose][i];
            if (ways != 0) {
                int next = total + ways;
                total = (next < total) ? INT_MAX_FALLBACK : next;
            }
        }
        return total;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_limited_combinations(const int *arr, int n, int choose, int limit, int stride)
{
    enum { MAX_CHOOSE = 16, MAX_LIMIT = 4096, INT_MAX_FALLBACK = 2147483647 };
    int dp[MAX_CHOOSE + 1][MAX_LIMIT + 1];

    if (!arr || n <= 0 || choose <= 0 || limit < 0 || stride <= 0) return 0;
    if (choose > MAX_CHOOSE || limit > MAX_LIMIT) return 0;

    const int cols = limit + 1;
    for (int r = 0; r <= choose; ++r) {
        int idx = 0;
        while (idx < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - idx));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dp[r][idx], z, vl);
            idx += (int)vl;
        }
    }
    dp[0][0] = 1;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        int seen = i / stride + 1;
        int used_max = (seen < choose) ? seen : choose;

        if ((unsigned)v > (unsigned)limit) continue;

        const int count = limit - v + 1;
        for (int j = used_max; j >= 1; --j) {
            const uint32_t *add_ptr = (const uint32_t *)&dp[j - 1][0];
            uint32_t *dst_ptr = (uint32_t *)&dp[j][v];

            int idx = 0;
            while (idx < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
                vuint32m1_t vadd = __riscv_vle32_v_u32m1(add_ptr + idx, vl);
                vuint32m1_t vold = __riscv_vle32_v_u32m1(dst_ptr + idx, vl);

                vuint32m1_t vsum = __riscv_vadd_vv_u32m1(vold, vadd, vl);
                vsum = __riscv_vminu_vx_u32m1(vsum, (uint32_t)INT_MAX_FALLBACK, vl);

                vbool32_t m = __riscv_vmsne_vx_u32m1_b32(vadd, 0, vl);
                __riscv_vse32_v_u32m1_m(m, dst_ptr + idx, vsum, vl);

                idx += (int)vl;
            }
        }
    }

    {
        const uint32_t *p = (const uint32_t *)&dp[choose][0];
        const int count = limit + 1;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vlmax);

        int idx = 0;
        while (idx < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
            vuint32m1_t vways = __riscv_vle32_v_u32m1(p + idx, vl);
            vuint64m2_t w = __riscv_vwaddu_vx_u64m2(vways, 0, vl);
            vacc = __riscv_vadd_vv_u64m2(vacc, w, vl);
            idx += (int)vl;
        }

        __riscv_vsetvl_e64m2(vlmax);
        vuint64m1_t red = __riscv_vredsum_vs_u64m2_u64m1(vacc, __riscv_vmv_v_x_u64m1(0, vlmax), vlmax);
        uint64_t total = __riscv_vmv_x_s_u64m1_u64(red);
        if (total > (uint64_t)INT_MAX_FALLBACK) return INT_MAX_FALLBACK;
        return (int)total;
    }
}
