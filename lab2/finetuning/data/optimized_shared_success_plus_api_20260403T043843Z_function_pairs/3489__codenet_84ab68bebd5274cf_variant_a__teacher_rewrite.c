/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3489
 * Dataset record id: teacher::codenet_84ab68bebd5274cf_variant_a::grounded_direct_v1
 * sample_id: codenet_84ab68bebd5274cf_variant_a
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
int count_stride_subset_score(const int *values, int n, int limit, int stride, int max_sum, int *dp) {
    const int mod = 1000000007;
    if (values == 0 || dp == 0 || n <= 0 || max_sum < 0) {
        return 0;
    }
    if (limit < 0) {
        limit = 0;
    }
    if (limit >= n) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int s = 0; s <= max_sum; ++s) {
        dp[s] = 0;
    }
    dp[0] = 1;

    for (int i = limit; i < n; i += stride) {
        int v = *(values + i);
        if (v < 0 || v > max_sum) {
            continue;
        }

        if (v == 0) {
            for (int s = 0; s <= max_sum; ++s) {
                int doubled = dp[s] + dp[s];
                if (doubled >= mod) {
                    doubled -= mod;
                }
                dp[s] = doubled;
            }
            continue;
        }

        for (int s = max_sum; s >= v; --s) {
            int ways = dp[s - v];
            if (ways == 0) {
                continue;
            }
            int merged = dp[s] + ways;
            if (merged >= mod) {
                merged -= mod;
            }
            dp[s] = merged;
        }
    }

    int ans = 0;
    for (int s = 0; s <= max_sum; ++s) {
        if ((s & 1) == 0) {
            ans += dp[s];
            if (ans >= mod) {
                ans -= mod;
            }
        } else {
            ans -= dp[s];
            if (ans < 0) {
                ans += mod;
            }
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_subset_score(const int *values, int n, int limit, int stride, int max_sum, int *dp)
{
    const int mod = 1000000007;
    if (values == 0 || dp == 0 || n <= 0 || max_sum < 0) {
        return 0;
    }
    if (limit < 0) {
        limit = 0;
    }
    if (limit >= n) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int total = max_sum + 1;
    {
        int s = 0;
        while (s < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - s));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dp + s, vz, vl);
            s += (int)vl;
        }
        dp[0] = 1;
    }

    for (int i = limit; i < n; i += stride) {
        int v = *(values + i);
        if (v < 0 || v > max_sum) {
            continue;
        }

        if (v == 0) {
            int s = 0;
            while (s < total) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - s));
                vint32m1_t vd = __riscv_vle32_v_i32m1(dp + s, vl);
                vint32m1_t vd2 = __riscv_vadd_vv_i32m1(vd, vd, vl);
                vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(vd2, mod, vl);
                vint32m1_t vd2_sub = __riscv_vsub_vx_i32m1(vd2, mod, vl);
                vd2 = __riscv_vmerge_vvm_i32m1(vd2, vd2_sub, ge, vl);
                __riscv_vse32_v_i32m1(dp + s, vd2, vl);
                s += (int)vl;
            }
            continue;
        }

        int s_hi = max_sum;
        while (s_hi >= v) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(s_hi - v + 1));
            int base = s_hi - (int)vl + 1;

            vint32m1_t vdst = __riscv_vle32_v_i32m1(dp + base, vl);
            vint32m1_t vsrc = __riscv_vle32_v_i32m1(dp + base - v, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(vsrc, 0, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
            vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(vsum, mod, vl);
            vint32m1_t vsum_sub = __riscv_vsub_vx_i32m1(vsum, mod, vl);
            vint32m1_t vres = __riscv_vmerge_vvm_i32m1(vsum, vsum_sub, ge, vl);
            __riscv_vse32_v_i32m1_m(nz, dp + base, vres, vl);

            s_hi = base - 1;
        }
    }

    int ans = 0;
    for (int s = 0; s <= max_sum; ++s) {
        int v = dp[s];
        if ((s & 1) == 0) {
            ans += v;
            if (ans >= mod) {
                ans -= mod;
            }
        } else {
            ans -= v;
            if (ans < 0) {
                ans += mod;
            }
        }
    }
    return ans;
}
