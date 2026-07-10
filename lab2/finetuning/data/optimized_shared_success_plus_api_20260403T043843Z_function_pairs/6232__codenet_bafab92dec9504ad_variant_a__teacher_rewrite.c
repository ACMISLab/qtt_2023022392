/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6232
 * Dataset record id: teacher::codenet_bafab92dec9504ad_variant_a::whitelist_strict_v1
 * sample_id: codenet_bafab92dec9504ad_variant_a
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
int count_strided_subset_ways(const int *values, int n, int stride, int target, int *ways, int ways_len) {
    if (!values || !ways || n <= 0 || stride <= 0 || target < 0 || ways_len <= target) {
        return -1;
    }

    for (int s = 0; s <= target; ++s) {
        ways[s] = 0;
    }
    ways[0] = 1;

    for (int i = 0; i < n; i += stride) {
        int v = values[i];
        if (v <= 0 || v > target) {
            continue;
        }
        for (int s = target; s >= v; --s) {
            if (ways[s - v] == 0) {
                continue;
            }
            int merged = ways[s] + ways[s - v];
            ways[s] = (merged > 1000000000) ? 1000000000 : merged;
        }
    }

    int reachable_count = 0;
    for (int s = 0; s <= target; ++s) {
        if (ways[s] > 0) {
            ++reachable_count;
        }
    }

    if (ways[target] == 0) {
        for (int s = target - 1; s >= 0; --s) {
            if (ways[s] > 0) {
                ways[target] = ways[s];
                break;
            }
        }
    }

    return reachable_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_subset_ways(const int *values, int n, int stride, int target, int *ways, int ways_len)
{
    if (!values || !ways || n <= 0 || stride <= 0 || target < 0 || ways_len <= target) {
        return -1;
    }

    {
        size_t total = (size_t)target + 1;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(ways + (int)idx, vzero, vl);
            idx += vl;
        }
    }
    ways[0] = 1;

    for (int i = 0; i < n; i += stride) {
        int v = values[i];
        if (v <= 0 || v > target) {
            continue;
        }

        for (int s = target; s >= v; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(s - v + 1));
            int start = s - (int)vl + 1;

            vint32m1_t vsrc = __riscv_vle32_v_i32m1(ways + (start - v), vl);
            vint32m1_t vdst = __riscv_vle32_v_i32m1(ways + start, vl);
            vbool32_t msrc = __riscv_vmsne_vx_i32m1_b32(vsrc, 0, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
            vbool32_t msat = __riscv_vmsgt_vx_i32m1_b32(vsum, 1000000000, vl);
            vint32m1_t vcap = __riscv_vmerge_vxm_i32m1(vsum, 1000000000, msat, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vdst, vcap, msrc, vl);
            __riscv_vse32_v_i32m1(ways + start, vout, vl);

            s = start - 1;
        }
    }

    int reachable_count;
    {
        size_t total = (size_t)target + 1;
        size_t idx = 0;

        size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
        vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m4(total - idx);
            vint32m4_t vw = __riscv_vle32_v_i32m4(ways + (int)idx, vl);
            vbool8_t mpos = __riscv_vmsgt_vx_i32m4_b8(vw, 0, vl);
            vuint32m4_t vinc = __riscv_vmerge_vxm_u32m4(__riscv_vmv_v_x_u32m4(0, vl), 1, mpos, vl);
            vacc = __riscv_vadd_vv_u32m4(vacc, vinc, vl);
            idx += vl;
        }

        vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero32, vlmax);
        reachable_count = (int)__riscv_vmv_x_s_u32m1_u32(vsum);
    }

    if (ways[target] == 0) {
        for (int s = target - 1; s >= 0; --s) {
            if (ways[s] > 0) {
                ways[target] = ways[s];
                break;
            }
        }
    }

    return reachable_count;
}
