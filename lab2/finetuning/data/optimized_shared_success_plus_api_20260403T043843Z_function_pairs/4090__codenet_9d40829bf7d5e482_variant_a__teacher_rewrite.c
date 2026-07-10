/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4090
 * Dataset record id: teacher::codenet_9d40829bf7d5e482_variant_a::grounded_direct_v1
 * sample_id: codenet_9d40829bf7d5e482_variant_a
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
int count_strided_sum_ways(const int *values, int n, int picks, int target, int stride, int limit, int *workspace, int workspace_len) {
    if (values == 0 || workspace == 0 || n <= 0 || picks < 0 || target < 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (limit <= 0) {
        limit = 2147483647;
    }

    int width = target + 1;
    if (workspace_len < width * 2) {
        return 0;
    }

    int *prev = workspace;
    int *curr = workspace + width;

    for (int s = 0; s <= target; ++s) {
        prev[s] = 0;
    }
    prev[0] = 1;

    for (int round = 0; round < picks; ++round) {
        for (int s = 0; s <= target; ++s) {
            curr[s] = 0;
        }

        int start = round % stride;
        for (int idx = start; idx < n; idx += stride) {
            int v = *(values + idx);
            if (v < 0) {
                continue;
            }

            for (int s = 0; s + v <= target; ++s) {
                int ways = prev[s];
                if (ways == 0) {
                    continue;
                }

                int pos = s + v;
                if (curr[pos] >= limit - ways) {
                    curr[pos] = limit;
                } else {
                    curr[pos] += ways;
                }
            }
        }

        int active = 0;
        for (int s = 0; s <= target; ++s) {
            prev[s] = curr[s];
            active += (curr[s] != 0);
        }

        if (active == 0) {
            break;
        }
    }

    return prev[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_sum_ways(const int *values, int n, int picks, int target, int stride, int limit, int *workspace, int workspace_len)
{
    if (values == 0 || workspace == 0 || n <= 0 || picks < 0 || target < 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (limit <= 0) {
        limit = 2147483647;
    }

    int width = target + 1;
    if (workspace_len < width * 2) {
        return 0;
    }

    int *prev = workspace;
    int *curr = workspace + width;

    for (int s = 0; s <= target; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(target + 1 - s));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prev + s, vzero, vl);
        s += (int)vl;
    }
    prev[0] = 1;

    for (int round = 0; round < picks; ++round) {
        for (int s = 0; s <= target; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target + 1 - s));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(curr + s, vzero, vl);
            s += (int)vl;
        }

        int start = round % stride;
        for (int idx = start; idx < n; idx += stride) {
            int v = *(values + idx);
            if (v < 0 || v > target) {
                continue;
            }

            int count = target - v + 1;
            for (int s = 0; s < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - s));
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + s, vl);
                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + v + s, vl);

                vint32m1_t vlimit_minus_prev = __riscv_vadd_vx_i32m1(__riscv_vneg_v_i32m1(vprev, vl), limit, vl);
                vbool32_t m_sat = __riscv_vmsge_vv_i32m1_b32(vcurr, vlimit_minus_prev, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcurr, vprev, vl);
                vint32m1_t vlimit = __riscv_vmv_v_x_i32m1(limit, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vsum, vlimit, m_sat, vl);
                __riscv_vse32_v_i32m1(curr + v + s, vout, vl);
                s += (int)vl;
            }
        }

        int active = 0;
        for (int s = 0; s <= target; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target + 1 - s));
            vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + s, vl);
            __riscv_vse32_v_i32m1(prev + s, vcurr, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vcurr, 0, vl);
            active += (int)__riscv_vcpop_m_b32(m_nz, vl);

            s += (int)vl;
        }

        if (active == 0) {
            break;
        }
    }

    return prev[target];
}
