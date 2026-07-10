/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1953
 * Dataset record id: teacher::codenet_46ab49f05b175129_variant_a::grounded_direct_v1
 * sample_id: codenet_46ab49f05b175129_variant_a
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
int count_strided_combinations(const int *values, int length, int start, int step, int choose, int target, int *workspace) {
    if (!values || !workspace || length <= 0 || step <= 0 || choose < 0 || target < 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }
    if (start >= length) {
        return 0;
    }

    int width = target + 1;
    int cells = (choose + 1) * width;
    for (int i = 0; i < cells; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    int seen = 0;
    for (int idx = start; idx < length; idx += step) {
        int v = values[idx];
        if (v < 0 || v > target) {
            continue;
        }

        ++seen;
        int max_pick = seen < choose ? seen : choose;
        for (int pick = max_pick; pick >= 1; --pick) {
            int *curr = workspace + pick * width;
            int *prev = workspace + (pick - 1) * width;
            for (int sum = target; sum >= v; --sum) {
                int add = prev[sum - v];
                if (add > 0) {
                    if (curr[sum] > 2147483647 - add) {
                        curr[sum] = 2147483647;
                    } else {
                        curr[sum] += add;
                    }
                }
            }
        }
    }

    return workspace[choose * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_combinations(const int *values, int length, int start, int step, int choose, int target, int *workspace)
{
    if (!values || !workspace || length <= 0 || step <= 0 || choose < 0 || target < 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }
    if (start >= length) {
        return 0;
    }

    int width = target + 1;
    int cells = (choose + 1) * width;

    for (int i = 0; i < cells; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(workspace + i, vz, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    int seen = 0;
    for (int idx = start; idx < length; idx += step) {
        int v = values[idx];
        if (v < 0 || v > target) {
            continue;
        }

        ++seen;
        int max_pick = seen < choose ? seen : choose;
        for (int pick = max_pick; pick >= 1; --pick) {
            int *curr = workspace + pick * width;
            int *prev = workspace + (pick - 1) * width;

            int sum = target;
            while (sum >= v) {
                int count = sum - v + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                int chunk_start = sum - (int)vl + 1;

                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + chunk_start, vl);
                vint32m1_t vadd = __riscv_vle32_v_i32m1(prev + chunk_start - v, vl);
                vbool32_t m_add = __riscv_vmsgt_vx_i32m1_b32(vadd, 0, vl);

                vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vl);
                vint32m1_t vlim = __riscv_vsub_vv_i32m1(vmax, vadd, vl);
                vbool32_t m_ov = __riscv_vmsgt_vv_i32m1_b32(vcurr, vlim, vl);
                vbool32_t m_sat = __riscv_vmand_mm_b32(m_add, m_ov, vl);

                vint32m1_t vout = __riscv_vadd_vv_i32m1_m(m_add, vcurr, vadd, vl);
                vout = __riscv_vmerge_vxm_i32m1(vout, 2147483647, m_sat, vl);
                __riscv_vse32_v_i32m1(curr + chunk_start, vout, vl);

                sum -= (int)vl;
            }
        }
    }

    return workspace[choose * width + target];
}
