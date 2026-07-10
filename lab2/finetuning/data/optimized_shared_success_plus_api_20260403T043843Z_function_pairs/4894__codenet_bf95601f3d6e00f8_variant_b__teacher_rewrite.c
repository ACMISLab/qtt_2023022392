/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4894
 * Dataset record id: teacher::codenet_bf95601f3d6e00f8_variant_b::grounded_direct_v1
 * sample_id: codenet_bf95601f3d6e00f8_variant_b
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
int count_strict_sum_ways(int target, int picks, int min_value, int max_value) {
    if (target < 0 || picks < 0 || min_value > max_value) {
        return 0;
    }
    if (picks == 0) {
        return target == 0 ? 1 : 0;
    }

    const int max_picks = 128;
    const int max_target = 4096;
    if (picks > max_picks || target > max_target) {
        return -1;
    }

    int ways[129][4097];
    for (int k = 0; k <= picks; ++k) {
        for (int s = 0; s <= target; ++s) {
            ways[k][s] = 0;
        }
    }
    ways[0][0] = 1;

    for (int v = min_value; v <= max_value; ++v) {
        for (int k = picks; k >= 1; --k) {
            for (int s = target; s >= v; --s) {
                long long merged = (long long)ways[k][s] + (long long)ways[k - 1][s - v];
                if (merged > 2147483647LL) {
                    merged = 2147483647LL;
                }
                ways[k][s] = (int)merged;
            }
        }
    }

    return ways[picks][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_sum_ways(int target, int picks, int min_value, int max_value)
{
    if (target < 0 || picks < 0 || min_value > max_value) {
        return 0;
    }
    if (picks == 0) {
        return target == 0 ? 1 : 0;
    }

    const int max_picks = 128;
    const int max_target = 4096;
    if (picks > max_picks || target > max_target) {
        return -1;
    }

    int ways[129][4097];
    for (int k = 0; k <= picks; ++k) {
        int s = 0;
        while (s <= target) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target - s + 1));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&ways[k][s], vz, vl);
            s += (int)vl;
        }
    }
    ways[0][0] = 1;

    for (int v = min_value; v <= max_value; ++v) {
        for (int k = picks; k >= 1; --k) {
            int s = target;
            while (s >= v) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(s - v + 1));
                int start = s - (int)vl + 1;

                int *dst = &ways[k][start];
                const int *src = &ways[k - 1][start - v];

                vint32m1_t vdst = __riscv_vle32_v_i32m1(dst, vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                const vbool32_t mof = __riscv_vmslt_vx_i32m1_b32(vsum, 0, vl);
                vsum = __riscv_vmerge_vxm_i32m1(vsum, 2147483647, mof, vl);
                __riscv_vse32_v_i32m1(dst, vsum, vl);

                s = start - 1;
            }
        }
    }

    return ways[picks][target];
}
