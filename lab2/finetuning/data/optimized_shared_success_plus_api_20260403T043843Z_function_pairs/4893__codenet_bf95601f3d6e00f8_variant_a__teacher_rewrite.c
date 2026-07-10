/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4893
 * Dataset record id: teacher::codenet_bf95601f3d6e00f8_variant_a::grounded_direct_v1
 * sample_id: codenet_bf95601f3d6e00f8_variant_a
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
int count_increasing_sum_ways(int min_value, int max_value, int picks, int target, int *work, int work_len)
{
    if (work == 0 || picks < 0 || target < 0 || min_value > max_value) {
        return 0;
    }

    int width = target + 1;
    int needed = (picks + 1) * width;
    if (work_len < needed) {
        return 0;
    }

    for (int i = 0; i < needed; ++i) {
        work[i] = 0;
    }
    work[0] = 1;

    for (int v = min_value; v <= max_value; ++v) {
        if (v > target) {
            break;
        }
        for (int k = picks; k >= 1; --k) {
            int *curr = work + k * width;
            int *prev = curr - width;
            for (int s = target; s >= v; --s) {
                int add = prev[s - v];
                if (add != 0) {
                    curr[s] += add;
                }
            }
        }
    }

    return work[picks * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_sum_ways(int min_value, int max_value, int picks, int target, int *work, int work_len)
{
    if (work == 0 || picks < 0 || target < 0 || min_value > max_value) {
        return 0;
    }

    int width = target + 1;
    int needed = (picks + 1) * width;
    if (work_len < needed) {
        return 0;
    }

    for (int i = 0; i < needed; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(needed - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(work + i, vz, vl);
        i += (int)vl;
    }
    work[0] = 1;

    for (int v = min_value; v <= max_value; ++v) {
        if (v > target) {
            break;
        }

        int span = target - v + 1;
        for (int k = picks; k >= 1; --k) {
            int *curr = work + k * width;
            int *prev = curr - width;

            for (int off = 0; off < span; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - off));
                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + v + off, vl);
                vint32m1_t vadd = __riscv_vle32_v_i32m1(prev + off, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcurr, vadd, vl);
                __riscv_vse32_v_i32m1(curr + v + off, vsum, vl);
                off += (int)vl;
            }
        }
    }

    return work[picks * width + target];
}
