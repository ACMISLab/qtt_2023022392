/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5460
 * Dataset record id: teacher::codenet_d92d419874d236ba_variant_a::grounded_direct_v1
 * sample_id: codenet_d92d419874d236ba_variant_a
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
long long count_k_sum_strided(const int *arr, int len, int step, int pick_count, int target, long long *workspace)
{
    int width = target + 1;
    int total_cells = (pick_count + 1) * width;

    for (int i = 0; i < total_cells; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int idx = 0; idx < len; idx += (step > 0 ? step : 1)) {
        int v = arr[idx];
        if (v < 0 || v > target) {
            continue;
        }

        for (int k = pick_count - 1; k >= 0; --k) {
            long long *from = workspace + k * width;
            long long *to = from + width;

            for (int sum = target - v; sum >= 0; --sum) {
                long long ways = from[sum];
                if (ways != 0) {
                    to[sum + v] += ways;
                }
            }
        }
    }

    return workspace[pick_count * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_k_sum_strided(const int *arr, int len, int step, int pick_count, int target, long long *workspace)
{
    int width = target + 1;
    int total_cells = (pick_count + 1) * width;

    for (int i = 0; i < total_cells; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(total_cells - i));
        vint64m1_t zeros = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(workspace + i), zeros, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    int inc = (step > 0) ? step : 1;
    for (int idx = 0; idx < len; idx += inc) {
        int v = arr[idx];
        if (v < 0 || v > target) {
            continue;
        }

        int span = target - v + 1;
        for (int k = pick_count - 1; k >= 0; --k) {
            long long *from = workspace + k * width;
            long long *to = from + width;

            for (int sum = 0; sum < span; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(span - sum));
                vint64m1_t from_v = __riscv_vle64_v_i64m1((const int64_t *)(from + sum), vl);
                vint64m1_t to_v = __riscv_vle64_v_i64m1((const int64_t *)(to + v + sum), vl);
                vint64m1_t out_v = __riscv_vadd_vv_i64m1(to_v, from_v, vl);
                __riscv_vse64_v_i64m1((int64_t *)(to + v + sum), out_v, vl);
                sum += (int)vl;
            }
        }
    }

    return workspace[pick_count * width + target];
}
