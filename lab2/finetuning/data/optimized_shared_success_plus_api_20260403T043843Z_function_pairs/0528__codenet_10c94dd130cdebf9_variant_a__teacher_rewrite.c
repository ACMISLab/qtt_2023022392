/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0528
 * Dataset record id: teacher::codenet_10c94dd130cdebf9_variant_a::grounded_direct_v1
 * sample_id: codenet_10c94dd130cdebf9_variant_a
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
int summarize_dual_track_stride(const int *values, int n, int stride, long long metrics[4]) {
    if (values == 0 || metrics == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int lane_max = values[0];
    int lane_alt = values[0];
    long long accepted_sum = values[0];
    long long penalty_sum = 0;
    int update_count = 1;
    int violation_count = 0;

    for (int i = stride; i < n; i += stride) {
        int x = *(values + i);
        if (x >= lane_max) {
            lane_alt = lane_max;
            lane_max = x;
            accepted_sum += x;
            update_count++;
        } else if (x >= lane_alt) {
            lane_alt = x;
            accepted_sum += x;
            update_count++;
        } else {
            penalty_sum += (long long)(lane_alt - x);
            violation_count++;
            if ((violation_count & 1) == 0) {
                lane_alt = (lane_alt + x) / 2;
            }
        }
    }

    metrics[0] = accepted_sum;
    metrics[1] = penalty_sum;
    metrics[2] = update_count;
    metrics[3] = violation_count;
    return violation_count == 0 ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int summarize_dual_track_stride(const int *values, int n, int stride, long long metrics[4])
{
    if (values == 0 || metrics == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int lane_max = values[0];
    int lane_alt = values[0];
    long long accepted_sum = (long long)values[0];
    long long penalty_sum = 0;
    int update_count = 1;
    int violation_count = 0;

    for (int i = stride; i < n; i += stride) {
        int x = values[i];
        if (x >= lane_max) {
            lane_alt = lane_max;
            lane_max = x;
            accepted_sum += (long long)x;
            update_count++;
        } else if (x >= lane_alt) {
            lane_alt = x;
            accepted_sum += (long long)x;
            update_count++;
        } else {
            penalty_sum += (long long)(lane_alt - x);
            violation_count++;
            if ((violation_count & 1) == 0) {
                lane_alt = (lane_alt + x) / 2;
            }
        }
    }

    long long tmp[4];
    tmp[0] = accepted_sum;
    tmp[1] = penalty_sum;
    tmp[2] = (long long)update_count;
    tmp[3] = (long long)violation_count;

    for (int off = 0; off < 4; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(4 - off));
        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(tmp + off), vl);
        __riscv_vse64_v_i64m1((int64_t *)(metrics + off), v, vl);
        off += (int)vl;
    }

    return violation_count == 0 ? 1 : 0;
}
