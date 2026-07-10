/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6852
 * Dataset record id: teacher::codenet_666c9404ecc31291_variant_a::grounded_direct_v1
 * sample_id: codenet_666c9404ecc31291_variant_a
 * split: val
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
long max_strided_delta_gain(const int *arr, int n, int stride, int low_cutoff) {
    if (arr == 0 || n <= 1) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long best = 0;
    int initialized = 0;

    for (int lane = 0; lane < stride && lane + stride < n; ++lane) {
        long running = 0;
        int lane_initialized = 0;

        for (int i = lane + stride; i < n; i += stride) {
            long delta = (long)arr[i] - (long)arr[i - stride];
            if (arr[i] < low_cutoff) {
                delta -= (long)(low_cutoff - arr[i]);
            }

            if (!lane_initialized || running < 0) {
                running = delta;
                lane_initialized = 1;
            } else {
                running += delta;
            }

            if (!initialized || running > best) {
                best = running;
                initialized = 1;
            }
        }
    }

    if (!initialized) {
        return 0;
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long max_strided_delta_gain(const int *arr, int n, int stride, int low_cutoff)
{
    if (arr == 0 || n <= 1) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int lane_limit = stride;
    if (lane_limit > n - stride) {
        lane_limit = n - stride;
    }
    if (lane_limit <= 0) {
        return 0;
    }

    long running[lane_limit];
    long best_lane[lane_limit];

    for (int i = 0; i < lane_limit; ++i) {
        running[i] = 0;
        best_lane[i] = 0;
    }

    int step = 1;
    for (int base_curr = stride; base_curr < n; base_curr += stride, ++step) {
        int count = n - base_curr;
        if (count > lane_limit) {
            count = lane_limit;
        }

        for (int lane = 0; lane < count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - lane));

            vint32m1_t vcur32 = __riscv_vle32_v_i32m1(arr + base_curr + lane, vl);
            vint32m1_t vprev32 = __riscv_vle32_v_i32m1(arr + (base_curr - stride) + lane, vl);

            vint64m2_t vcur64 = __riscv_vwadd_vx_i64m2(vcur32, 0, vl);
            vint64m2_t vprev64 = __riscv_vwadd_vx_i64m2(vprev32, 0, vl);
            vint64m2_t vdelta = __riscv_vsub_vv_i64m2(vcur64, vprev64, vl);

            vbool32_t mlow = __riscv_vmslt_vx_i32m1_b32(vcur32, low_cutoff, vl);
            vint64m2_t vcur_minus_cut = __riscv_vsub_vx_i64m2(vcur64, (long)low_cutoff, vl);
            vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
            vint64m2_t vadj = __riscv_vmerge_vvm_i64m2(vzero64, vcur_minus_cut, mlow, vl);
            vdelta = __riscv_vadd_vv_i64m2(vdelta, vadj, vl);

            if (step == 1) {
                __riscv_vse64_v_i64m2((int64_t *)(void *)(running + lane), vdelta, vl);
                __riscv_vse64_v_i64m2((int64_t *)(void *)(best_lane + lane), vdelta, vl);
            } else {
                vint64m2_t vrunning = __riscv_vle64_v_i64m2((const int64_t *)(const void *)(running + lane), vl);
                vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vrunning, 0, vl);
                vint64m2_t vsum = __riscv_vadd_vv_i64m2(vrunning, vdelta, vl);
                vint64m2_t vnew = __riscv_vmerge_vvm_i64m2(vsum, vdelta, mneg, vl);
                __riscv_vse64_v_i64m2((int64_t *)(void *)(running + lane), vnew, vl);

                vint64m2_t vbest = __riscv_vle64_v_i64m2((const int64_t *)(const void *)(best_lane + lane), vl);
                vbest = __riscv_vmax_vv_i64m2(vbest, vnew, vl);
                __riscv_vse64_v_i64m2((int64_t *)(void *)(best_lane + lane), vbest, vl);
            }

            lane += (int)vl;
        }
    }

    long best = best_lane[0];
    for (int i = 1; i < lane_limit; ++i) {
        if (best_lane[i] > best) {
            best = best_lane[i];
        }
    }
    return best;
}
