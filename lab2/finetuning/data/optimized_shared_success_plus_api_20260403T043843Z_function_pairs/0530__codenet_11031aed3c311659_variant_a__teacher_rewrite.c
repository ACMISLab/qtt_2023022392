/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0530
 * Dataset record id: teacher::codenet_11031aed3c311659_variant_a::grounded_direct_v1
 * sample_id: codenet_11031aed3c311659_variant_a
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
long long max_strided_threshold_subsum(const int *data, int n, int stride, int threshold, long long *lane_best_out) {
    if (data == 0 || lane_best_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long global_best = -9223372036854775807LL;

    for (int lane = 0; lane < stride; ++lane) {
        if (lane >= n) {
            lane_best_out[lane] = 0;
            continue;
        }

        long long running = 0;
        long long lane_best = -9223372036854775807LL;

        for (int idx = lane; idx < n; idx += stride) {
            long long v = (long long)data[idx];
            if (v < (long long)threshold) {
                v = v - ((long long)threshold - v);
            }

            running += v;

            if (running > lane_best) {
                lane_best = running;
            }
            if (running < 0) {
                running = 0;
            }
        }

        lane_best_out[lane] = lane_best;
        if (lane_best > global_best) {
            global_best = lane_best;
        }
    }

    return global_best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

long long max_strided_threshold_subsum(const int *data, int n, int stride, int threshold, long long *lane_best_out)
{
    if (data == 0 || lane_best_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const long long neg_inf = -9223372036854775807LL;
    long long global_best = neg_inf;

    const long long t64 = (long long)threshold;

    int64_t expanded[n];
    for (int i = 0; i < n; ++i) {
        expanded[i] = (int64_t)data[i];
    }

    int lanes_to_process = stride < n ? stride : n;

    for (int lane0 = 0; lane0 < lanes_to_process; ) {
        size_t vl0 = __riscv_vsetvl_e64m1((size_t)(lanes_to_process - lane0));
        vint64m1_t vrunning = __riscv_vmv_v_x_i64m1(0, vl0);
        vint64m1_t vbest = __riscv_vmv_v_x_i64m1((int64_t)neg_inf, vl0);

        for (int j = 0; ; ++j) {
            int base = j * stride + lane0;
            if (base >= n) {
                break;
            }

            int active = n - base;
            if (active <= 0) {
                break;
            }
            if (active > (int)vl0) {
                active = (int)vl0;
            }

            size_t vl = __riscv_vsetvl_e64m1((size_t)active);

            vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(expanded + base), vl);
            vbool64_t mlt = __riscv_vmslt_vx_i64m1_b64(vx, (int64_t)t64, vl);

            vint64m1_t vtwice = __riscv_vadd_vv_i64m1(vx, vx, vl);
            vint64m1_t vlow = __riscv_vadd_vx_i64m1(vtwice, (int64_t)(-t64), vl);
            vint64m1_t vadj = __riscv_vmerge_vvm_i64m1(vx, vlow, mlt, vl);

            vrunning = __riscv_vadd_vv_i64m1(vrunning, vadj, vl);
            vbest = __riscv_vmax_vv_i64m1(vbest, vrunning, vl);

            vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(vrunning, 0, vl);
            vrunning = __riscv_vmerge_vvm_i64m1(vrunning, __riscv_vmv_v_x_i64m1(0, vl), mneg, vl);
        }

        (void)__riscv_vsetvl_e64m1(vl0);
        __riscv_vse64_v_i64m1((int64_t *)(lane_best_out + lane0), vbest, vl0);

        vint64m1_t vmaxv = __riscv_vredmax_vs_i64m1_i64m1(vbest, __riscv_vmv_v_x_i64m1((int64_t)neg_inf, vl0), vl0);
        long long group_max = (long long)__riscv_vmv_x_s_i64m1_i64(vmaxv);
        if (group_max > global_best) {
            global_best = group_max;
        }

        lane0 += (int)vl0;
    }

    for (int lane = lanes_to_process; lane < stride; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(stride - lane));
        __riscv_vse64_v_i64m1((int64_t *)(lane_best_out + lane), __riscv_vmv_v_x_i64m1(0, vl), vl);
        lane += (int)vl;
    }

    return global_best;
}
