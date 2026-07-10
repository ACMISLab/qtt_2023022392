/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6721
 * Dataset record id: teacher::codenet_345c7402f57610ba_variant_a::grounded_direct_v1
 * sample_id: codenet_345c7402f57610ba_variant_a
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
int smooth_and_reduce_stride(int *data, int n, int stride, int limit_diff) {
    if (data == 0 || n <= 0 || stride <= 0 || limit_diff < 0) {
        return 0;
    }

    int total = 0;
    for (int lane = 0; lane < stride; ++lane) {
        int idx = lane;
        if (idx < n) {
            total += data[idx];
        }
        idx += stride;

        while (idx < n) {
            int *cur_ptr = data + idx;
            int prev = *(cur_ptr - stride);
            int cur = *cur_ptr;

            if (cur > prev + limit_diff) {
                cur = prev + limit_diff;
                *cur_ptr = cur;
            } else if (cur < prev - limit_diff) {
                cur = prev - limit_diff;
                *cur_ptr = cur;
            }

            total += cur;
            idx += stride;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_and_reduce_stride(int *data, int n, int stride, int limit_diff)
{
    if (data == 0 || n <= 0 || stride <= 0 || limit_diff < 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int lane_count0 = stride;
    if (lane_count0 > n) {
        lane_count0 = n;
    }
    for (int off = 0; off < lane_count0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_count0 - off));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data + off), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        off += (int)vl;
    }

    for (int base = stride; base < n; base += stride) {
        int lane_count = stride;
        int remaining = n - base;
        if (lane_count > remaining) {
            lane_count = remaining;
        }

        for (int off = 0; off < lane_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_count - off));

            const int32_t *prev_ptr = (const int32_t *)(data + (base - stride) + off);
            int32_t *cur_ptr = (int32_t *)(data + base + off);

            vint32m1_t vprev = __riscv_vle32_v_i32m1(prev_ptr, vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1(cur_ptr, vl);

            vint32m1_t vhigh = __riscv_vadd_vx_i32m1(vprev, (int32_t)limit_diff, vl);
            vint32m1_t vlow = __riscv_vsub_vx_i32m1(vprev, (int32_t)limit_diff, vl);
            vcur = __riscv_vmax_vv_i32m1(vcur, vlow, vl);
            vcur = __riscv_vmin_vv_i32m1(vcur, vhigh, vl);

            __riscv_vse32_v_i32m1(cur_ptr, vcur, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcur, vl);

            off += (int)vl;
        }
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int total = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    return total;
}
