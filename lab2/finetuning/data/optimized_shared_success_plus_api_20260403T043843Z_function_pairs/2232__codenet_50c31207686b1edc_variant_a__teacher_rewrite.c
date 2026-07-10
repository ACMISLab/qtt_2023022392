/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2232
 * Dataset record id: teacher::codenet_50c31207686b1edc_variant_a::grounded_direct_v1
 * sample_id: codenet_50c31207686b1edc_variant_a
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
int count_threshold_crossings(const int *data, int n, int stride, int threshold, int *lane_remainder) {
    if (!data || !lane_remainder || n <= 0 || stride <= 0 || threshold <= 0) {
        return 0;
    }

    int crossings = 0;
    for (int lane = 0; lane < stride; ++lane) {
        int running = 0;
        for (int idx = lane; idx < n; idx += stride) {
            int value = *(data + idx);
            running += value;

            if (running >= threshold) {
                crossings++;
                running -= threshold;
            } else if (running < 0) {
                running = 0;
            }
        }
        lane_remainder[lane] = running;
    }

    return crossings;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_threshold_crossings(const int *data, int n, int stride, int threshold, int *lane_remainder)
{
    if (!data || !lane_remainder || n <= 0 || stride <= 0 || threshold <= 0) {
        return 0;
    }

    int crossings = 0;
    for (int lane_base = 0; lane_base < stride; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - lane_base));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vthr = __riscv_vmv_v_x_i32m1(threshold, vl);

        vint32m1_t vrun = vzero;
        vint32m1_t vcross = vzero;

        for (int step = 0;; ++step) {
            int base_idx = step * stride + lane_base;
            if (base_idx >= n) {
                break;
            }

            int remaining = n - base_idx;
            unsigned int valid_len = (unsigned int)((remaining < (int)vl) ? remaining : (int)vl);
            vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, valid_len, vl);

            vint32m1_t vdata = __riscv_vle32_v_i32m1_m(mvalid, (const int32_t *)(data + base_idx), vl);
            vdata = __riscv_vmerge_vvm_i32m1(vzero, vdata, mvalid, vl);

            vrun = __riscv_vadd_vv_i32m1_m(mvalid, vrun, vdata, vl);

            vint32m1_t vrun_cmp = __riscv_vmerge_vvm_i32m1(vzero, vrun, mvalid, vl);
            vbool32_t mcross = __riscv_vmsgt_vx_i32m1_b32(vrun_cmp, threshold - 1, vl);

            vcross = __riscv_vadd_vv_i32m1_m(mcross, vcross, vone, vl);
            vrun = __riscv_vsub_vv_i32m1_m(mcross, vrun, vthr, vl);
            vrun = __riscv_vmax_vx_i32m1(vrun, 0, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(lane_remainder + lane_base), vrun, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcross, vzero, vl);
        crossings += __riscv_vmv_x_s_i32m1_i32(vred);

        lane_base += (int)vl;
    }

    return crossings;
}
