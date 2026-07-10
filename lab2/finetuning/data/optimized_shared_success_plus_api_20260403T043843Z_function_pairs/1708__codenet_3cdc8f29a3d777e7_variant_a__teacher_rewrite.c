/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1708
 * Dataset record id: teacher::codenet_3cdc8f29a3d777e7_variant_a::grounded_direct_v1
 * sample_id: codenet_3cdc8f29a3d777e7_variant_a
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
int max_strided_segment_sum(const int *data, int n, int stride, int bias)
{
    if (data == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int best = data[0] - bias;
    for (int lane = 0; lane < stride && lane < n; ++lane) {
        int running = 0;
        for (int idx = lane; idx < n; idx += stride) {
            int value = *(data + idx) - bias;
            if (running > 0) {
                running += value;
            } else {
                running = value;
            }
            if (running > best) {
                best = running;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_strided_segment_sum(const int *data, int n, int stride, int bias)
{
    if (data == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int lanes_total = stride < n ? stride : n;
    int best = data[0] - bias;

    for (int lane_base = 0; lane_base < lanes_total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lanes_total - lane_base));
        int lane_count = (int)vl;
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t running = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t best_v = __riscv_vmv_v_x_i32m1(best, vl);

        for (int k = 0;; ++k) {
            int start = lane_base + k * stride;
            if (start >= n) {
                break;
            }

            unsigned int remaining = (unsigned int)(n - start);
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

            vint32m1_t values = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(data + start), vl);
            values = __riscv_vsub_vx_i32m1(values, bias, vl);

            vint32m1_t running_nonneg = __riscv_vmax_vx_i32m1(running, 0, vl);
            vint32m1_t running_new = __riscv_vadd_vv_i32m1(running_nonneg, values, vl);
            running = __riscv_vmerge_vvm_i32m1(running, running_new, m_active, vl);
            best_v = __riscv_vmax_vv_i32m1(best_v, running, vl);
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(best, vl);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(best_v, vinit, vl);
        int32_t group_best = __riscv_vmv_x_s_i32m1_i32(vred);
        if (group_best > best) {
            best = (int)group_best;
        }

        lane_base += lane_count;
    }

    return best;
}
