/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2649
 * Dataset record id: teacher::codenet_60e15ba0f258a27a_variant_a::grounded_direct_v1
 * sample_id: codenet_60e15ba0f258a27a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int compute_strided_residual_scores(const int *data, int length, int stride, int pivot, int *scores) {
    int lane, step, best_lane;

    if (!data || !scores || length <= 0 || stride <= 0) {
        return -1;
    }

    for (lane = 0; lane < stride; ++lane) {
        int gain = 0;
        int loss = 0;
        const int *p = data + lane;

        for (step = 0; lane + step * stride < length; ++step, p += stride) {
            int v = *p;

            if (v >= pivot) {
                gain += v - pivot;
            } else {
                loss += pivot - v;
            }

            if ((step & 1) == 1) {
                if (gain > loss) {
                    gain -= loss / 2;
                } else {
                    loss -= gain / 2;
                }
            }
        }

        scores[lane] = gain - loss;
    }

    best_lane = 0;
    for (lane = 1; lane < stride; ++lane) {
        if (scores[lane] > scores[best_lane]) {
            best_lane = lane;
        }
    }

    return best_lane;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_strided_residual_scores(const int *data, int length, int stride, int pivot, int *scores)
{
    if (!data || !scores || length <= 0 || stride <= 0) {
        return -1;
    }

    int lane_base = 0;
    while (lane_base < stride) {
        size_t vl_chunk = __riscv_vsetvl_e32m1((size_t)(stride - lane_base));
        vint32m1_t gain_v = __riscv_vmv_v_x_i32m1(0, vl_chunk);
        vint32m1_t loss_v = __riscv_vmv_v_x_i32m1(0, vl_chunk);

        for (int step = 0;; ++step) {
            int base = step * stride;
            int remaining = length - base;
            if (remaining <= lane_base) {
                break;
            }

            int count = remaining;
            if (count > stride) {
                count = stride;
            }

            int active = count - lane_base;
            if (active <= 0) {
                break;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)active);
            vint32m1_t v = __riscv_vle32_v_i32m1(data + base + lane_base, vl);

            vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(v, pivot, vl);
            vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(v, pivot, vl);
            vint32m1_t dg = __riscv_vsub_vx_i32m1(v, pivot, vl);
            vint32m1_t dl = __riscv_vrsub_vx_i32m1(v, pivot, vl);

            gain_v = __riscv_vadd_vv_i32m1_m(ge, gain_v, dg, vl);
            loss_v = __riscv_vadd_vv_i32m1_m(lt, loss_v, dl, vl);

            if (step & 1) {
                vint32m1_t gain_pre = gain_v;
                vint32m1_t loss_pre = loss_v;

                vbool32_t gt = __riscv_vmsgt_vv_i32m1_b32(gain_pre, loss_pre, vl);
                vbool32_t le = __riscv_vmsle_vv_i32m1_b32(gain_pre, loss_pre, vl);

                vint32m1_t loss_half = __riscv_vsra_vx_i32m1(loss_pre, 1, vl);
                vint32m1_t gain_half = __riscv_vsra_vx_i32m1(gain_pre, 1, vl);

                gain_v = __riscv_vsub_vv_i32m1_m(gt, gain_pre, loss_half, vl);
                loss_v = __riscv_vsub_vv_i32m1_m(le, loss_pre, gain_half, vl);
            }
        }

        __riscv_vsetvl_e32m1(vl_chunk);
        vint32m1_t score_v = __riscv_vsub_vv_i32m1(gain_v, loss_v, vl_chunk);
        __riscv_vse32_v_i32m1(scores + lane_base, score_v, vl_chunk);
        lane_base += (int)vl_chunk;
    }

    int best_lane = 0;
    for (int lane = 1; lane < stride; ++lane) {
        if (scores[lane] > scores[best_lane]) {
            best_lane = lane;
        }
    }

    return best_lane;
}
