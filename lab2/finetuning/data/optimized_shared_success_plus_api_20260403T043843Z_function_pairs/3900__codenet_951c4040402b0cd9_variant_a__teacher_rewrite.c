/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3900
 * Dataset record id: teacher::codenet_951c4040402b0cd9_variant_a::grounded_direct_v1
 * sample_id: codenet_951c4040402b0cd9_variant_a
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
int layered_stride_transition_cost(
    const int *values,
    const int *layer_offsets,
    const int *layer_sizes,
    int layers,
    int jump_penalty,
    int *dp_prev,
    int *dp_curr
) {
    if (!values || !layer_offsets || !layer_sizes || !dp_prev || !dp_curr || layers <= 0) {
        return -1;
    }

    if (jump_penalty < 0) {
        jump_penalty = -jump_penalty;
    }

    int first_size = layer_sizes[0];
    if (first_size <= 0) {
        return -1;
    }

    int first_off = layer_offsets[0];
    for (int j = 0; j < first_size; ++j) {
        int v = values[first_off + j];
        dp_prev[j] = (v >= 0) ? v : -v;
    }

    for (int i = 1; i < layers; ++i) {
        int prev_size = layer_sizes[i - 1];
        int curr_size = layer_sizes[i];
        int prev_off = layer_offsets[i - 1];
        int curr_off = layer_offsets[i];

        if (prev_size <= 0 || curr_size <= 0) {
            return -1;
        }

        for (int j = 0; j < curr_size; ++j) {
            dp_curr[j] = 0x3f3f3f3f;
        }

        for (int j = 0; j < curr_size; ++j) {
            int curr_v = values[curr_off + j];
            int best = 0x3f3f3f3f;

            for (int k = 0; k < prev_size; ++k) {
                int prev_v = values[prev_off + k];
                int diff = curr_v - prev_v;
                if (diff < 0) {
                    diff = -diff;
                }

                int step = j - k;
                if (step < 0) {
                    step = -step;
                }

                int cand = dp_prev[k] + diff + step * jump_penalty;
                if (cand < best) {
                    best = cand;
                }
            }

            if (((curr_v + j) & 1) == 0 && best > 0) {
                best -= 1;
            }

            dp_curr[j] = best;
        }

        int *tmp = dp_prev;
        dp_prev = dp_curr;
        dp_curr = tmp;
    }

    int last_size = layer_sizes[layers - 1];
    int result = dp_prev[0];
    for (int j = 1; j < last_size; ++j) {
        if (dp_prev[j] < result) {
            result = dp_prev[j];
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int layered_stride_transition_cost(const int *values, const int *layer_offsets, const int *layer_sizes, int layers, int jump_penalty, int *dp_prev, int *dp_curr)
{
    if (!values || !layer_offsets || !layer_sizes || !dp_prev || !dp_curr || layers <= 0) {
        return -1;
    }

    if (jump_penalty < 0) {
        jump_penalty = -jump_penalty;
    }

    int first_size = layer_sizes[0];
    if (first_size <= 0) {
        return -1;
    }

    int lane_idx[256];
    for (int t = 0; t < 256; ++t) {
        lane_idx[t] = t;
    }

    int first_off = layer_offsets[0];
    for (int j = 0; j < first_size; ) {
        int avl = first_size - j;
        if (avl > 256) {
            avl = 256;
        }
        size_t vl = __riscv_vsetvl_e32m1((size_t)avl);
        vint32m1_t vv = __riscv_vle32_v_i32m1(values + first_off + j, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vv, vneg, vl);
        __riscv_vse32_v_i32m1(dp_prev + j, vabs, vl);
        j += (int)vl;
    }

    for (int i = 1; i < layers; ++i) {
        int prev_size = layer_sizes[i - 1];
        int curr_size = layer_sizes[i];
        int prev_off = layer_offsets[i - 1];
        int curr_off = layer_offsets[i];

        if (prev_size <= 0 || curr_size <= 0) {
            return -1;
        }

        for (int j = 0; j < curr_size; ) {
            int avl = curr_size - j;
            if (avl > 256) {
                avl = 256;
            }
            size_t vl = __riscv_vsetvl_e32m1((size_t)avl);
            vint32m1_t vinf = __riscv_vmv_v_x_i32m1(0x3f3f3f3f, vl);
            __riscv_vse32_v_i32m1(dp_curr + j, vinf, vl);
            j += (int)vl;
        }

        for (int j = 0; j < curr_size; ++j) {
            int curr_v = values[curr_off + j];
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)prev_size);
            vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0x3f3f3f3f, vlmax);

            for (int k = 0; k < prev_size; ) {
                int avl = prev_size - k;
                if (avl > 256) {
                    avl = 256;
                }
                size_t vl = __riscv_vsetvl_e32m1((size_t)avl);

                vint32m1_t vprev_val = __riscv_vle32_v_i32m1(values + prev_off + k, vl);
                vint32m1_t vdp = __riscv_vle32_v_i32m1(dp_prev + k, vl);

                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vprev_val, curr_v, vl);
                vint32m1_t vdiff_neg = __riscv_vneg_v_i32m1(vdiff, vl);
                vint32m1_t vabs_diff = __riscv_vmax_vv_i32m1(vdiff, vdiff_neg, vl);

                vint32m1_t vlane = __riscv_vle32_v_i32m1(lane_idx, vl);
                vint32m1_t vk = __riscv_vadd_vx_i32m1(vlane, k, vl);
                vint32m1_t vstep = __riscv_vsub_vx_i32m1(vk, j, vl);
                vint32m1_t vstep_neg = __riscv_vneg_v_i32m1(vstep, vl);
                vint32m1_t vabs_step = __riscv_vmax_vv_i32m1(vstep, vstep_neg, vl);

                vint32m1_t vstep_cost = __riscv_vmul_vx_i32m1(vabs_step, jump_penalty, vl);
                vint32m1_t vcand = __riscv_vadd_vv_i32m1(vdp, vabs_diff, vl);
                vcand = __riscv_vadd_vv_i32m1(vcand, vstep_cost, vl);
                vbest = __riscv_vmin_vv_i32m1(vbest, vcand, vl);

                k += (int)vl;
            }

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0x3f3f3f3f, vlmax);
            vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
            int best = (int)__riscv_vmv_x_s_i32m1_i32(vred);

            if ((((curr_v + j) & 1) == 0) && (best > 0)) {
                best -= 1;
            }

            dp_curr[j] = best;
        }

        int *tmp = dp_prev;
        dp_prev = dp_curr;
        dp_curr = tmp;
    }

    int last_size = layer_sizes[layers - 1];
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)last_size);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0x3f3f3f3f, vlmax);
    for (int j = 0; j < last_size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(last_size - j));
        vint32m1_t vdp = __riscv_vle32_v_i32m1(dp_prev + j, vl);
        vbest = __riscv_vmin_vv_i32m1(vbest, vdp, vl);
        j += (int)vl;
    }
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0x3f3f3f3f, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
