/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5044
 * Dataset record id: teacher::codenet_c582d31e6476668d_variant_a::grounded_direct_v1
 * sample_id: codenet_c582d31e6476668d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int weighted_prefix_stride_score(const char *editor, int editor_len, const int *weights, int weights_len, int stride)
{
    int i;
    int score = 0;
    int split = -1;

    if (editor_len <= 0 || weights_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < editor_len; ++i) {
        char ch = editor[i];
        int w = weights[(i * stride) % weights_len];

        if (ch == '\0') {
            break;
        }
        if (ch == ' ') {
            split = i;
            score += w;
            break;
        }

        if (ch >= '0' && ch <= '9') {
            score += w;
        } else if ((i & 1) == 0) {
            score += w / 2;
        } else {
            score -= (w > 1) ? (w / 3) : 0;
        }

        if (score < 0) {
            score = 0;
        }
    }

    if (split < 0) {
        for (i = stride; i < weights_len; i += stride) {
            int diff = weights[i] - weights[i - stride];
            if (diff > 0) {
                score += diff;
            }
        }
    }

    return score + ((split >= 0) ? split : i);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_prefix_stride_score(const char *editor, int editor_len, const int *weights, int weights_len, int stride)
{
    int i;
    int score = 0;
    int split = -1;

    if (editor_len <= 0 || weights_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int weight_idx = 0;
    const int stride_mod = stride % weights_len;

    for (i = 0; i < editor_len; ++i) {
        char ch = editor[i];
        int w = weights[weight_idx];

        if (ch == '\0') {
            break;
        }
        if (ch == ' ') {
            split = i;
            score += w;
            break;
        }

        if (ch >= '0' && ch <= '9') {
            score += w;
        } else if ((i & 1) == 0) {
            score += w / 2;
        } else {
            score -= (w > 1) ? (w / 3) : 0;
        }

        if (score < 0) {
            score = 0;
        }

        weight_idx += stride_mod;
        if (weight_idx >= weights_len) {
            weight_idx -= weights_len;
        }
    }

    if (split < 0) {
        const int term_count = (weights_len - 1) / stride;

        if (term_count > 0) {
            const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)term_count);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vacc = vzero;

            int processed = 0;
            while (processed < term_count) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(term_count - processed));
                const int *prev_base = weights + (ptrdiff_t)processed * (ptrdiff_t)stride;
                const int *curr_base = prev_base + stride;

                const vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_base, byte_stride, vl);
                const vint32m1_t vcurr = __riscv_vlse32_v_i32m1(curr_base, byte_stride, vl);
                const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcurr, vprev, vl);
                const vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vl);
                const vint32m1_t vzero_l = __riscv_vmv_v_x_i32m1(0, vl);
                const vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero_l, vdiff, mpos, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vpos, vl);
                processed += (int)vl;
            }

            const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            score += __riscv_vmv_x_s_i32m1_i32(vred);
        }

        i = (term_count + 1) * stride;
    }

    return score + ((split >= 0) ? split : i);
}
