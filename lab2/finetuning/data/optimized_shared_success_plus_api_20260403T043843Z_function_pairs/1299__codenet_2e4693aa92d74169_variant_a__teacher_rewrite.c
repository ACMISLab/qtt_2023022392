/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1299
 * Dataset record id: teacher::codenet_2e4693aa92d74169_variant_a::grounded_direct_v1
 * sample_id: codenet_2e4693aa92d74169_variant_a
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
int codenet_fission_variant_a(const int *input, int length, int stride, int stop_token, int threshold, int *scratch, int scratch_cap, int *output, int *sum_out) {
    int idx = 0;
    int top = 0;
    int out_count = 0;
    int sum = 0;

    if (!input || !scratch || !output || !sum_out || length <= 0 || stride <= 0 || scratch_cap <= 0) {
        return 0;
    }

    while (idx < length && top < scratch_cap) {
        int v = *(input + idx);
        if (v == stop_token) {
            break;
        }

        if (v > threshold) {
            *(scratch + top) = v - threshold;
            top++;
        } else if (v < -threshold) {
            *(scratch + top) = v + threshold;
            top++;
        } else if ((v & 1) == 0) {
            *(scratch + top) = v / 2;
            top++;
        }

        idx += stride;
    }

    idx = top - 1;
    while (idx >= 0) {
        int v = *(scratch + idx);
        if ((v % 3) == 0) {
            v += stride;
        }
        *(output + out_count) = v;
        sum += v;
        out_count++;
        idx--;
    }

    *sum_out = sum;
    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_fission_variant_a(const int *input, int length, int stride, int stop_token, int threshold, int *scratch, int scratch_cap, int *output, int *sum_out)
{
    int idx = 0;
    int top = 0;
    int sum = 0;

    if (!input || !scratch || !output || !sum_out || length <= 0 || stride <= 0 || scratch_cap <= 0) {
        return 0;
    }

    while (idx < length && top < scratch_cap) {
        int v = input[idx];
        if (v == stop_token) {
            break;
        }

        if (v > threshold) {
            scratch[top++] = v - threshold;
        } else if (v < -threshold) {
            scratch[top++] = v + threshold;
        } else if ((v & 1) == 0) {
            scratch[top++] = v / 2;
        }

        idx += stride;
    }

    int out_count = top;
    if (top > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)top);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        int tail_sum = 0;

        int sidx = top - 1;
        int out_idx = 0;
        ptrdiff_t neg_stride_bytes = -(ptrdiff_t)sizeof(int);

        while (sidx + 1 >= (int)vl) {
            const int *base = scratch + sidx;
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, neg_stride_bytes, vl);

            vint32m1_t rem = __riscv_vrem_vx_i32m1(v, 3, vl);
            vbool32_t mdiv3 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            vint32m1_t vadd = __riscv_vadd_vx_i32m1(v, stride, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(v, vadd, mdiv3, vl);

            __riscv_vse32_v_i32m1(output + out_idx, vout, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);

            sidx -= (int)vl;
            out_idx += (int)vl;
        }

        while (sidx >= 0) {
            int v = scratch[sidx--];
            if ((v % 3) == 0) {
                v += stride;
            }
            output[out_idx++] = v;
            tail_sum += v;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
        int vec_sum = 0;
        __riscv_vse32_v_i32m1(&vec_sum, vred, 1);

        sum = vec_sum + tail_sum;
    }

    *sum_out = sum;
    return out_count;
}
