/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5410
 * Dataset record id: teacher::codenet_d72b845b7f0af5b9_variant_a::grounded_direct_v1
 * sample_id: codenet_d72b845b7f0af5b9_variant_a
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
int rotate_stride_clamp_reduce(int *nums, int numsSize, int stride, int clamp)
{
    if (nums == 0 || numsSize <= 0 || stride <= 0) {
        return 0;
    }

    int groups = (stride < numsSize) ? stride : numsSize;
    int score = 0;

    for (int base = 0; base < groups; ++base) {
        int tail = base + ((numsSize - 1 - base) / stride) * stride;
        int carry = *(nums + tail);

        for (int j = tail; j > base; j -= stride) {
            int v = *(nums + j - stride);
            if (v > clamp) {
                v = clamp;
            } else if (v < -clamp) {
                v = -clamp;
            }
            *(nums + j) = v;
            score += v;
        }

        if (carry > clamp) {
            carry = clamp;
        } else if (carry < -clamp) {
            carry = -clamp;
        }
        *(nums + base) = carry;
        score += carry;
    }

    for (int i = 1; i < numsSize; ++i) {
        int diff = nums[i] - nums[i - 1];
        if (diff < 0) {
            score += diff;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rotate_stride_clamp_reduce(int *nums, int numsSize, int stride, int clamp)
{
    if (nums == 0 || numsSize <= 0 || stride <= 0) {
        return 0;
    }

    int groups = (stride < numsSize) ? stride : numsSize;
    const int neg_clamp = -clamp;

    size_t n = (size_t)numsSize;
    size_t vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    for (size_t i = 0; i < n;) {
        vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(nums + i, vl);
        v = __riscv_vmin_vx_i32m1(v, clamp, vl);
        v = __riscv_vmax_vx_i32m1(v, neg_clamp, vl);
        __riscv_vse32_v_i32m1(nums + i, v, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += vl;
    }

    vl = __riscv_vsetvl_e32m1(n);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int score = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (int base = 0; base < groups; ++base) {
        int tail = base + ((numsSize - 1 - base) / stride) * stride;
        int carry = nums[tail];
        for (int j = tail; j > base; j -= stride) {
            nums[j] = nums[j - stride];
        }
        nums[base] = carry;
    }

    int pairs = numsSize - 1;
    if (pairs > 0) {
        size_t rem = (size_t)pairs;
        size_t idx = 0;
        vl = __riscv_vsetvl_e32m1(rem);
        vint32m1_t vacc2 = __riscv_vmv_v_x_i32m1(0, vl);

        while (rem) {
            vl = __riscv_vsetvl_e32m1(rem);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(nums + idx, vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1(nums + idx + 1, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vint32m1_t vneg = __riscv_vmin_vx_i32m1(vdiff, 0, vl);
            vacc2 = __riscv_vadd_vv_i32m1(vacc2, vneg, vl);
            idx += vl;
            rem -= vl;
        }

        vl = __riscv_vsetvl_e32m1((size_t)pairs);
        vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum2 = __riscv_vredsum_vs_i32m1_i32m1(vacc2, vzero2, vl);
        score += __riscv_vmv_x_s_i32m1_i32(vsum2);
    }

    return score;
}
