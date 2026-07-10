/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6998
 * Dataset record id: teacher::codenet_a57cb16760d3ba47_variant_a::grounded_direct_v1
 * sample_id: codenet_a57cb16760d3ba47_variant_a
 * split: val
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
int pivot_guided_stride_update(int *arr, int n, int stride, int gain, int loss)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int last = (n - 1) * stride;
    int pivot = arr[last];
    int below = 0;
    int above = 0;
    int score = 0;

    for (int i = 0; i < n - 1; ++i) {
        int idx = i * stride;
        int v = arr[idx];

        if (v <= pivot) {
            int updated = v + gain * (below + 1);
            arr[idx] = updated;
            score += updated;
            below++;
        } else {
            int updated = v - loss * (above + 1);
            arr[idx] = updated;
            score -= updated;
            above++;
        }
    }

    for (int idx = stride; idx < last; idx += 2 * stride) {
        arr[idx] += arr[idx - stride] / 2;
        score += arr[idx];
    }

    arr[last] = pivot + below - above;
    return score + arr[last];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pivot_guided_stride_update(int *arr, int n, int stride, int gain, int loss)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int last = (n - 1) * stride;
    int pivot = arr[last];
    int below = 0;
    int above = 0;
    int score = 0;

    for (int i = 0; i < n - 1; ++i) {
        int idx = i * stride;
        int v = arr[idx];

        if (v <= pivot) {
            int updated = v + gain * (below + 1);
            arr[idx] = updated;
            score += updated;
            below++;
        } else {
            int updated = v - loss * (above + 1);
            arr[idx] = updated;
            score -= updated;
            above++;
        }
    }

    int odd_count = (n - 1) / 2;
    if (odd_count > 0) {
        ptrdiff_t byte_stride2 = (ptrdiff_t)(2 * (ptrdiff_t)stride) * (ptrdiff_t)sizeof(int);
        const int32_t *p_prev = (const int32_t *)(arr + 0);
        int32_t *p_cur = (int32_t *)(arr + stride);

        int remaining = odd_count;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vprev = __riscv_vlse32_v_i32m1(p_prev, byte_stride2, vl);
            vint32m1_t vcur = __riscv_vlse32_v_i32m1(p_cur, byte_stride2, vl);

            vint32m1_t vshr = __riscv_vsra_vx_i32m1(vprev, 1, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vprev, 0, vl);
            vint32m1_t odd_bits = __riscv_vand_vx_i32m1(vprev, 1, vl);
            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(odd_bits, 0, vl);
            vbool32_t mcorr = __riscv_vmand_mm_b32(mneg, modd, vl);
            vint32m1_t vcorr = __riscv_vmv_v_x_i32m1(0, vl);
            vcorr = __riscv_vmerge_vxm_i32m1(vcorr, 1, mcorr, vl);
            vint32m1_t vhalf = __riscv_vadd_vv_i32m1(vshr, vcorr, vl);

            vint32m1_t vnew = __riscv_vadd_vv_i32m1(vcur, vhalf, vl);
            __riscv_vsse32_v_i32m1(p_cur, byte_stride2, vnew, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vnew, vl);

            ptrdiff_t adv = (ptrdiff_t)(2 * (ptrdiff_t)stride) * (ptrdiff_t)vl;
            p_prev += adv;
            p_cur += adv;
            remaining -= (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        score += (int)__riscv_vmv_x_s_i32m1_i32(red);
    }

    arr[last] = pivot + below - above;
    return score + arr[last];
}
