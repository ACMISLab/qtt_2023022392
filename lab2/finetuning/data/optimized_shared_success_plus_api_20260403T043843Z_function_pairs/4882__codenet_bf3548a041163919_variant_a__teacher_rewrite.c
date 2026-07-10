/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4882
 * Dataset record id: teacher::codenet_bf3548a041163919_variant_a::grounded_direct_v1
 * sample_id: codenet_bf3548a041163919_variant_a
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
int gather_stride_cond_reduce(const int *in, int *out, int len, int start, int step1, int step2, int threshold)
{
    int i, step_a, step_b, toggle, w;
    long long running;

    if (len <= 0) return 0;
    if (start < 0) start = 0;
    if (start >= len) return 0;

    step_a = (step1 > 0) ? step1 : 1;
    step_b = (step2 > 0) ? step2 : 1;
    if (threshold < 0) threshold = -threshold;

    i = start;
    toggle = 0;
    w = 0;
    running = 0;

    while (i < len) {
        const int *src = in + i;
        int v = *src;

        if (v > threshold) {
            v = threshold;
        } else if (v < -threshold) {
            v = -threshold;
        }

        running += v;

        if ((running & 1LL) == 0) {
            out[w++] = v;
        } else {
            out[w++] = v - (int)(running % 7);
        }

        i += toggle ? step_b : step_a;
        toggle = 1 - toggle;
    }

    i = 0;
    while (i < w) {
        if (out[i] < 0) {
            out[i] = -out[i];
        } else if (threshold > 0 && out[i] > threshold) {
            out[i] -= threshold / 2;
        }
        i++;
    }

    return w;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gather_stride_cond_reduce(const int *in, int *out, int len, int start, int step1, int step2, int threshold)
{
    int i, step_a, step_b, toggle, w;
    long long running;

    if (len <= 0) return 0;
    if (start < 0) start = 0;
    if (start >= len) return 0;

    step_a = (step1 > 0) ? step1 : 1;
    step_b = (step2 > 0) ? step2 : 1;
    if (threshold < 0) threshold = -threshold;

    i = start;
    toggle = 0;
    w = 0;
    running = 0;

    while (i < len) {
        int v = in[i];

        if (v > threshold) {
            v = threshold;
        } else if (v < -threshold) {
            v = -threshold;
        }

        running += v;

        if ((running & 1LL) == 0) {
            out[w++] = v;
        } else {
            out[w++] = v - (int)(running % 7);
        }

        i += toggle ? step_b : step_a;
        toggle = 1 - toggle;
    }

    i = 0;
    while (i < w) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(w - i));
        const vint32m1_t v = __riscv_vle32_v_i32m1(out + i, vl);
        const vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, sign, vl), sign, vl);

        if (threshold > 0) {
            const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, threshold, vl);
            vabs = __riscv_vsub_vx_i32m1_m(m_gt, vabs, threshold / 2, vl);
        }

        __riscv_vse32_v_i32m1(out + i, vabs, vl);
        i += (int)vl;
    }

    return w;
}
