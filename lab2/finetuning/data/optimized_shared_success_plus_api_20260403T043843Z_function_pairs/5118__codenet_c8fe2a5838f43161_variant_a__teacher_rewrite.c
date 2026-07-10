/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5118
 * Dataset record id: teacher::codenet_c8fe2a5838f43161_variant_a::grounded_direct_v1
 * sample_id: codenet_c8fe2a5838f43161_variant_a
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
int search_strided_delta(const int *input, int *delta_out, int n, int stride, int key, long long *sum_before_key)
{
    if (input == 0 || delta_out == 0 || sum_before_key == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int last = ((n - 1) / stride) * stride;
    int p = 0;
    int follow = -1;
    long long sum = 0;

    while (follow != last) {
        int value = input[p];
        if (follow >= 0) {
            int diff = value - input[follow];
            if (diff < 0) {
                diff = -diff;
            }
            delta_out[p] = diff;
            sum += diff;
        } else {
            delta_out[p] = 0;
        }

        if (value == key) {
            *sum_before_key = sum;
            return p;
        }

        follow = p;
        p += stride;
    }

    *sum_before_key = sum;
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search_strided_delta(const int *input, int *delta_out, int n, int stride, int key, long long *sum_before_key)
{
    if (input == 0 || delta_out == 0 || sum_before_key == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int last = ((n - 1) / stride) * stride;
    int count = last / stride + 1;

    delta_out[0] = 0;
    if (input[0] == key) {
        *sum_before_key = 0;
        return 0;
    }
    if (count == 1) {
        *sum_before_key = 0;
        return -1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int found = -1;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    int t = 1;
    while (t < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
        const int *curr_base = input + t * stride;
        const int *prev_base = input + (t - 1) * stride;

        vint32m1_t vcurr = __riscv_vlse32_v_i32m1(curr_base, byte_stride, vl);
        vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_base, byte_stride, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcurr, vprev, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdiff, 0, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);

        vbool32_t key_mask = __riscv_vmseq_vx_i32m1_b32(vcurr, key, vl);
        long key_lane = __riscv_vfirst_m_b32(key_mask, vl);

        if (key_lane >= 0) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t m_prefix = __riscv_vmsleu_vx_u32m1_b32(vid, (uint32_t)key_lane, vl);

            __riscv_vsse32_v_i32m1_m(m_prefix, delta_out + t * stride, byte_stride, vabs, vl);

            vint64m2_t vabs64 = __riscv_vsext_vf2_i64m2(vabs, vl);
            vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
            vint64m2_t vmasked = __riscv_vmerge_vvm_i64m2(vzero64, vabs64, m_prefix, vl);
            vacc64 = __riscv_vadd_vv_i64m2_tu(vacc64, vacc64, vmasked, vl);

            found = (t + (int)key_lane) * stride;
            break;
        }

        __riscv_vsse32_v_i32m1(delta_out + t * stride, byte_stride, vabs, vl);

        vacc64 = __riscv_vadd_vv_i64m2_tu(vacc64, vacc64, __riscv_vsext_vf2_i64m2(vabs, vl), vl);

        t += (int)vl;
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc64, vinit, vlmax);
    *sum_before_key = __riscv_vmv_x_s_i64m1_i64(vred);
    return found;
}
