/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3728
 * Dataset record id: teacher::codenet_8f579d6216ee1a11_variant_a::grounded_direct_v1
 * sample_id: codenet_8f579d6216ee1a11_variant_a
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
int conditional_stride_reduce_update(const int *input, int n, int stride, int target, int *output, int out_len) {
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || out_len <= 0) {
        return 0;
    }

    int sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += input[i * stride];
    }

    int written = 0;
    if (sum == target) {
        for (int i = 0; i < n && written < out_len; ++i) {
            int v = input[i * stride];
            if (v > 0) {
                output[written] = v + (written & 1);
                ++written;
            }
        }
    } else {
        int adjust = (target - sum) / n;
        for (int i = 0; i < n && i < out_len; ++i) {
            int v = input[i * stride] + adjust;
            if (v < 0) {
                v = 0;
            } else if ((i % 4) == 3) {
                v -= 1;
            }
            output[i] = v;
            ++written;
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int conditional_stride_reduce_update(const int *input, int n, int stride, int target, int *output, int out_len)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || out_len <= 0) {
        return 0;
    }

    long byte_stride = (long)stride * (long)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int32_t *pin = (const int32_t *)input;
    int remaining = n;
    while (remaining >= (int)vlmax) {
        vint32m1_t v = (stride == 1) ? __riscv_vle32_v_i32m1(pin, vlmax)
                                     : __riscv_vlse32_v_i32m1(pin, byte_stride, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        pin += (long)vlmax * (long)stride;
        remaining -= (int)vlmax;
    }

    int sum_tail = 0;
    for (int i = 0; i < remaining; ++i) {
        sum_tail += *pin;
        pin += stride;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vsum) + sum_tail;

    int written = 0;
    if (sum == target) {
        const int *p = input;
        for (int i = 0; i < n && written < out_len; ++i) {
            int v = *p;
            p += stride;
            if (v > 0) {
                output[written] = v + (written & 1);
                ++written;
            }
        }
    } else {
        int limit = (n < out_len) ? n : out_len;
        int adjust = (target - sum) / n;

        int i = 0;
        while (i < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
            const int32_t *base =
                (const int32_t *)(input + (long)i * (long)stride);
            vint32m1_t vin =
                (stride == 1) ? __riscv_vle32_v_i32m1(base, vl)
                              : __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vint32m1_t v = __riscv_vadd_vx_i32m1(vin, adjust, vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vclamp = __riscv_vmax_vx_i32m1(v, 0, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vbase = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
            vuint32m1_t mod4 = __riscv_vand_vx_u32m1(vbase, 3u, vl);
            vbool32_t m_mod3 = __riscv_vmseq_vx_u32m1_b32(mod4, 3u, vl);

            vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vdec = __riscv_vmerge_vvm_i32m1(vzero_i32, vone, m_mod3, vl);
            vdec = __riscv_vmerge_vvm_i32m1(vdec, vzero_i32, m_neg, vl);

            vint32m1_t vout = __riscv_vsub_vv_i32m1(vclamp, vdec, vl);
            __riscv_vse32_v_i32m1((int32_t *)(output + i), vout, vl);
            i += (int)vl;
        }

        written = limit;
    }

    return written;
}
