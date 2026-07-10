/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1838
 * Dataset record id: teacher::codenet_4212f33239dee033_variant_a::grounded_direct_v1
 * sample_id: codenet_4212f33239dee033_variant_a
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
int select_base_channels(const int *quality, unsigned char *enabled, int channel_count, int min_quality, int *quality_sum) {
    int selected = 0;
    int sum = 0;

    if (channel_count <= 1) {
        if (quality_sum) {
            *quality_sum = 0;
        }
        return 0;
    }

    for (int ch = 1; ch < channel_count; ++ch) {
        if (!enabled[ch]) {
            continue;
        }

        if (quality[ch] < min_quality) {
            enabled[ch] = 0;
            continue;
        }

        selected++;
        sum += quality[ch];

        for (int idx = ch + ch; idx < channel_count; idx += ch) {
            if (quality[idx] <= quality[ch]) {
                enabled[idx] = 0;
            }
        }
    }

    if (quality_sum) {
        *quality_sum = sum;
    }
    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_base_channels(const int *quality, unsigned char *enabled, int channel_count, int min_quality, int *quality_sum)
{
    int selected = 0;
    int sum = 0;

    if (channel_count <= 1) {
        if (quality_sum) {
            *quality_sum = 0;
        }
        return 0;
    }

    for (int ch = 1; ch < channel_count; ++ch) {
        if (!enabled[ch]) {
            continue;
        }

        int qch = quality[ch];
        if (qch < min_quality) {
            enabled[ch] = 0;
            continue;
        }

        selected++;
        sum += qch;

        int idx = ch + ch;
        if (idx >= channel_count) {
            continue;
        }

        ptrdiff_t q_stride = (ptrdiff_t)ch * (ptrdiff_t)sizeof(int);
        ptrdiff_t en_stride = (ptrdiff_t)ch;

        while (idx < channel_count) {
            int elems = (channel_count - 1 - idx) / ch + 1;
            size_t vl = __riscv_vsetvl_e32m4((size_t)elems);

            vint32m4_t vq = __riscv_vlse32_v_i32m4((const int32_t *)(quality + idx), q_stride, vl);
            vbool8_t m_le = __riscv_vmsle_vx_i32m4_b8(vq, qch, vl);

            __riscv_vsse8_v_u8m1_m(m_le, (uint8_t *)(enabled + idx), en_stride, __riscv_vmv_v_x_u8m1(0, vl), vl);

            idx += (int)vl * ch;
        }
    }

    if (quality_sum) {
        *quality_sum = sum;
    }
    return selected;
}
