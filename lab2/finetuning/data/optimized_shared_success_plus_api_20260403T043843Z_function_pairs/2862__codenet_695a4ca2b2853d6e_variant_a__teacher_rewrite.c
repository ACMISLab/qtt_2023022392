/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2862
 * Dataset record id: teacher::codenet_695a4ca2b2853d6e_variant_a::grounded_direct_v1
 * sample_id: codenet_695a4ca2b2853d6e_variant_a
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
int sieve_like_stride_reduce(const int *x, int n, unsigned char *alive, int *prefix) {
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        alive[i] = 1;
        prefix[i] = 0;
    }

    for (int base = 0; base < n; ++base) {
        if (!alive[base]) {
            continue;
        }

        int ref = x[base];
        int step = (base % 4) + 1;

        for (int pos = base + step; pos < n; pos += step) {
            int delta = x[pos] - ref;
            if (delta <= 0) {
                alive[pos] = 0;
            } else if ((delta & 1) == 0) {
                prefix[pos] += delta / 2;
            } else {
                prefix[pos] += 1;
            }
        }
    }

    int acc = 0;
    for (int i = 0; i < n; ++i) {
        if (alive[i]) {
            acc += x[i];
        }
        acc += prefix[i];
        prefix[i] = acc;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_like_stride_reduce(const int *x, int n, unsigned char *alive, int *prefix)
{
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(alive + i), vone, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix + i), vzero, vl);
        i += (int)vl;
    }

    for (int base = 0; base < n; ++base) {
        if (!alive[base]) {
            continue;
        }

        int ref = x[base];
        int step = (base % 4) + 1;

        int pos = base + step;
        if (pos >= n) {
            continue;
        }

        if (step == 1) {
            for (; pos < n; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(n - pos));
                vint32m4_t vxv = __riscv_vle32_v_i32m4((const int32_t *)(x + pos), vl);
                vint32m4_t vdelta = __riscv_vsub_vx_i32m4(vxv, ref, vl);

                vbool8_t m_dead = __riscv_vmsle_vx_i32m4_b8(vdelta, 0, vl);
                vbool8_t m_pos = __riscv_vmsgt_vx_i32m4_b8(vdelta, 0, vl);

                vuint8m1_t valive = __riscv_vle8_v_u8m1((const uint8_t *)(alive + pos), vl);
                vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
                valive = __riscv_vmerge_vvm_u8m1(valive, vzero8, m_dead, vl);
                __riscv_vse8_v_u8m1((uint8_t *)(alive + pos), valive, vl);

                vint32m4_t vp = __riscv_vle32_v_i32m4((const int32_t *)(prefix + pos), vl);
                vint32m4_t vhalf = __riscv_vsra_vx_i32m4(vdelta, 1, vl);
                vint32m4_t vodd = __riscv_vand_vx_i32m4(vdelta, 1, vl);
                vbool8_t m_odd = __riscv_vmseq_vx_i32m4_b8(vodd, 1, vl);
                vint32m4_t vupdate = __riscv_vmerge_vxm_i32m4(vhalf, 1, m_odd, vl);
                vint32m4_t vp_add = __riscv_vadd_vv_i32m4(vp, vupdate, vl);
                vp = __riscv_vmerge_vvm_i32m4(vp, vp_add, m_pos, vl);
                __riscv_vse32_v_i32m4((int32_t *)(prefix + pos), vp, vl);

                pos += (int)vl;
            }
        } else {
            long x_stride = (long)step * (long)sizeof(int);
            long a_stride = (long)step;
            for (; pos < n; ) {
                size_t count = (size_t)((n - pos + step - 1) / step);
                size_t vl = __riscv_vsetvl_e32m4(count);

                vint32m4_t vxv = __riscv_vlse32_v_i32m4((const int32_t *)(x + pos), x_stride, vl);
                vint32m4_t vdelta = __riscv_vsub_vx_i32m4(vxv, ref, vl);

                vbool8_t m_dead = __riscv_vmsle_vx_i32m4_b8(vdelta, 0, vl);
                vbool8_t m_pos = __riscv_vmsgt_vx_i32m4_b8(vdelta, 0, vl);

                vuint8m1_t valive = __riscv_vlse8_v_u8m1((const uint8_t *)(alive + pos), a_stride, vl);
                vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
                valive = __riscv_vmerge_vvm_u8m1(valive, vzero8, m_dead, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(alive + pos), a_stride, valive, vl);

                vint32m4_t vp = __riscv_vlse32_v_i32m4((const int32_t *)(prefix + pos), x_stride, vl);
                vint32m4_t vhalf = __riscv_vsra_vx_i32m4(vdelta, 1, vl);
                vint32m4_t vodd = __riscv_vand_vx_i32m4(vdelta, 1, vl);
                vbool8_t m_odd = __riscv_vmseq_vx_i32m4_b8(vodd, 1, vl);
                vint32m4_t vupdate = __riscv_vmerge_vxm_i32m4(vhalf, 1, m_odd, vl);
                vint32m4_t vp_add = __riscv_vadd_vv_i32m4(vp, vupdate, vl);
                vp = __riscv_vmerge_vvm_i32m4(vp, vp_add, m_pos, vl);
                __riscv_vsse32_v_i32m4((int32_t *)(prefix + pos), x_stride, vp, vl);

                pos += (int)(vl * (size_t)step);
            }
        }
    }

    int acc = 0;
    for (int i = 0; i < n; ++i) {
        if (alive[i]) {
            acc += x[i];
        }
        acc += prefix[i];
        prefix[i] = acc;
    }

    return acc;
}
