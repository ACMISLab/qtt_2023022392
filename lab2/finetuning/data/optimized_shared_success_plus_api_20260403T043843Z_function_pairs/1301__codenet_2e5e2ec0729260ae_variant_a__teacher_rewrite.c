/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1301
 * Dataset record id: teacher::codenet_2e5e2ec0729260ae_variant_a::grounded_direct_v1
 * sample_id: codenet_2e5e2ec0729260ae_variant_a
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
int lowercase_stride_reduce(char *buf, int len, int stride, int threshold) {
    int acc = 0;
    if (!buf || len <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < len; i += stride) {
        unsigned char c = (unsigned char)buf[i];
        if (c >= 'A' && c <= 'Z') {
            c = (unsigned char)(c + ('a' - 'A'));
        }
        buf[i] = (char)c;

        if ((int)c >= threshold) {
            acc += (int)c;
        } else {
            acc -= (int)c;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lowercase_stride_reduce(char *buf, int len, int stride, int threshold)
{
    if (!buf || len <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride;
    const size_t count = (size_t)(((len - 1) / stride) + 1);

    const size_t vlmax = __riscv_vsetvl_e32m4(count);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    size_t i = 0;
    while (i < count) {
        const size_t vl = __riscv_vsetvl_e32m4(count - i);
        uint8_t *base = (uint8_t *)buf + (ptrdiff_t)i * byte_stride;

        vuint8m1_t vc = __riscv_vlse8_v_u8m1(base, byte_stride, vl);

        const vbool8_t ge_a = __riscv_vmsgeu_vx_u8m1_b8(vc, (uint8_t)'A', vl);
        const vbool8_t le_z = __riscv_vmsleu_vx_u8m1_b8(vc, (uint8_t)'Z', vl);
        const vbool8_t is_upper = __riscv_vmand_mm_b8(ge_a, le_z, vl);

        const vuint8m1_t vc_plus = __riscv_vadd_vx_u8m1(vc, (uint8_t)('a' - 'A'), vl);
        const vuint8m1_t vc_lower = __riscv_vmerge_vvm_u8m1(vc, vc_plus, is_upper, vl);

        __riscv_vsse8_v_u8m1(base, byte_stride, vc_lower, vl);

        const vuint32m4_t c32u = __riscv_vzext_vf4_u32m4(vc_lower, vl);
        const vint32m4_t c32 = __riscv_vreinterpret_v_u32m4_i32m4(c32u);

        const vbool8_t lt_thr = __riscv_vmslt_vx_i32m4_b8(c32, (int32_t)threshold, vl);
        const vbool8_t ge_thr = __riscv_vmnot_m_b8(lt_thr, vl);

        const vint32m4_t neg = __riscv_vneg_v_i32m4(c32, vl);
        const vint32m4_t contrib = __riscv_vmerge_vvm_i32m4(neg, c32, ge_thr, vl);
        vacc = __riscv_vadd_vv_i32m4(vacc, contrib, vl);

        i += vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
