/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6979
 * Dataset record id: teacher::codenet_9c3ccce95caa9bb6_variant_a::grounded_direct_v1
 * sample_id: codenet_9c3ccce95caa9bb6_variant_a
 * split: val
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
int fold_lowercase_stride(char *data, int length, int stride, int *score)
{
    if (data == 0 || score == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int changed = 0;
    int acc = 0;

    for (int i = 0; i < length; i += stride) {
        unsigned char c = (unsigned char)data[i];
        if (c >= 'A' && c <= 'Z') {
            c = (unsigned char)(c + ('a' - 'A'));
            data[i] = (char)c;
            changed++;
        }

        if (c >= 'a' && c <= 'z') {
            acc += (int)(c - 'a' + 1);
        } else if (c >= '0' && c <= '9') {
            acc += 5;
        } else {
            acc -= 1;
        }
    }

    *score = acc;
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fold_lowercase_stride(char *data, int length, int stride, int *score)
{
    if (data == 0 || score == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int count = ((length - 1) / stride) + 1;

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    vint32m4_t accv = __riscv_vmv_v_x_i32m4(0, vlmax);
    vuint32m4_t chgv = __riscv_vmv_v_x_u32m4(0, vlmax);

    int k = 0;
    while (k < count) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(count - k));

        uint8_t *base = (uint8_t *)data + (size_t)k * (size_t)stride;
        vuint8m1_t vc = __riscv_vlse8_v_u8m1((const uint8_t *)base, (ptrdiff_t)stride, vl);

        vbool8_t is_upper = __riscv_vmsleu_vx_u8m1_b8(__riscv_vsub_vx_u8m1(vc, (uint8_t)'A', vl),
                                                      (uint8_t)('Z' - 'A'), vl);
        vuint8m1_t vcl = __riscv_vadd_vx_u8m1_m(is_upper, vc, (uint8_t)('a' - 'A'), vl);
        __riscv_vsse8_v_u8m1(base, (ptrdiff_t)stride, vcl, vl);

        vbool8_t is_lower = __riscv_vmsleu_vx_u8m1_b8(__riscv_vsub_vx_u8m1(vcl, (uint8_t)'a', vl),
                                                      (uint8_t)('z' - 'a'), vl);
        vbool8_t is_digit = __riscv_vmsleu_vx_u8m1_b8(__riscv_vsub_vx_u8m1(vcl, (uint8_t)'0', vl), (uint8_t)9, vl);

        chgv = __riscv_vadd_vx_u32m4_m(is_upper, chgv, 1u, vl);

        vuint16m2_t vcl16 = __riscv_vwcvtu_x_x_v_u16m2(vcl, vl);
        vuint32m4_t vcl32 = __riscv_vwcvtu_x_x_v_u32m4(vcl16, vl);
        vint32m4_t vcl_i32 = __riscv_vreinterpret_v_u32m4_i32m4(vcl32);
        vint32m4_t lower_score = __riscv_vsub_vx_i32m4(vcl_i32, (int32_t)('a' - 1), vl);

        vint32m4_t contrib = __riscv_vmv_v_x_i32m4(-1, vl);
        contrib = __riscv_vmerge_vvm_i32m4(contrib, __riscv_vmv_v_x_i32m4(5, vl), is_digit, vl);
        contrib = __riscv_vmerge_vvm_i32m4(contrib, lower_score, is_lower, vl);

        accv = __riscv_vadd_vv_i32m4(accv, contrib, vl);
        k += (int)vl;
    }

    vint32m1_t acc_red = __riscv_vredsum_vs_i32m4_i32m1(accv, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    int acc = (int)__riscv_vmv_x_s_i32m1_i32(acc_red);

    vuint32m1_t chg_red = __riscv_vredsum_vs_u32m4_u32m1(chgv, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    int changed = (int)__riscv_vmv_x_s_u32m1_u32(chg_red);

    *score = acc;
    return changed;
}
