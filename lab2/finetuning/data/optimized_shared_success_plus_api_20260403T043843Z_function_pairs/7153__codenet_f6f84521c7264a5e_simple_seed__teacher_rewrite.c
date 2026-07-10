/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7153
 * Dataset record id: teacher::codenet_f6f84521c7264a5e_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6f84521c7264a5e_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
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
void simple_fraction_apply(const char *ch_arr, const char *digit_arr, const unsigned char *sign_arr, const double *in, double *out, int n) {
    for (int i = 0; i < n; ++i) {
        double x = in[i];
        char ch = ch_arr[i];
        char d = digit_arr[i];
        int is_dot = (ch == '.');
        int is_dig = (d >= '0' && d <= '9');
        x += (double)(is_dot & is_dig) * 0.1 * (double)(d - '0');
        if (sign_arr[i]) x = -x;
        out[i] = x;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_fraction_apply(const char *ch_arr, const char *digit_arr, const unsigned char *sign_arr, const double *in, double *out, int n)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(in + i, vl);

        vuint8mf8_t vch = __riscv_vle8_v_u8mf8((const uint8_t *)(ch_arr + i), vl);
        vuint8mf8_t vd = __riscv_vle8_v_u8mf8((const uint8_t *)(digit_arr + i), vl);
        vuint8mf8_t vs = __riscv_vle8_v_u8mf8((const uint8_t *)(sign_arr + i), vl);

        vbool64_t m_dot = __riscv_vmseq_vx_u8mf8_b64(vch, (uint8_t)'.', vl);
        vbool64_t m_ge0 = __riscv_vmsgeu_vx_u8mf8_b64(vd, (uint8_t)'0', vl);
        vbool64_t m_le9 = __riscv_vmsleu_vx_u8mf8_b64(vd, (uint8_t)'9', vl);
        vbool64_t m_dig = __riscv_vmand_mm_b64(m_ge0, m_le9, vl);
        vbool64_t m_add = __riscv_vmand_mm_b64(m_dot, m_dig, vl);

        vuint8mf8_t vdig8 = __riscv_vsub_vx_u8mf8(vd, (uint8_t)'0', vl);
        vuint16mf4_t vdig16 = __riscv_vzext_vf2_u16mf4(vdig8, vl);
        vuint32mf2_t vdig32 = __riscv_vzext_vf2_u32mf2(vdig16, vl);
        vuint64m1_t vdig64 = __riscv_vzext_vf2_u64m1(vdig32, vl);

        vfloat64m1_t vdigf = __riscv_vfcvt_f_xu_v_f64m1(vdig64, vl);
        vfloat64m1_t vinc = __riscv_vfmul_vf_f64m1(vdigf, 0.1, vl);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vinc = __riscv_vmerge_vvm_f64m1(vzero, vinc, m_add, vl);
        vx = __riscv_vfadd_vv_f64m1(vx, vinc, vl);

        vbool64_t m_sign = __riscv_vmsne_vx_u8mf8_b64(vs, 0, vl);
        vfloat64m1_t vxneg = __riscv_vfneg_v_f64m1(vx, vl);
        vx = __riscv_vmerge_vvm_f64m1(vx, vxneg, m_sign, vl);

        __riscv_vse64_v_f64m1(out + i, vx, vl);

        i += (int)vl;
    }
}
