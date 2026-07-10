/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4914
 * Dataset record id: teacher::codenet_c041890ef82e0ad7_simple_seed::grounded_direct_v1
 * sample_id: codenet_c041890ef82e0ad7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int simple_seed_score(const char *s, const char c[4], const int v[4]) {
    int ret = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (c[j] == s[i]) {
                int m = 1;
                if (i != 0 && s[i - 1] >= '2' && s[i - 1] <= '9') {
                    m = s[i - 1] - '0';
                }
                ret += v[j] * m;
            }
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score(const char *s, const char c[4], const int v[4])
{
    int n = 0;
    while (s[n] != '\0') ++n;

    if (n <= 0) {
        return 0;
    }

    const uint8_t *p = (const uint8_t *)s;
    size_t vlmax = __riscv_vsetvl_e8m1((size_t)n);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    size_t i = 0;
    uint8_t prev_scalar = 0;
    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)n - i);

        vuint8m1_t vch = __riscv_vle8_v_u8m1(p + i, vl);
        vuint8m1_t vprev = __riscv_vslide1up_vx_u8m1(vch, prev_scalar, vl);

        vuint8m1_t vpdig8 = __riscv_vsub_vx_u8m1(vprev, (uint8_t)'0', vl);
        vbool8_t m_ge2 = __riscv_vmsgeu_vx_u8m1_b8(vpdig8, (uint8_t)2, vl);
        vbool8_t m_le9 = __riscv_vmsleu_vx_u8m1_b8(vpdig8, (uint8_t)9, vl);
        vbool8_t m_digit = __riscv_vmand_mm_b8(m_ge2, m_le9, vl);

        vuint32m4_t vpdig32 = __riscv_vzext_vf4_u32m4(vpdig8, vl);
        vint32m4_t vdig = __riscv_vreinterpret_v_u32m4_i32m4(vpdig32);

        vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);
        vint32m4_t vmul = __riscv_vmerge_vvm_i32m4(vone, vdig, m_digit, vl);

        vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
        vint32m4_t vchunk = vzero;

        for (int j = 0; j < 4; ++j) {
            vbool8_t m_match = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)c[j], vl);
            vint32m4_t vprod = __riscv_vmul_vx_i32m4(vmul, (int32_t)v[j], vl);
            vint32m4_t vsel = __riscv_vmerge_vvm_i32m4(vzero, vprod, m_match, vl);
            vchunk = __riscv_vadd_vv_i32m4(vchunk, vsel, vl);
        }

        vacc = __riscv_vadd_vv_i32m4(vacc, vchunk, vl);

        prev_scalar = p[i + vl - 1];
        i += vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vinit, vlmax);
    int out[1];
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(out, vsum, vl1);
    return out[0];
}
