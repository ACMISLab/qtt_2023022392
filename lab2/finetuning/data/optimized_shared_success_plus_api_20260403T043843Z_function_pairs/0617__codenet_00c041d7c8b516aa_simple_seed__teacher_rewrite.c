/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0617
 * Dataset record id: teacher::codenet_00c041d7c8b516aa_simple_seed::grounded_direct_v1
 * sample_id: codenet_00c041d7c8b516aa_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int has_matching_right_bracket(const char *s, int x, int e) {
    char rig = ']';
    int y = -1;
    int cnl = 1;
    int cnr = 0;
    for (int i = x + 1; i < e; ++i) {
        cnr += (s[i] == rig);
        cnl += (s[i] == s[x]);
        y = (y == -1 && cnr == cnl) ? i : y;
    }
    return y != -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_matching_right_bracket(const char *s, int x, int e)
{
    if (x + 1 >= e) return 0;

    const unsigned char rig = (unsigned char)']';
    const unsigned char open = (unsigned char)s[x];

    const unsigned char *p = (const unsigned char *)s + (x + 1);
    int n = e - (x + 1);

    int diff = 1;
    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - idx));
        vuint8m1_t vb = __riscv_vle8_v_u8m1(p + idx, vl);

        vbool8_t m_open = __riscv_vmseq_vx_u8m1_b8(vb, open, vl);
        vbool8_t m_rig = __riscv_vmseq_vx_u8m1_b8(vb, rig, vl);

        vint8m1_t vz8 = __riscv_vmv_v_x_i8m1(0, vl);
        vint8m1_t vone8 = __riscv_vmv_v_x_i8m1(1, vl);
        vint8m1_t vopen8 = __riscv_vmerge_vvm_i8m1(vz8, vone8, m_open, vl);
        vint8m1_t vrig8 = __riscv_vmerge_vvm_i8m1(vz8, vone8, m_rig, vl);
        vint8m1_t vdelta8 = __riscv_vsub_vv_i8m1(vopen8, vrig8, vl);

        vint16m2_t vdelta = __riscv_vsext_vf2_i16m2(vdelta8, vl);
        vint16m2_t vpref = vdelta;
        vint16m2_t vzeros = __riscv_vmv_v_x_i16m2(0, vl);

        for (size_t step = 1; step < vl; step <<= 1) {
            vint16m2_t vshift = __riscv_vslideup_vx_i16m2(vzeros, vpref, step, vl);
            vpref = __riscv_vadd_vv_i16m2(vpref, vshift, vl);
        }

        if (diff <= (int)vl && diff >= -(int)vl) {
            vbool8_t m_zero = __riscv_vmseq_vx_i16m2_b8(vpref, (int16_t)(-diff), vl);
            if (__riscv_vcpop_m_b8(m_zero, vl) != 0) {
                return 1;
            }
        }

        diff += (int)__riscv_vcpop_m_b8(m_open, vl) - (int)__riscv_vcpop_m_b8(m_rig, vl);
        idx += (int)vl;
    }

    return 0;
}
