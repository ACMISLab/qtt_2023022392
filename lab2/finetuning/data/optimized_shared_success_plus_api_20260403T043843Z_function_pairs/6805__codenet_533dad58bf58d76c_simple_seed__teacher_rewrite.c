/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6805
 * Dataset record id: teacher::codenet_533dad58bf58d76c_simple_seed::grounded_direct_v1
 * sample_id: codenet_533dad58bf58d76c_simple_seed
 * split: val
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
int solve(const char *s, int n) {
    int bal_round = 0;
    int bal_square = 0;
    int ok = 1;
    for (int i = 0; i < n; ++i) {
        char c = s[i];
        bal_round += (c == '(') - (c == ')');
        bal_square += (c == '[') - (c == ']');
        ok &= (bal_round >= 0);
        ok &= (bal_square >= 0);
    }
    ok &= (bal_round == 0);
    ok &= (bal_square == 0);
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const char *s, int n)
{
    if (n <= 0) return 1;

    const uint8_t *p = (const uint8_t *)(const void *)s;
    size_t nn = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e8m1(nn);

    int32_t bal_round = 0;
    int32_t bal_square = 0;

    int have_min = 0;
    vint32m4_t vmin_combined = __riscv_vmv_v_x_i32m4(0, vlmax);

    size_t i = 0;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e8m1(nn - i);
        vuint8m1_t vc = __riscv_vle8_v_u8m1(p + i, vl);

        vbool8_t m_lp = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'(', vl);
        vbool8_t m_rp = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)')', vl);
        vbool8_t m_lb = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'[', vl);
        vbool8_t m_rb = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)']', vl);

        vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);

        vint32m4_t vdr = __riscv_vmerge_vxm_i32m4(vzero, 1, m_lp, vl);
        vdr = __riscv_vmerge_vxm_i32m4(vdr, -1, m_rp, vl);

        vint32m4_t vds = __riscv_vmerge_vxm_i32m4(vzero, 1, m_lb, vl);
        vds = __riscv_vmerge_vxm_i32m4(vds, -1, m_rb, vl);

        vint32m4_t vr = vdr;
        for (size_t step = 1; step < vl; step <<= 1) {
            vint32m4_t vsh = __riscv_vslideup_vx_i32m4(vzero, vr, step, vl);
            vr = __riscv_vadd_vv_i32m4(vr, vsh, vl);
        }
        vr = __riscv_vadd_vx_i32m4(vr, bal_round, vl);

        vint32m4_t vs = vds;
        for (size_t step = 1; step < vl; step <<= 1) {
            vint32m4_t vsh = __riscv_vslideup_vx_i32m4(vzero, vs, step, vl);
            vs = __riscv_vadd_vv_i32m4(vs, vsh, vl);
        }
        vs = __riscv_vadd_vx_i32m4(vs, bal_square, vl);

        vint32m4_t vchunk_min = __riscv_vmin_vv_i32m4(vr, vs, vl);
        if (!have_min) {
            vmin_combined = vchunk_min;
            have_min = 1;
        } else {
            vmin_combined = __riscv_vmin_vv_i32m4(vmin_combined, vchunk_min, vl);
        }

        vint32m4_t vrlast = __riscv_vslidedown_vx_i32m4(vr, vl - 1, vl);
        vint32m4_t vslast = __riscv_vslidedown_vx_i32m4(vs, vl - 1, vl);
        bal_round = __riscv_vmv_x_s_i32m4_i32(vrlast);
        bal_square = __riscv_vmv_x_s_i32m4_i32(vslast);

        i += vl;
    }

    vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(INT32_MAX, 1);
    vint32m1_t vmin_red = __riscv_vredmin_vs_i32m4_i32m1(vmin_combined, vmin_init, vlmax);
    int32_t min_bal = __riscv_vmv_x_s_i32m1_i32(vmin_red);

    int ok = (min_bal >= 0);
    ok &= (bal_round == 0);
    ok &= (bal_square == 0);
    return ok;
}
