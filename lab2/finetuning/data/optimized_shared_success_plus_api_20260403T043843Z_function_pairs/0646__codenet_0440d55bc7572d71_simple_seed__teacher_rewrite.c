/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0646
 * Dataset record id: teacher::codenet_0440d55bc7572d71_simple_seed::grounded_direct_v1
 * sample_id: codenet_0440d55bc7572d71_simple_seed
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
int solve(const char *s, int n, int *delta) {
    int total = 0;
    for (int i = 0; i < n; ++i) {
        char c = s[i];
        int v = (c == '[') + (c == '(') - (c == ']') - (c == ')');
        delta[i] = v;
        total += v;
    }
    return total == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const char *s, int n, int *delta) {
    if (n <= 0) return 1;

    int total = 0;
    int i = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        size_t vl = vlmax;

        vuint8mf4_t vc = __riscv_vle8_v_u8mf4((const uint8_t *)(s + i), vl);
        vbool32_t m_open_sq = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'[', vl);
        vbool32_t m_open_par = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'(', vl);
        vbool32_t m_close_sq = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)']', vl);
        vbool32_t m_close_par = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)')', vl);

        vint32m1_t v = __riscv_vmerge_vxm_i32m1(vzeros, 1, m_open_sq, vl);
        v = __riscv_vadd_vv_i32m1(v, __riscv_vmerge_vxm_i32m1(vzeros, 1, m_open_par, vl), vl);
        v = __riscv_vsub_vv_i32m1(v, __riscv_vmerge_vxm_i32m1(vzeros, 1, m_close_sq, vl), vl);
        v = __riscv_vsub_vv_i32m1(v, __riscv_vmerge_vxm_i32m1(vzeros, 1, m_close_par, vl), vl);

        __riscv_vse32_v_i32m1((int32_t *)(delta + i), v, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    for (; i < n; ++i) {
        char c = s[i];
        int v = (c == '[') + (c == '(') - (c == ']') - (c == ')');
        delta[i] = v;
        total += v;
    }

    int32_t partial = 0;
    if (vlmax > 0) {
        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
        __riscv_vse32_v_i32m1(&partial, red, (size_t)1);
    }

    total += (int)partial;
    return total == 0;
}
