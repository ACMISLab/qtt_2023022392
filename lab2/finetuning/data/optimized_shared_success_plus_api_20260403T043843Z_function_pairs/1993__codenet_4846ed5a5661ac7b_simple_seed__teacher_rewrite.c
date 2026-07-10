/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1993
 * Dataset record id: teacher::codenet_4846ed5a5661ac7b_simple_seed::grounded_direct_v1
 * sample_id: codenet_4846ed5a5661ac7b_simple_seed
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
int maxval(const char *restrict s, int n) {
    int ans = 0;
    for (int d = 9; d >= 0; --d) {
        for (int i = 0; i < n; ++i) {
            int digit = (int)(s[i] - '0');
            ans = (digit == d) ? (ans * 10 + digit) : ans;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maxval(const char *restrict s, int n)
{
    if (n <= 0) return 0;

    const uint8_t *p = (const uint8_t *)s;
    const size_t len = (size_t)n;
    const size_t vl = __riscv_vsetvl_e8m1(len);

    vuint16m2_t c0 = __riscv_vmv_v_x_u16m2(0, vl);
    vuint16m2_t c1 = __riscv_vmv_v_x_u16m2(0, vl);
    vuint16m2_t c2 = __riscv_vmv_v_x_u16m2(0, vl);
    vuint16m2_t c3 = __riscv_vmv_v_x_u16m2(0, vl);
    vuint16m2_t c4 = __riscv_vmv_v_x_u16m2(0, vl);
    vuint16m2_t c5 = __riscv_vmv_v_x_u16m2(0, vl);
    vuint16m2_t c6 = __riscv_vmv_v_x_u16m2(0, vl);
    vuint16m2_t c7 = __riscv_vmv_v_x_u16m2(0, vl);
    vuint16m2_t c8 = __riscv_vmv_v_x_u16m2(0, vl);
    vuint16m2_t c9 = __riscv_vmv_v_x_u16m2(0, vl);

    size_t i = 0;
    for (; i + vl <= len; i += vl) {
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);

        vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'0', vl);
        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'1', vl);
        vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'2', vl);
        vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'3', vl);
        vbool8_t m4 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'4', vl);
        vbool8_t m5 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'5', vl);
        vbool8_t m6 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'6', vl);
        vbool8_t m7 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'7', vl);
        vbool8_t m8 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'8', vl);
        vbool8_t m9 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'9', vl);

        c0 = __riscv_vadd_vx_u16m2_mu(m0, c0, c0, 1, vl);
        c1 = __riscv_vadd_vx_u16m2_mu(m1, c1, c1, 1, vl);
        c2 = __riscv_vadd_vx_u16m2_mu(m2, c2, c2, 1, vl);
        c3 = __riscv_vadd_vx_u16m2_mu(m3, c3, c3, 1, vl);
        c4 = __riscv_vadd_vx_u16m2_mu(m4, c4, c4, 1, vl);
        c5 = __riscv_vadd_vx_u16m2_mu(m5, c5, c5, 1, vl);
        c6 = __riscv_vadd_vx_u16m2_mu(m6, c6, c6, 1, vl);
        c7 = __riscv_vadd_vx_u16m2_mu(m7, c7, c7, 1, vl);
        c8 = __riscv_vadd_vx_u16m2_mu(m8, c8, c8, 1, vl);
        c9 = __riscv_vadd_vx_u16m2_mu(m9, c9, c9, 1, vl);
    }

    vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, 1);
    int counts[10];
    counts[0] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c0, z, vl));
    counts[1] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c1, z, vl));
    counts[2] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c2, z, vl));
    counts[3] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c3, z, vl));
    counts[4] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c4, z, vl));
    counts[5] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c5, z, vl));
    counts[6] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c6, z, vl));
    counts[7] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c7, z, vl));
    counts[8] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c8, z, vl));
    counts[9] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vwredsumu_vs_u16m2_u32m1(c9, z, vl));

    for (; i < len; ++i) {
        unsigned d = (unsigned)(p[i] - (uint8_t)'0');
        if (d < 10) counts[d] += 1;
    }

    int ans = 0;
    for (int d = 9; d >= 0; --d) {
        for (int k = 0; k < counts[d]; ++k) {
            ans = ans * 10 + d;
        }
    }
    return ans;
}
