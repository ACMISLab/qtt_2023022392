/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5220
 * Dataset record id: teacher::codenet_ceb9f5cf378d6fe9_simple_seed::grounded_direct_v1
 * sample_id: codenet_ceb9f5cf378d6fe9_simple_seed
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
int simple_seed_score(const char *s, int n, const char c[4], const int v[4]) {
    int ret = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (c[j] == s[i]) {
                int m = 1;
                if (i > 0 && s[i - 1] >= '2' && s[i - 1] <= '9') {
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
int simple_seed_score(const char *s, int n, const char c[4], const int v[4])
{
    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int8_t *sp = (const int8_t *)s + i;
        vint8mf4_t vs = __riscv_vle8_v_i8mf4(sp, vl);

        int8_t prev_s = (i > 0) ? ((const int8_t *)s)[i - 1] : 0;
        vint8mf4_t vprev = __riscv_vslide1up_vx_i8mf4(vs, prev_s, vl);

        vbool32_t m_ge2 = __riscv_vmsge_vx_i8mf4_b32(vprev, (int8_t)'2', vl);
        vbool32_t m_le9 = __riscv_vmsle_vx_i8mf4_b32(vprev, (int8_t)'9', vl);
        vbool32_t m_digit = __riscv_vmand_mm_b32(m_ge2, m_le9, vl);

        vint8mf4_t vdigit8 = __riscv_vsub_vx_i8mf4(vprev, (int8_t)'0', vl);
        vint32m1_t vdigit = __riscv_vsext_vf4_i32m1(vdigit8, vl);

        vint32m1_t vm = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vdigit, 1, vl);
        vm = __riscv_vadd_vv_i32m1_m(m_digit, vm, vdelta, vl);

        vint32m1_t vval = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t m0 = __riscv_vmseq_vx_i8mf4_b32(vs, (int8_t)c[0], vl);
        vval = __riscv_vadd_vx_i32m1_m(m0, vval, v[0], vl);
        vbool32_t m1 = __riscv_vmseq_vx_i8mf4_b32(vs, (int8_t)c[1], vl);
        vval = __riscv_vadd_vx_i32m1_m(m1, vval, v[1], vl);
        vbool32_t m2 = __riscv_vmseq_vx_i8mf4_b32(vs, (int8_t)c[2], vl);
        vval = __riscv_vadd_vx_i32m1_m(m2, vval, v[2], vl);
        vbool32_t m3 = __riscv_vmseq_vx_i8mf4_b32(vs, (int8_t)c[3], vl);
        vval = __riscv_vadd_vx_i32m1_m(m3, vval, v[3], vl);

        vint32m1_t vcontrib = __riscv_vmul_vv_i32m1(vval, vm, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        i += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlr);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlr);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
