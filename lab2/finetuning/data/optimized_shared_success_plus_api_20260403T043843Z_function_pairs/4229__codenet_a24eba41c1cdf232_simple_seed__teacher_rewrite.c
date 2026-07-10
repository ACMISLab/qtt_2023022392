/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4229
 * Dataset record id: teacher::codenet_a24eba41c1cdf232_simple_seed::grounded_direct_v1
 * sample_id: codenet_a24eba41c1cdf232_simple_seed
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
int digit_histogram_span(const char *s, int n, int m[10]) {
    int min_d = 10;
    int max_d = -1;
    for (int i = 0; i < n; ++i) {
        int d = s[i] - '0';
        if ((unsigned)d < 10u) {
            m[d] = m[d] + 1;
            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
        }
    }
    if (max_d < 0) return 0;
    return max_d - min_d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_histogram_span(const char *s, int n, int m[10])
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e8mf4((size_t)n);

    vuint32m1_t c0 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t c1 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t c2 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t c3 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t c4 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t c5 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t c6 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t c7 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t c8 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t c9 = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8mf4((size_t)(n - i));
        vuint8mf4_t v = __riscv_vle8_v_u8mf4((const uint8_t *)(s + i), vl);
        vuint8mf4_t d = __riscv_vsub_vx_u8mf4(v, (uint8_t)'0', vl);

        vbool32_t m0 = __riscv_vmseq_vx_u8mf4_b32(d, 0, vl);
        vbool32_t m1 = __riscv_vmseq_vx_u8mf4_b32(d, 1, vl);
        vbool32_t m2 = __riscv_vmseq_vx_u8mf4_b32(d, 2, vl);
        vbool32_t m3 = __riscv_vmseq_vx_u8mf4_b32(d, 3, vl);
        vbool32_t m4 = __riscv_vmseq_vx_u8mf4_b32(d, 4, vl);
        vbool32_t m5 = __riscv_vmseq_vx_u8mf4_b32(d, 5, vl);
        vbool32_t m6 = __riscv_vmseq_vx_u8mf4_b32(d, 6, vl);
        vbool32_t m7 = __riscv_vmseq_vx_u8mf4_b32(d, 7, vl);
        vbool32_t m8 = __riscv_vmseq_vx_u8mf4_b32(d, 8, vl);
        vbool32_t m9 = __riscv_vmseq_vx_u8mf4_b32(d, 9, vl);

        vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vl);
        c0 = __riscv_vadd_vv_u32m1(c0, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m0, vl), vl);
        c1 = __riscv_vadd_vv_u32m1(c1, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m1, vl), vl);
        c2 = __riscv_vadd_vv_u32m1(c2, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m2, vl), vl);
        c3 = __riscv_vadd_vv_u32m1(c3, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m3, vl), vl);
        c4 = __riscv_vadd_vv_u32m1(c4, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m4, vl), vl);
        c5 = __riscv_vadd_vv_u32m1(c5, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m5, vl), vl);
        c6 = __riscv_vadd_vv_u32m1(c6, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m6, vl), vl);
        c7 = __riscv_vadd_vv_u32m1(c7, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m7, vl), vl);
        c8 = __riscv_vadd_vv_u32m1(c8, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m8, vl), vl);
        c9 = __riscv_vadd_vv_u32m1(c9, __riscv_vmerge_vxm_u32m1(vzero32, 1u, m9, vl), vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);

    uint32_t n0 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c0, vzero, vlmax));
    uint32_t n1 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c1, vzero, vlmax));
    uint32_t n2 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c2, vzero, vlmax));
    uint32_t n3 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c3, vzero, vlmax));
    uint32_t n4 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c4, vzero, vlmax));
    uint32_t n5 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c5, vzero, vlmax));
    uint32_t n6 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c6, vzero, vlmax));
    uint32_t n7 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c7, vzero, vlmax));
    uint32_t n8 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c8, vzero, vlmax));
    uint32_t n9 = __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c9, vzero, vlmax));

    uint32_t counts[10] = {n0, n1, n2, n3, n4, n5, n6, n7, n8, n9};
    int min_d = 10;
    int max_d = -1;

    for (int d = 0; d < 10; ++d) {
        if (counts[d] != 0) {
            if (d < min_d) {
                min_d = d;
            }
            if (d > max_d) {
                max_d = d;
            }
        }
        m[d] = m[d] + (int)counts[d];
    }

    if (max_d < 0) {
        return 0;
    }
    return max_d - min_d;
}
