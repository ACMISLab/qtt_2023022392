/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7198
 * Dataset record id: teacher::codenet_e01480c4a23c5081_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e01480c4a23c5081_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int simple_seed(int H, int (*restrict F)[6]) {
    int sum = 0;
    for (int i = 1; i <= H; ++i) {
        int x1 = F[i][1];
        int x2 = F[i][2];
        int x3 = F[i][3];
        int x4 = F[i][4];
        int x5 = F[i][5];

        int m1 = (x1 != 0 && x1 == x2 && x2 == x3);
        int m2 = (!m1 && x2 != 0 && x2 == x3 && x3 == x4);
        int m3 = (!m1 && !m2 && x3 != 0 && x3 == x4 && x4 == x5);

        int num = m1 ? x1 : (m2 ? x2 : (m3 ? x3 : 0));
        int len = 3;
        int id = m1 ? 1 : (m2 ? 2 : (m3 ? 3 : 0));

        x1 = m1 ? 0 : x1;
        x2 = (m1 || m2) ? 0 : x2;
        x3 = (m1 || m2 || m3) ? 0 : x3;
        x4 = (m2 || m3) ? 0 : x4;
        x5 = m3 ? 0 : x5;

        F[i][1] = x1;
        F[i][2] = x2;
        F[i][3] = x3;
        F[i][4] = x4;
        F[i][5] = x5;

        sum += (num != 0) ? len : 0;
        (void)id;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int H, int (*restrict F)[6]) {
    if (H <= 0) return 0;

    const ptrdiff_t row_stride = (ptrdiff_t)6 * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)H);

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (int i = 1; i <= H; i += (int)vlmax) {
        const size_t rem = (size_t)(H - i + 1);
        const vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

        int32_t *p1 = (int32_t *)&F[i][1];
        int32_t *p2 = (int32_t *)&F[i][2];
        int32_t *p3 = (int32_t *)&F[i][3];
        int32_t *p4 = (int32_t *)&F[i][4];
        int32_t *p5 = (int32_t *)&F[i][5];

        const vint32m1_t x1 = __riscv_vlse32_v_i32m1_m(active, (const int32_t *)p1, row_stride, vlmax);
        const vint32m1_t x2 = __riscv_vlse32_v_i32m1_m(active, (const int32_t *)p2, row_stride, vlmax);
        const vint32m1_t x3 = __riscv_vlse32_v_i32m1_m(active, (const int32_t *)p3, row_stride, vlmax);
        const vint32m1_t x4 = __riscv_vlse32_v_i32m1_m(active, (const int32_t *)p4, row_stride, vlmax);
        const vint32m1_t x5 = __riscv_vlse32_v_i32m1_m(active, (const int32_t *)p5, row_stride, vlmax);

        const vbool32_t nz1 = __riscv_vmsne_vx_i32m1_b32(x1, 0, vlmax);
        const vbool32_t nz2 = __riscv_vmsne_vx_i32m1_b32(x2, 0, vlmax);
        const vbool32_t nz3 = __riscv_vmsne_vx_i32m1_b32(x3, 0, vlmax);

        const vbool32_t eq12 = __riscv_vmseq_vv_i32m1_b32(x1, x2, vlmax);
        const vbool32_t eq23 = __riscv_vmseq_vv_i32m1_b32(x2, x3, vlmax);
        const vbool32_t eq34 = __riscv_vmseq_vv_i32m1_b32(x3, x4, vlmax);
        const vbool32_t eq45 = __riscv_vmseq_vv_i32m1_b32(x4, x5, vlmax);

        vbool32_t m1 = __riscv_vmand_mm_b32(nz1, eq12, vlmax);
        m1 = __riscv_vmand_mm_b32(m1, eq23, vlmax);
        m1 = __riscv_vmand_mm_b32(m1, active, vlmax);

        const vbool32_t nm1 = __riscv_vmnot_m_b32(m1, vlmax);
        vbool32_t m2 = __riscv_vmand_mm_b32(nm1, nz2, vlmax);
        m2 = __riscv_vmand_mm_b32(m2, eq23, vlmax);
        m2 = __riscv_vmand_mm_b32(m2, eq34, vlmax);
        m2 = __riscv_vmand_mm_b32(m2, active, vlmax);

        const vbool32_t nm2 = __riscv_vmnot_m_b32(m2, vlmax);
        vbool32_t m3 = __riscv_vmand_mm_b32(nm1, nm2, vlmax);
        m3 = __riscv_vmand_mm_b32(m3, nz3, vlmax);
        m3 = __riscv_vmand_mm_b32(m3, eq34, vlmax);
        m3 = __riscv_vmand_mm_b32(m3, eq45, vlmax);
        m3 = __riscv_vmand_mm_b32(m3, active, vlmax);

        const vbool32_t m12 = __riscv_vmor_mm_b32(m1, m2, vlmax);
        const vbool32_t m123 = __riscv_vmor_mm_b32(m12, m3, vlmax);
        const vbool32_t m23 = __riscv_vmor_mm_b32(m2, m3, vlmax);

        const vint32m1_t y1 = __riscv_vmerge_vxm_i32m1(x1, 0, m1, vlmax);
        const vint32m1_t y2 = __riscv_vmerge_vxm_i32m1(x2, 0, m12, vlmax);
        const vint32m1_t y3 = __riscv_vmerge_vxm_i32m1(x3, 0, m123, vlmax);
        const vint32m1_t y4 = __riscv_vmerge_vxm_i32m1(x4, 0, m23, vlmax);
        const vint32m1_t y5 = __riscv_vmerge_vxm_i32m1(x5, 0, m3, vlmax);

        __riscv_vsse32_v_i32m1_m(active, p1, row_stride, y1, vlmax);
        __riscv_vsse32_v_i32m1_m(active, p2, row_stride, y2, vlmax);
        __riscv_vsse32_v_i32m1_m(active, p3, row_stride, y3, vlmax);
        __riscv_vsse32_v_i32m1_m(active, p4, row_stride, y4, vlmax);
        __riscv_vsse32_v_i32m1_m(active, p5, row_stride, y5, vlmax);

        const vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 3, m123, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vlmax);
    }

    const vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
