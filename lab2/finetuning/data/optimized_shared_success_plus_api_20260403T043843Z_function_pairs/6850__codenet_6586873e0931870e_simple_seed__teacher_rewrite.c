/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6850
 * Dataset record id: teacher::codenet_6586873e0931870e_simple_seed::grounded_direct_v1
 * sample_id: codenet_6586873e0931870e_simple_seed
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
int calcHinc(int p, int n, const int *field, int rows, int cols) {
    int num = 0;
    for (int i = 0; i < rows; ++i) {
        int v = field[i * cols + n] != 0;
        num += (p & (1 << i)) ? (v ? -1 : 1) : (v ? 1 : -1);
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calcHinc(int p, int n, const int *field, int rows, int cols)
{
    if (rows <= 0) {
        return 0;
    }

    ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax64 = __riscv_vsetvlmax_e64m2();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);

    for (int i = 0; i < rows; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));

        const int32_t *base = (const int32_t *)(field + i * cols + n);
        vint32m1_t vfield = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vfield, 0, vl);
        vint32m1_t vv = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_nz, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vr = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vp = __riscv_vmv_v_x_u32m1((uint32_t)p, vl);
        vuint32m1_t vshr = __riscv_vsrl_vv_u32m1(vp, vr, vl);
        vuint32m1_t vb_u = __riscv_vand_vx_u32m1(vshr, 1u, vl);
        vbool32_t m_b = __riscv_vmsne_vx_u32m1_b32(vb_u, 0u, vl);
        vint32m1_t vb = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_b, vl);

        vint32m1_t vdiff = __riscv_vxor_vv_i32m1(vb, vv, vl);
        vint32m1_t v2 = __riscv_vsll_vx_i32m1(vdiff, 1, vl);
        vint32m1_t vcontrib = __riscv_vsub_vx_i32m1(v2, 1, vl);

        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, __riscv_vwadd_vx_i64m2(vcontrib, 0, vl), vl);
        i += (int)vl;
    }

    return (int)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_s_x_i64m1(0, vlmax64), vlmax64));
}
