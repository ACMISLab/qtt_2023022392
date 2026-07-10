/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4166
 * Dataset record id: teacher::codenet_a014b9e7f109a143_simple_seed::grounded_direct_v1
 * sample_id: codenet_a014b9e7f109a143_simple_seed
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
int update_distance_accumulate_reset(int *d, const int *src_idx, const int *dst_idx, int n) {
    int ans = 0;
    int i = 0;
    while (i < n) {
        int v = d[src_idx[i]] + 1;
        d[dst_idx[i]] = v;
        ans += v;
        d[dst_idx[i]] = 0;
        ++i;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_distance_accumulate_reset(int *d, const int *src_idx, const int *dst_idx, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vsrc = __riscv_vle32_v_u32m1((const uint32_t *)(src_idx + i), vl);
        vuint32m1_t vdst = __riscv_vle32_v_u32m1((const uint32_t *)(dst_idx + i), vl);

        vuint32m1_t vsrc_off = __riscv_vsll_vx_u32m1(vsrc, 2, vl);
        vint32m1_t vval = __riscv_vluxei32_v_i32m1((const int32_t *)d, vsrc_off, vl);

        vbool32_t mdep = __riscv_vmclr_m_b32(vl);
        vuint32m1_t vfill = __riscv_vmv_v_x_u32m1(0xffffffffu, vl);
        for (size_t off = 1; off < vl; ++off) {
            vuint32m1_t vdst_shift = __riscv_vslideup_vx_u32m1(vfill, vdst, off, vl);
            vbool32_t meq = __riscv_vmseq_vv_u32m1_b32(vsrc, vdst_shift, vl);
            mdep = __riscv_vmor_mm_b32(mdep, meq, vl);
        }

        vval = __riscv_vmerge_vvm_i32m1(vval, __riscv_vmv_v_x_i32m1(0, vl), mdep, vl);
        vint32m1_t v1 = __riscv_vadd_vx_i32m1(vval, 1, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v1, vl);

        vuint32m1_t vdst_off = __riscv_vsll_vx_u32m1(vdst, 2, vl);
        __riscv_vsuxei32_v_i32m1((int32_t *)d, vdst_off, __riscv_vmv_v_x_i32m1(0, vl), vl);

        i += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
