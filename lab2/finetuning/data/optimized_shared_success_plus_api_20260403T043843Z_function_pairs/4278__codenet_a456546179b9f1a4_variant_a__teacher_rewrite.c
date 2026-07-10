/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4278
 * Dataset record id: teacher::codenet_a456546179b9f1a4_variant_a::grounded_direct_v1
 * sample_id: codenet_a456546179b9f1a4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int propagate_strided_scores(const int *is_anchor, const int *src, int *dst, int n)
{
    int total_delta = 0;

    for (int i = 1; i < n; ++i) {
        if (is_anchor[i] == 0) {
            continue;
        }

        int step = i;
        for (int j = i + step; j < n; j += step) {
            int *cell = dst + j;
            int delta = src[j] - src[i];

            if (delta > 0) {
                *cell += delta;
                total_delta += delta;
            } else if (*cell > 0 && ((((j - i) / step) & 1) == 0)) {
                *cell -= 1;
                total_delta -= 1;
            }
        }
    }

    return total_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_strided_scores(const int *is_anchor, const int *src, int *dst, int n)
{
    int total_delta = 0;

    for (int i = 1; i < n; ++i) {
        if (is_anchor[i] == 0) {
            continue;
        }

        int step = i;
        int j0 = i + step;
        if (j0 >= n) {
            continue;
        }

        int src_i = src[i];
        int count = ((n - 1) - j0) / step + 1;
        ptrdiff_t stride_bytes = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc_delta = vzero;

        const int32_t *src_ptr = (const int32_t *)(src + j0);
        int32_t *dst_ptr = (int32_t *)(dst + j0);
        for (int t = 0; t < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));

            vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src_ptr, stride_bytes, vl);
            vint32m1_t vdst = __riscv_vlse32_v_i32m1(dst_ptr, stride_bytes, vl);
            vint32m1_t vdelta = __riscv_vadd_vx_i32m1(vsrc, -src_i, vl);

            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdelta, 0, vl);
            vbool32_t m_nonpos = __riscv_vmsle_vx_i32m1_b32(vdelta, 0, vl);
            vbool32_t m_cellpos = __riscv_vmsgt_vx_i32m1_b32(vdst, 0, vl);

            vuint32m1_t vt = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vl);
            vt = __riscv_vand_vx_u32m1(vt, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vt, 0, vl);

            vbool32_t m_dec = __riscv_vmand_mm_b32(m_nonpos, m_cellpos, vl);
            m_dec = __riscv_vmand_mm_b32(m_dec, m_odd, vl);

            vint32m1_t vdst_add = __riscv_vadd_vv_i32m1(vdst, vdelta, vl);
            vint32m1_t vdst_new = __riscv_vmerge_vvm_i32m1(vdst, vdst_add, m_pos, vl);

            vint32m1_t vdst_dec = __riscv_vadd_vx_i32m1(vdst, -1, vl);
            vdst_new = __riscv_vmerge_vvm_i32m1(vdst_new, vdst_dec, m_dec, vl);
            __riscv_vsse32_v_i32m1(dst_ptr, stride_bytes, vdst_new, vl);

            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, vdelta, m_pos, vl);
            vcontrib = __riscv_vmerge_vxm_i32m1(vcontrib, -1, m_dec, vl);
            vacc_delta = __riscv_vadd_vv_i32m1(vacc_delta, vcontrib, vl);

            t += (int)vl;
            src_ptr += (ptrdiff_t)vl * (ptrdiff_t)step;
            dst_ptr += (ptrdiff_t)vl * (ptrdiff_t)step;
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc_delta, vzero, vlmax);
        total_delta += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return total_delta;
}
