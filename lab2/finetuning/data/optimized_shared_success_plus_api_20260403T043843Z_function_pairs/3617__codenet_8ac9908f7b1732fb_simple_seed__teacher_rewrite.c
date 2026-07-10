/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3617
 * Dataset record id: teacher::codenet_8ac9908f7b1732fb_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ac9908f7b1732fb_simple_seed
 * split: train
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
int simple_seed(int h, const int (*restrict a)[6], int (*restrict flag)[6]) {
    int t = 0;
    for (int i = 0; i < h; ++i) {
        int count = 0;
        int fig = 0;
        int active = 1;
        for (int j = 0; j < 5; ++j) {
            int eq = active && (a[i][j] == a[i][j + 1]);
            int reset = active && !eq && (fig == 0);
            int stop = active && !eq && (fig != 0);

            count = eq ? (count + 1) : (reset ? 0 : count);

            if (eq && count == 2) {
                fig = a[i][j];
                flag[i][j - 1] = 1;
                flag[i][j] = 1;
                flag[i][j + 1] = 1;
            } else if (eq && count > 2) {
                flag[i][j + 1] = 1;
            }

            active = stop ? 0 : active;
        }
        if (count >= 2) {
            t += (count + 1) * fig;
        }
    }
    return t;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int h, const int (*restrict a)[6], int (*restrict flag)[6])
{
    if (h <= 0) {
        return 0;
    }

    const ptrdiff_t row_stride_bytes = (ptrdiff_t)6 * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)h);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int base = 0; base < h; base += (int)vlmax) {
        unsigned int remaining = (unsigned int)(h - base);
        unsigned int lane_count = remaining < (unsigned int)vlmax ? remaining : (unsigned int)vlmax;
        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, lane_count, vlmax);

        vbool32_t mactive = mvalid;
        vint32m1_t vcount = vzero;
        vint32m1_t vfig = vzero;

        for (int j = 0; j < 5; ++j) {
            const int32_t *pcur = (const int32_t *)&a[base][j];
            const int32_t *pnext = (const int32_t *)&a[base][j + 1];
            vint32m1_t vcur = __riscv_vlse32_v_i32m1_m(mvalid, pcur, row_stride_bytes, vlmax);
            vint32m1_t vnext = __riscv_vlse32_v_i32m1_m(mvalid, pnext, row_stride_bytes, vlmax);

            vbool32_t meq_raw = __riscv_vmseq_vv_i32m1_b32(vcur, vnext, vlmax);
            vbool32_t meq = __riscv_vmand_mm_b32(mactive, meq_raw, vlmax);

            vbool32_t mnoteq_raw = __riscv_vmnot_m_b32(meq_raw, vlmax);
            vbool32_t mnoteq = __riscv_vmand_mm_b32(mactive, mnoteq_raw, vlmax);

            vbool32_t mfig0 = __riscv_vmseq_vx_i32m1_b32(vfig, 0, vlmax);
            vbool32_t mreset = __riscv_vmand_mm_b32(mnoteq, mfig0, vlmax);
            vbool32_t mstop = __riscv_vmand_mm_b32(mnoteq, __riscv_vmnot_m_b32(mfig0, vlmax), vlmax);

            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vlmax);
            vcount = __riscv_vmerge_vvm_i32m1(vcount, vzero, mreset, vlmax);

            vbool32_t mcount2 = __riscv_vmand_mm_b32(meq, __riscv_vmseq_vx_i32m1_b32(vcount, 2, vlmax), vlmax);
            vfig = __riscv_vmerge_vvm_i32m1(vfig, vcur, mcount2, vlmax);

            if (j >= 1) {
                int32_t *f0 = (int32_t *)&flag[base][j - 1];
                int32_t *f1 = (int32_t *)&flag[base][j];
                int32_t *f2 = (int32_t *)&flag[base][j + 1];
                __riscv_vsse32_v_i32m1_m(mcount2, f0, row_stride_bytes, vone, vlmax);
                __riscv_vsse32_v_i32m1_m(mcount2, f1, row_stride_bytes, vone, vlmax);
                __riscv_vsse32_v_i32m1_m(mcount2, f2, row_stride_bytes, vone, vlmax);
            }

            vbool32_t mcountgt2 = __riscv_vmand_mm_b32(meq, __riscv_vmsgt_vx_i32m1_b32(vcount, 2, vlmax), vlmax);
            int32_t *f3 = (int32_t *)&flag[base][j + 1];
            __riscv_vsse32_v_i32m1_m(mcountgt2, f3, row_stride_bytes, vone, vlmax);

            mactive = __riscv_vmand_mm_b32(mactive, __riscv_vmnot_m_b32(mstop, vlmax), vlmax);
        }

        vbool32_t mcountge2 = __riscv_vmsge_vx_i32m1_b32(vcount, 2, vlmax);
        vbool32_t mcontrib = __riscv_vmand_mm_b32(mvalid, mcountge2, vlmax);
        vint32m1_t vcountp1 = __riscv_vadd_vx_i32m1(vcount, 1, vlmax);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vcountp1, vfig, vlmax);
        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vprod, mcontrib, vlmax);
        vt_acc = __riscv_vadd_vv_i32m1(vt_acc, vadd, vlmax);
    }

    vint32m1_t vsum0 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vt_sum = __riscv_vredsum_vs_i32m1_i32m1(vt_acc, vsum0, vlmax);
    int32_t t32 = 0;
    __riscv_vse32_v_i32m1(&t32, vt_sum, 1);
    return (int)t32;
}
