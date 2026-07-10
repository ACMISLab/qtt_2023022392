/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6954
 * Dataset record id: teacher::codenet_8cf6381205d40372_variant_b::grounded_direct_v1
 * sample_id: codenet_8cf6381205d40372_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void matrix_masked_neighbor_mix(const float *src, float *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int idx = i * cols + j;
            if (i == 0 || j == 0 || i == rows - 1 || j == cols - 1) {
                dst[idx] = src[idx];
                continue;
            }

            float l[9];
            float r[9];
            int lcnt = 0;
            int rcnt = 0;

            int mask = (i * 73 + j * 29 + rows + cols) & 0x1FF;
            if (mask == 0 || mask == 0x1FF) {
                mask ^= 0x12D;
            }

            int bit = 0;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    float v = src[(i + di) * cols + (j + dj)];
                    if ((mask >> bit) & 1) {
                        l[lcnt++] = v;
                    } else {
                        r[rcnt++] = v;
                    }
                    ++bit;
                }
            }

            float lsum = 0.0f;
            float rsum = 0.0f;
            for (int k = 0; k < lcnt; ++k) {
                lsum += l[k];
            }
            for (int k = 0; k < rcnt; ++k) {
                rsum += r[k];
            }

            int flag = 1;
            for (int k = 1; k < lcnt; ++k) {
                if (l[k] < l[k - 1]) {
                    flag = 0;
                    break;
                }
            }

            float lavg = (lcnt > 0) ? (lsum / (float)lcnt) : src[idx];
            float ravg = (rcnt > 0) ? (rsum / (float)rcnt) : src[idx];
            dst[idx] = flag ? (0.65f * lavg + 0.35f * ravg)
                            : (0.65f * ravg + 0.35f * lavg);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_masked_neighbor_mix(const float *src, float *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    {
        int off = 0;
        int rem = cols;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + off, vl);
            __riscv_vse32_v_f32m1(dst + off, v, vl);
            off += (int)vl;
            rem -= (int)vl;
        }
    }

    if (rows > 1) {
        int base = (rows - 1) * cols;
        int off = 0;
        int rem = cols;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + base + off, vl);
            __riscv_vse32_v_f32m1(dst + base + off, v, vl);
            off += (int)vl;
            rem -= (int)vl;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        dst[i * cols] = src[i * cols];
        if (cols > 1) {
            dst[i * cols + (cols - 1)] = src[i * cols + (cols - 1)];
        }

        if (cols <= 2) {
            continue;
        }

        const float *top = src + (i - 1) * cols;
        const float *mid = src + i * cols;
        const float *bot = src + (i + 1) * cols;
        float *drow = dst + i * cols;

        const unsigned int base_mask = (unsigned int)(i * 73 + rows + cols);

        int j = 1;
        int rem = cols - 2;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

            vfloat32m1_t v_tl = __riscv_vle32_v_f32m1(top + (j - 1), vl);
            vfloat32m1_t v_tc = __riscv_vle32_v_f32m1(top + j, vl);
            vfloat32m1_t v_tr = __riscv_vle32_v_f32m1(top + (j + 1), vl);

            vfloat32m1_t v_ml = __riscv_vle32_v_f32m1(mid + (j - 1), vl);
            vfloat32m1_t v_mc = __riscv_vle32_v_f32m1(mid + j, vl);
            vfloat32m1_t v_mr = __riscv_vle32_v_f32m1(mid + (j + 1), vl);

            vfloat32m1_t v_bl = __riscv_vle32_v_f32m1(bot + (j - 1), vl);
            vfloat32m1_t v_bc = __riscv_vle32_v_f32m1(bot + j, vl);
            vfloat32m1_t v_br = __riscv_vle32_v_f32m1(bot + (j + 1), vl);

            vfloat32m1_t sum9 = __riscv_vfadd_vv_f32m1(v_tl, v_tc, vl);
            sum9 = __riscv_vfadd_vv_f32m1(sum9, v_tr, vl);
            sum9 = __riscv_vfadd_vv_f32m1(sum9, v_ml, vl);
            sum9 = __riscv_vfadd_vv_f32m1(sum9, v_mc, vl);
            sum9 = __riscv_vfadd_vv_f32m1(sum9, v_mr, vl);
            sum9 = __riscv_vfadd_vv_f32m1(sum9, v_bl, vl);
            sum9 = __riscv_vfadd_vv_f32m1(sum9, v_bc, vl);
            sum9 = __riscv_vfadd_vv_f32m1(sum9, v_br, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (unsigned int)j, vl);
            vuint32m1_t vmask = __riscv_vmul_vx_u32m1(vj, 29u, vl);
            vmask = __riscv_vadd_vx_u32m1(vmask, base_mask, vl);
            vmask = __riscv_vand_vx_u32m1(vmask, 0x1FFu, vl);

            vbool32_t mz = __riscv_vmseq_vx_u32m1_b32(vmask, 0u, vl);
            vbool32_t mf = __riscv_vmseq_vx_u32m1_b32(vmask, 0x1FFu, vl);
            vbool32_t mfix = __riscv_vmor_mm_b32(mz, mf, vl);
            vuint32m1_t vmask_x = __riscv_vxor_vx_u32m1(vmask, 0x12Du, vl);
            vmask = __riscv_vmerge_vvm_u32m1(vmask, vmask_x, mfix, vl);

            vfloat32m1_t zero_f = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vuint32m1_t lcnt = __riscv_vmv_v_x_u32m1(0u, vl);
            vfloat32m1_t lsum = zero_f;

            vbool32_t flag = __riscv_vmseq_vv_u32m1_b32(vid, vid, vl);
            vfloat32m1_t last = __riscv_vfmv_v_f_f32m1(-__builtin_inff(), vl);

#define STEP(bit, vv)                                                                 \
            do {                                                                       \
                vuint32m1_t b = __riscv_vsrl_vx_u32m1(vmask, (unsigned int)(bit), vl); \
                b = __riscv_vand_vx_u32m1(b, 1u, vl);                                  \
                lcnt = __riscv_vadd_vv_u32m1(lcnt, b, vl);                             \
                vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);                  \
                vfloat32m1_t add = __riscv_vmerge_vvm_f32m1(zero_f, (vv), mb, vl);     \
                lsum = __riscv_vfadd_vv_f32m1(lsum, add, vl);                          \
                vbool32_t cmp = __riscv_vmflt_vv_f32m1_b32((vv), last, vl);            \
                vbool32_t bad = __riscv_vmand_mm_b32(mb, __riscv_vmand_mm_b32(flag, cmp, vl), vl); \
                flag = __riscv_vmand_mm_b32(flag, __riscv_vmnot_m_b32(bad, vl), vl);   \
                vbool32_t upd = __riscv_vmand_mm_b32(mb, flag, vl);                    \
                last = __riscv_vmerge_vvm_f32m1(last, (vv), upd, vl);                  \
            } while (0)

            STEP(0, v_tl);
            STEP(1, v_tc);
            STEP(2, v_tr);
            STEP(3, v_ml);
            STEP(4, v_mc);
            STEP(5, v_mr);
            STEP(6, v_bl);
            STEP(7, v_bc);
            STEP(8, v_br);

#undef STEP

            vfloat32m1_t rsum = __riscv_vfsub_vv_f32m1(sum9, lsum, vl);

            vuint32m1_t v9 = __riscv_vmv_v_x_u32m1(9u, vl);
            vuint32m1_t rcnt = __riscv_vsub_vv_u32m1(v9, lcnt, vl);

            vbool32_t m_lzero = __riscv_vmseq_vx_u32m1_b32(lcnt, 0u, vl);
            vuint32m1_t lcnt_safe = __riscv_vmerge_vxm_u32m1(lcnt, 1u, m_lzero, vl);
            vfloat32m1_t lcnt_f = __riscv_vfcvt_f_xu_v_f32m1(lcnt_safe, vl);
            vfloat32m1_t lavg_calc = __riscv_vfdiv_vv_f32m1(lsum, lcnt_f, vl);
            vbool32_t m_lpos = __riscv_vmnot_m_b32(m_lzero, vl);
            vfloat32m1_t lavg = __riscv_vmerge_vvm_f32m1(v_mc, lavg_calc, m_lpos, vl);

            vbool32_t m_rzero = __riscv_vmseq_vx_u32m1_b32(rcnt, 0u, vl);
            vuint32m1_t rcnt_safe = __riscv_vmerge_vxm_u32m1(rcnt, 1u, m_rzero, vl);
            vfloat32m1_t rcnt_f = __riscv_vfcvt_f_xu_v_f32m1(rcnt_safe, vl);
            vfloat32m1_t ravg_calc = __riscv_vfdiv_vv_f32m1(rsum, rcnt_f, vl);
            vbool32_t m_rpos = __riscv_vmnot_m_b32(m_rzero, vl);
            vfloat32m1_t ravg = __riscv_vmerge_vvm_f32m1(v_mc, ravg_calc, m_rpos, vl);

            vfloat32m1_t sum_lr = __riscv_vfadd_vv_f32m1(lavg, ravg, vl);
            vfloat32m1_t base = __riscv_vfmul_vf_f32m1(sum_lr, 0.35f, vl);
            vfloat32m1_t sel = __riscv_vmerge_vvm_f32m1(ravg, lavg, flag, vl);
            vfloat32m1_t out = __riscv_vfadd_vv_f32m1(base,
                                                      __riscv_vfmul_vf_f32m1(sel, 0.30f, vl),
                                                      vl);

            __riscv_vse32_v_f32m1(drow + j, out, vl);

            j += (int)vl;
            rem -= (int)vl;
        }
    }
}
