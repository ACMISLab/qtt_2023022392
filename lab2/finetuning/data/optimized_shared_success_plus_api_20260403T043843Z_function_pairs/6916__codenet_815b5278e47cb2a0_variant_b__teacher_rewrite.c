/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6916
 * Dataset record id: teacher::codenet_815b5278e47cb2a0_variant_b::grounded_direct_v1
 * sample_id: codenet_815b5278e47cb2a0_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int compute_block_product_scores(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, long *scores) {
    if (rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_idx = 0;
    int r = 0;
    while (r + block_h <= rows) {
        int c = 0;
        while (c + block_w <= cols) {
            long ans = 1;
            int i = 0;
            while (i < block_h) {
                int j = 0;
                while (j < block_w) {
                    int v = matrix[(r + i) * stride + (c + j)];
                    int term = v >= 0 ? (v % 13 + 1) : ((-v) % 13 + 1);
                    ans = (ans * term) % 1000000007L;
                    j++;
                }
                i++;
            }
            scores[out_idx++] = ans;
            c += block_w;
        }
        r += block_h;
    }

    return out_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_product_scores(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, long *scores)
{
    const long MOD = 1000000007L;

    if (rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    int out_idx = 0;
    for (int r = 0; r + block_h <= rows; r += block_h) {
        for (int c = 0; c + block_w <= cols; c += block_w) {
            vint64m2_t vprod = __riscv_vmv_v_x_i64m2(1, vlmax);

            for (int i = 0; i < block_h; ++i) {
                const int *row_ptr = matrix + (r + i) * stride + c;
                for (int j = 0; j < block_w; j += (int)vlmax) {
                    int rem = block_w - j;
                    size_t vl = (rem < (int)vlmax) ? (size_t)rem : vlmax;

                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j), vl);
                    vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
                    vint32m1_t v_abs = __riscv_vmerge_vvm_i32m1(v, __riscv_vneg_v_i32m1(v, vl), m_neg, vl);

                    vint32m1_t v_rem = __riscv_vrem_vx_i32m1(v_abs, 13, vl);
                    vint32m1_t v_term = __riscv_vadd_vx_i32m1(v_rem, 1, vl);

                    if (vl != vlmax) {
                        const vbool32_t m_inactive = __riscv_vmsgeu_vx_u32m1_b32(vid, (unsigned)vl, vlmax);
                        v_term = __riscv_vmerge_vxm_i32m1(v_term, 1, m_inactive, vlmax);
                    }

                    const vint64m2_t v_term64 = __riscv_vwadd_vx_i64m2(v_term, 0, vlmax);
                    vprod = __riscv_vmul_vv_i64m2(vprod, v_term64, vlmax);
                    vprod = __riscv_vrem_vx_i64m2(vprod, MOD, vlmax);
                }
            }

            size_t vlr = vlmax;
            vint64m2_t vred = vprod;
            while (vlr > 1) {
                const size_t offset = (vlr + 1) >> 1;
                const size_t vl_mul = vlr - offset;

                vint64m2_t vshift = __riscv_vslidedown_vx_i64m2(vred, offset, vlr);
                const vuint64m2_t rid = __riscv_vid_v_u64m2(vlr);
                const vbool32_t m_one = __riscv_vmsgeu_vx_u64m2_b32(rid, (unsigned long long)vl_mul, vlr);
                vshift = __riscv_vmerge_vxm_i64m2(vshift, 1, m_one, vlr);

                vred = __riscv_vmul_vv_i64m2(vred, vshift, vlr);
                vred = __riscv_vrem_vx_i64m2(vred, MOD, vlr);
                vlr = offset;
            }

            long ans = 1;
            __riscv_vse64_v_i64m2(&ans, vred, 1);
            scores[out_idx++] = ans;
        }
    }

    return out_idx;
}
