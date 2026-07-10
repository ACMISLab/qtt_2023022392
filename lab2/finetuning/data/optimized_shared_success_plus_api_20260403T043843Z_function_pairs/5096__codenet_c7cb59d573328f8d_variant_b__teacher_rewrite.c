/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5096
 * Dataset record id: teacher::codenet_c7cb59d573328f8d_variant_b::grounded_direct_v1
 * sample_id: codenet_c7cb59d573328f8d_variant_b
 * split: train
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
int blockwise_matrix_gcd(const int *matrix, int rows, int cols, int stride,
                         int block_rows, int block_cols,
                         int *gcd_map, int map_stride) {
    if (!matrix || !gcd_map || rows <= 0 || cols <= 0 || stride < cols ||
        block_rows <= 0 || block_cols <= 0 || map_stride <= 0) {
        return 0;
    }

    int src_r = 0;
    int out_r = 0;
    int written = 0;

    while (src_r + block_rows <= rows) {
        int src_c = 0;
        int out_c = 0;

        while (src_c + block_cols <= cols) {
            int local_gcd = 0;
            int i = 0;

            while (i < block_rows) {
                int j = 0;
                while (j < block_cols) {
                    int v = matrix[(src_r + i) * stride + (src_c + j)];
                    if (v < 0) {
                        v = -v;
                    }

                    if (local_gcd == 0) {
                        local_gcd = v;
                    } else if (v != 0) {
                        int m = local_gcd;
                        int n = v;
                        while (n > 0) {
                            int r = m % n;
                            m = n;
                            n = r;
                        }
                        local_gcd = m;
                    }
                    j++;
                }
                i++;
            }

            gcd_map[out_r * map_stride + out_c] = local_gcd;
            written++;
            src_c += block_cols;
            out_c++;
        }

        src_r += block_rows;
        out_r++;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blockwise_matrix_gcd(const int *matrix, int rows, int cols, int stride, int block_rows, int block_cols, int *gcd_map, int map_stride)
{
    if (!matrix || !gcd_map || rows <= 0 || cols <= 0 || stride < cols ||
        block_rows <= 0 || block_cols <= 0 || map_stride <= 0) {
        return 0;
    }

    int src_r = 0;
    int out_r = 0;
    int written = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_cols);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    while (src_r + block_rows <= rows) {
        int src_c = 0;
        int out_c = 0;

        while (src_c + block_cols <= cols) {
            vint32m1_t gvec = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int i = 0; i < block_rows; ++i) {
                const int *row_ptr = matrix + (src_r + i) * stride + src_c;
                int j = 0;

                while (j < block_cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - j));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j), vl);

                    vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
                    vint32m1_t vneg = __riscv_vrsub_vx_i32m1(v, 0, vl);
                    vint32m1_t vb0 = __riscv_vmerge_vvm_i32m1(v, vneg, m_neg, vl);

                    vint32m1_t va = gvec;
                    vint32m1_t vb = vb0;

                    vbool32_t ma = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);
                    vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
                    vbool32_t active = __riscv_vmand_mm_b32(ma, mb, vl);

                    while (__riscv_vcpop_m_b32(active, vl) != 0) {
                        vbool32_t a_gt_b = __riscv_vmsgt_vv_i32m1_b32(va, vb, vl);
                        vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vl);
                        vbool32_t do_b = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vl), vl);

                        va = __riscv_vrem_vv_i32m1_m(do_a, va, vb, vl);
                        vb = __riscv_vrem_vv_i32m1_m(do_b, vb, va, vl);

                        ma = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);
                        mb = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
                        active = __riscv_vmand_mm_b32(ma, mb, vl);
                    }

                    gvec = __riscv_vadd_vv_i32m1(va, vb, vl);

                    j += (int)vl;
                }
            }

            (void)__riscv_vsetvl_e32m1(vlmax);
            for (uint32_t step = 1; step < (uint32_t)vlmax; step <<= 1) {
                vint32m1_t shifted = __riscv_vslidedown_vx_i32m1(gvec, (long)step, vlmax);

                vuint32m1_t idx2 = __riscv_vadd_vx_u32m1(vid, step, vlmax);
                vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(idx2, (uint32_t)vlmax, vlmax);
                vuint32m1_t mod = __riscv_vand_vx_u32m1(vid, (uint32_t)((step << 1) - 1u), vlmax);
                vbool32_t m_mod0 = __riscv_vmseq_vx_u32m1_b32(mod, 0u, vlmax);
                vbool32_t m_upd = __riscv_vmand_mm_b32(m_in, m_mod0, vlmax);

                vint32m1_t va = gvec;
                vint32m1_t vb = shifted;

                vbool32_t ma = __riscv_vmsne_vx_i32m1_b32(va, 0, vlmax);
                vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(vb, 0, vlmax);
                vbool32_t active = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(ma, mb, vlmax), m_upd, vlmax);

                while (__riscv_vcpop_m_b32(active, vlmax) != 0) {
                    vbool32_t a_gt_b = __riscv_vmsgt_vv_i32m1_b32(va, vb, vlmax);
                    vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vlmax);
                    vbool32_t do_b =
                        __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vlmax), vlmax);

                    va = __riscv_vrem_vv_i32m1_m(do_a, va, vb, vlmax);
                    vb = __riscv_vrem_vv_i32m1_m(do_b, vb, va, vlmax);

                    ma = __riscv_vmsne_vx_i32m1_b32(va, 0, vlmax);
                    mb = __riscv_vmsne_vx_i32m1_b32(vb, 0, vlmax);
                    active = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(ma, mb, vlmax), m_upd, vlmax);
                }

                vint32m1_t gcd_pair = __riscv_vadd_vv_i32m1(va, vb, vlmax);
                gvec = __riscv_vmerge_vvm_i32m1(gvec, gcd_pair, m_upd, vlmax);
            }

            int local_gcd = __riscv_vmv_x_s_i32m1_i32(gvec);
            if (local_gcd < 0) {
                local_gcd = -local_gcd;
            }

            gcd_map[out_r * map_stride + out_c] = local_gcd;
            written++;
            src_c += block_cols;
            out_c++;
        }

        src_r += block_rows;
        out_r++;
    }

    return written;
}
