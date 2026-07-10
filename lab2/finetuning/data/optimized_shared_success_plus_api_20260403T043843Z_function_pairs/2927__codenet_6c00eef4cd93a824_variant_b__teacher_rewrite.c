/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2927
 * Dataset record id: teacher::codenet_6c00eef4cd93a824_variant_b::grounded_direct_v1
 * sample_id: codenet_6c00eef4cd93a824_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int block_gcd_normalize(const int *matrix, int rows, int cols, int stride,
                        int block_h, int block_w, int *out, int out_stride)
{
    if (!matrix || !out) return -1;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return -1;
    if (stride < cols) return -1;

    int out_cols = (cols + block_w - 1) / block_w;
    if (out_stride < out_cols) return -1;

    int br = 0;
    int out_r = 0;
    while (br < rows) {
        int bc = 0;
        int out_c = 0;
        while (bc < cols) {
            int r_end = br + block_h;
            if (r_end > rows) r_end = rows;
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int g = 0;
            long long sum = 0;

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int v = matrix[r * stride + c];
                    if (v < 0) v = -v;
                    sum += v;

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            int divided = g;
                            int divisor = v;
                            while (divisor != 0) {
                                int mod = divided % divisor;
                                divided = divisor;
                                divisor = mod;
                            }
                            g = divided;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g == 0) {
                out[out_r * out_stride + out_c] = 0;
            } else {
                out[out_r * out_stride + out_c] = (int)(sum / g);
            }

            out_c++;
            bc += block_w;
        }
        out_r++;
        br += block_h;
    }

    return out_r * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_gcd_normalize(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int *out, int out_stride)
{
    if (!matrix || !out) return -1;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return -1;
    if (stride < cols) return -1;

    int out_cols = (cols + block_w - 1) / block_w;
    if (out_stride < out_cols) return -1;

    int out_r = 0;
    for (int br = 0; br < rows; br += block_h) {
        int out_c = 0;
        for (int bc = 0; bc < cols; bc += block_w) {
            int r_end = br + block_h;
            if (r_end > rows) r_end = rows;
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int g = 0;
            int width = c_end - bc;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint64m2_t sum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int r = br; r < r_end; ++r) {
                const int32_t *rowp = (const int32_t *)(matrix + r * stride + bc);
                for (int c = 0; c < width; c += (int)vlmax) {
                    size_t rem = (size_t)(width - c);
                    vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, rowp + c, vlmax);

                    vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
                    vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vlmax);
                    vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, m_neg, vlmax);

                    vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vabs, 0, vlmax);
                    sum_acc = __riscv_vadd_vv_i64m2_m(m_active, sum_acc, v64, vlmax);

                    if (g != 1) {
                        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vabs, 0, vlmax);
                        vbool32_t m_vals = __riscv_vmand_mm_b32(m_active, m_nz, vlmax);

                        if (g == 0) {
                            long first = __riscv_vfirst_m_b32(m_vals, vlmax);
                            if (first >= 0) {
                                vint32m1_t vfirst = __riscv_vslidedown_vx_i32m1(vabs, (size_t)first, vlmax);
                                g = __riscv_vmv_x_s_i32m1_i32(vfirst);
                                if (g < 0) g = -g;
                            } else {
                                continue;
                            }
                        }

                        for (;;) {
                            if (g == 1) break;
                            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vabs, g, vlmax);
                            vbool32_t m_bad = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vlmax);
                            m_bad = __riscv_vmand_mm_b32(m_bad, m_vals, vlmax);
                            long first = __riscv_vfirst_m_b32(m_bad, vlmax);
                            if (first < 0) break;

                            vint32m1_t vbad = __riscv_vslidedown_vx_i32m1(vabs, (size_t)first, vlmax);
                            int vsc = __riscv_vmv_x_s_i32m1_i32(vbad);
                            if (vsc < 0) vsc = -vsc;

                            int divided = g;
                            int divisor = vsc;
                            while (divisor != 0) {
                                int mod = divided % divisor;
                                divided = divisor;
                                divisor = mod;
                            }
                            g = divided;
                        }
                    }
                }
            }

            vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(sum_acc, vzero1, vlmax);
            long long sum = __riscv_vmv_x_s_i64m1_i64(vred);

            if (g == 0) {
                out[out_r * out_stride + out_c] = 0;
            } else {
                out[out_r * out_stride + out_c] = (int)(sum / g);
            }

            out_c++;
        }
        out_r++;
    }

    return out_r * out_cols;
}
