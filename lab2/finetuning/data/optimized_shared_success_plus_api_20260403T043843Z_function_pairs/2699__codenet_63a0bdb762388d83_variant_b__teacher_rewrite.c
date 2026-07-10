/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2699
 * Dataset record id: teacher::codenet_63a0bdb762388d83_variant_b::grounded_direct_v1
 * sample_id: codenet_63a0bdb762388d83_variant_b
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
void matrix_iqr_neighborhood_filter(const int *input, int rows, int cols, int *output, int *workspace) {
    if (!input || !output || !workspace || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = input + r * cols;

        for (int c = 0; c < cols; ++c) {
            workspace[c] = row_ptr[c];
        }

        for (int i = 1; i < cols; ++i) {
            int key = workspace[i];
            int j = i - 1;
            while (j >= 0 && workspace[j] > key) {
                workspace[j + 1] = workspace[j];
                --j;
            }
            workspace[j + 1] = key;
        }

        int q1 = workspace[cols / 4];
        int q3 = workspace[(3 * cols) / 4];

        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            long long sum = 0;
            int count = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const int *nbr_row = input + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = nbr_row[cc];
                    if (v >= q1 && v <= q3) {
                        sum += v;
                        ++count;
                    }
                }
            }

            output[r * cols + c] = (count > 0) ? (int)(sum / count) : row_ptr[c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_iqr_neighborhood_filter(const int *input, int rows, int cols, int *output, int *workspace)
{
    if (!input || !output || !workspace || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = input + r * cols;

        for (int c_copy = 0; c_copy < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c_copy));
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c_copy, vl);
            __riscv_vse32_v_i32m1(workspace + c_copy, v, vl);
            c_copy += (int)vl;
        }

        for (int i = 1; i < cols; ++i) {
            int key = workspace[i];
            int j = i - 1;
            while (j >= 0 && workspace[j] > key) {
                workspace[j + 1] = workspace[j];
                --j;
            }
            workspace[j + 1] = key;
        }

        int q1 = workspace[cols / 4];
        int q3 = workspace[(3 * cols) / 4];

        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        if (cols == 1) {
            long long sum = 0;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int v = input[rr * cols];
                if (v >= q1 && v <= q3) {
                    sum += (long long)v;
                    ++count;
                }
            }
            output[r * cols] = (count > 0) ? (int)(sum / count) : row_ptr[0];
            continue;
        }

        /* Left edge (c == 0) */
        {
            long long sum = 0;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *nbr_row = input + rr * cols;
                for (int cc = 0; cc <= 1; ++cc) {
                    int v = nbr_row[cc];
                    if (v >= q1 && v <= q3) {
                        sum += (long long)v;
                        ++count;
                    }
                }
            }
            output[r * cols] = (count > 0) ? (int)(sum / count) : row_ptr[0];
        }

        /* Vector interior: c in [1, cols-2] */
        for (int c = 1; c < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r0; rr <= r1; ++rr) {
                const int *nbr_row = input + rr * cols;

                vint32m1_t v0 = __riscv_vle32_v_i32m1(nbr_row + c - 1, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(nbr_row + c, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(nbr_row + c + 1, vl);

                /* v0 */
                vint32m1_t c0 = __riscv_vmax_vx_i32m1(v0, q1, vl);
                c0 = __riscv_vmin_vx_i32m1(c0, q3, vl);
                vbool32_t m0 = __riscv_vmseq_vv_i32m1_b32(c0, v0, vl);
                vint64m2_t w0 = __riscv_vsext_vf2_i64m2(v0, vl);
                vsum = __riscv_vadd_vv_i64m2_m(m0, vsum, w0, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m0, vcnt, 1, vl);

                /* v1 */
                vint32m1_t c1 = __riscv_vmax_vx_i32m1(v1, q1, vl);
                c1 = __riscv_vmin_vx_i32m1(c1, q3, vl);
                vbool32_t m1 = __riscv_vmseq_vv_i32m1_b32(c1, v1, vl);
                vint64m2_t w1 = __riscv_vsext_vf2_i64m2(v1, vl);
                vsum = __riscv_vadd_vv_i64m2_m(m1, vsum, w1, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m1, vcnt, 1, vl);

                /* v2 */
                vint32m1_t c2 = __riscv_vmax_vx_i32m1(v2, q1, vl);
                c2 = __riscv_vmin_vx_i32m1(c2, q3, vl);
                vbool32_t m2 = __riscv_vmseq_vv_i32m1_b32(c2, v2, vl);
                vint64m2_t w2 = __riscv_vsext_vf2_i64m2(v2, vl);
                vsum = __riscv_vadd_vv_i64m2_m(m2, vsum, w2, vl);
                vcnt = __riscv_vadd_vx_i32m1_m(m2, vcnt, 1, vl);
            }

            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vcnt, 0, vl);
            vbool32_t m_z = __riscv_vmseq_vx_i32m1_b32(vcnt, 0, vl);
            vint32m1_t vcnt_adj = __riscv_vmerge_vxm_i32m1(vcnt, 1, m_z, vl);
            vint64m2_t vcnt64 = __riscv_vsext_vf2_i64m2(vcnt_adj, vl);
            vint64m2_t vavg64 = __riscv_vdiv_vv_i64m2(vsum, vcnt64, vl);
            vint32m1_t vavg = __riscv_vncvt_x_x_w_i32m1(vavg64, vl);

            vint32m1_t vfb = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vfb, vavg, m_nz, vl);
            __riscv_vse32_v_i32m1(output + r * cols + c, vout, vl);
            c += (int)vl;
        }

        /* Right edge (c == cols-1) */
        {
            long long sum = 0;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *nbr_row = input + rr * cols;
                for (int cc = cols - 2; cc <= cols - 1; ++cc) {
                    int v = nbr_row[cc];
                    if (v >= q1 && v <= q3) {
                        sum += (long long)v;
                        ++count;
                    }
                }
            }
            output[r * cols + (cols - 1)] = (count > 0) ? (int)(sum / count) : row_ptr[cols - 1];
        }
    }
}
