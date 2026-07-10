/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3756
 * Dataset record id: teacher::codenet_907264d1deef407f_variant_b::grounded_direct_v1
 * sample_id: codenet_907264d1deef407f_variant_b
 * split: train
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
int build_column_energy_envelope(const float *matrix, int rows, int cols, int radius,
                                 int *out_col, float *out_energy, int out_cap) {
    if (!matrix || !out_col || !out_energy || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }
    if (out_cap < 2 * cols) {
        return -1;
    }

    float col_energy[cols];
    for (int c = 0; c < cols; ++c) {
        int c0 = c - radius;
        int c1 = c + radius;
        if (c0 < 0) c0 = 0;
        if (c1 >= cols) c1 = cols - 1;

        double acc = 0.0;
        for (int r = 0; r < rows; ++r) {
            int r_up = (r > 0) ? (r - 1) : r;
            int r_dn = (r + 1 < rows) ? (r + 1) : r;
            for (int cc = c0; cc <= c1; ++cc) {
                int c_lt = (cc > 0) ? (cc - 1) : cc;
                int c_rt = (cc + 1 < cols) ? (cc + 1) : cc;
                float v = matrix[r * cols + cc];
                float lap_v = matrix[r_up * cols + cc] - 2.0f * v + matrix[r_dn * cols + cc];
                float grad_h = matrix[r * cols + c_rt] - matrix[r * cols + c_lt];
                acc += (double)(lap_v * lap_v + 0.25f * grad_h * grad_h);
            }
        }
        col_energy[c] = (float)acc;
    }

    int k = 0;
    for (int c = 0; c < cols; ++c) {
        float y = col_energy[c];
        while (k >= 2) {
            int x1 = out_col[k - 2];
            int x2 = out_col[k - 1];
            float y1 = out_energy[k - 2];
            float y2 = out_energy[k - 1];
            double cross = (double)(x2 - x1) * (double)(y - y1) - (double)(y2 - y1) * (double)(c - x1);
            if (cross <= 0.0) {
                --k;
            } else {
                break;
            }
        }
        out_col[k] = c;
        out_energy[k] = y;
        ++k;
    }

    for (int c = cols - 2, t = k + 1; c >= 0; --c) {
        float y = col_energy[c];
        while (k >= t) {
            int x1 = out_col[k - 2];
            int x2 = out_col[k - 1];
            float y1 = out_energy[k - 2];
            float y2 = out_energy[k - 1];
            double cross = (double)(x2 - x1) * (double)(y - y1) - (double)(y2 - y1) * (double)(c - x1);
            if (cross <= 0.0) {
                --k;
            } else {
                break;
            }
        }
        out_col[k] = c;
        out_energy[k] = y;
        ++k;
    }

    if (k > 1) --k;
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_column_energy_envelope(const float *matrix, int rows, int cols, int radius, int *out_col, float *out_energy, int out_cap)
{
    if (!matrix || !out_col || !out_energy || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }
    if (out_cap < 2 * cols) {
        return -1;
    }

    float col_energy[cols];
    for (int c = 0; c < cols; ++c) {
        int c0 = c - radius;
        int c1 = c + radius;
        if (c0 < 0) c0 = 0;
        if (c1 >= cols) c1 = cols - 1;

        double acc = 0.0;
        int inner_l = (c0 < 1) ? 1 : c0;
        int inner_r = (c1 > cols - 2) ? (cols - 2) : c1;

        size_t vlmax = 0;
        vfloat64m2_t vacc;
        if (inner_l <= inner_r) {
            int inner_len = inner_r - inner_l + 1;
            vlmax = __riscv_vsetvl_e32m1((size_t)inner_len);
            vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
        }

        for (int r = 0; r < rows; ++r) {
            int r_up = (r > 0) ? (r - 1) : r;
            int r_dn = (r + 1 < rows) ? (r + 1) : r;

            const float *row_up = matrix + r_up * cols;
            const float *row = matrix + r * cols;
            const float *row_dn = matrix + r_dn * cols;

            for (int cc = c0; cc < inner_l; ++cc) {
                int c_lt = (cc > 0) ? (cc - 1) : cc;
                int c_rt = (cc + 1 < cols) ? (cc + 1) : cc;
                float v = row[cc];
                float lap_v = row_up[cc] - 2.0f * v + row_dn[cc];
                float grad_h = row[c_rt] - row[c_lt];
                acc += (double)(lap_v * lap_v + 0.25f * grad_h * grad_h);
            }

            if (inner_l <= inner_r) {
                int cc = inner_l;
                while (cc <= inner_r) {
                    int rem = inner_r - cc + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                    vfloat32m1_t v_up = __riscv_vle32_v_f32m1(row_up + cc, vl);
                    vfloat32m1_t v_mid = __riscv_vle32_v_f32m1(row + cc, vl);
                    vfloat32m1_t v_dn = __riscv_vle32_v_f32m1(row_dn + cc, vl);
                    vfloat32m1_t v_sum_ud = __riscv_vfadd_vv_f32m1(v_up, v_dn, vl);
                    vfloat32m1_t v_lap = __riscv_vfmacc_vf_f32m1(v_sum_ud, -2.0f, v_mid, vl);

                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row + cc - 1, vl);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row + cc + 1, vl);
                    vfloat32m1_t v_grad = __riscv_vfsub_vv_f32m1(v_right, v_left, vl);

                    vfloat32m1_t v_lap2 = __riscv_vfmul_vv_f32m1(v_lap, v_lap, vl);
                    vfloat32m1_t v_grad2 = __riscv_vfmul_vv_f32m1(v_grad, v_grad, vl);
                    vfloat32m1_t v_contrib = __riscv_vfmacc_vf_f32m1(v_lap2, 0.25f, v_grad2, vl);
                    vfloat64m2_t v_contrib64 = __riscv_vfwcvt_f_f_v_f64m2(v_contrib, vl);
                    vacc = __riscv_vfadd_vv_f64m2(vacc, v_contrib64, vl);

                    cc += (int)vl;
                }
            }

            for (int cc = inner_r + 1; cc <= c1; ++cc) {
                int c_lt = (cc > 0) ? (cc - 1) : cc;
                int c_rt = (cc + 1 < cols) ? (cc + 1) : cc;
                float v = row[cc];
                float lap_v = row_up[cc] - 2.0f * v + row_dn[cc];
                float grad_h = row[c_rt] - row[c_lt];
                acc += (double)(lap_v * lap_v + 0.25f * grad_h * grad_h);
            }
        }

        if (inner_l <= inner_r) {
            vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, v0, vlmax);
            acc += __riscv_vfmv_f_s_f64m1_f64(vred);
        }
        col_energy[c] = (float)acc;
    }

    int k = 0;
    for (int c = 0; c < cols; ++c) {
        float y = col_energy[c];
        while (k >= 2) {
            int x1 = out_col[k - 2];
            int x2 = out_col[k - 1];
            float y1 = out_energy[k - 2];
            float y2 = out_energy[k - 1];
            double cross = (double)(x2 - x1) * (double)(y - y1) - (double)(y2 - y1) * (double)(c - x1);
            if (cross <= 0.0) {
                --k;
            } else {
                break;
            }
        }
        out_col[k] = c;
        out_energy[k] = y;
        ++k;
    }

    for (int c = cols - 2, t = k + 1; c >= 0; --c) {
        float y = col_energy[c];
        while (k >= t) {
            int x1 = out_col[k - 2];
            int x2 = out_col[k - 1];
            float y1 = out_energy[k - 2];
            float y2 = out_energy[k - 1];
            double cross = (double)(x2 - x1) * (double)(y - y1) - (double)(y2 - y1) * (double)(c - x1);
            if (cross <= 0.0) {
                --k;
            } else {
                break;
            }
        }
        out_col[k] = c;
        out_energy[k] = y;
        ++k;
    }

    if (k > 1) --k;
    return k;
}
