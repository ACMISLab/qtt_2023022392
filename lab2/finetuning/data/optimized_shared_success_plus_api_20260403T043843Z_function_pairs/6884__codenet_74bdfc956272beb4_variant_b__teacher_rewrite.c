/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6884
 * Dataset record id: teacher::codenet_74bdfc956272beb4_variant_b::grounded_direct_v1
 * sample_id: codenet_74bdfc956272beb4_variant_b
 * split: val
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
void neighborhood_gcd_accumulate(const int *matrix, int rows, int cols, int *out) {
    int dr[4] = { -1, 1, 0, 0 };
    int dc[4] = { 0, 0, -1, 1 };

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int center = matrix[r * cols + c];
            int a = center >= 0 ? center : -center;
            int sum = 0;

            for (int k = 0; k < 4; ++k) {
                int nr = r + dr[k];
                int nc = c + dc[k];
                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                    continue;
                }

                int neighbor = matrix[nr * cols + nc];
                int b = neighbor >= 0 ? neighbor : -neighbor;

                if (a == 0 || b == 0) {
                    sum += (a == 0) ? b : a;
                } else {
                    int start = (a < b) ? a : b;
                    int g = 1;
                    for (int d = start; d > 0; --d) {
                        if (a % d == 0 && b % d == 0) {
                            g = d;
                            break;
                        }
                    }
                    sum += g;
                }
            }

            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_gcd_accumulate(const int *matrix, int rows, int cols, int *out)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int center = matrix[r * cols + c];
                int a = center >= 0 ? center : -center;
                int sum = 0;

                int nr = r - 1;
                int nc = c;
                if (nr >= 0) {
                    int neighbor = matrix[nr * cols + nc];
                    int b = neighbor >= 0 ? neighbor : -neighbor;
                    int aa = a;
                    int bb = b;
                    while (bb != 0) {
                        int t = aa % bb;
                        aa = bb;
                        bb = t;
                    }
                    sum += aa;
                }

                nr = r + 1;
                nc = c;
                if (nr < rows) {
                    int neighbor = matrix[nr * cols + nc];
                    int b = neighbor >= 0 ? neighbor : -neighbor;
                    int aa = a;
                    int bb = b;
                    while (bb != 0) {
                        int t = aa % bb;
                        aa = bb;
                        bb = t;
                    }
                    sum += aa;
                }

                nr = r;
                nc = c - 1;
                if (nc >= 0) {
                    int neighbor = matrix[nr * cols + nc];
                    int b = neighbor >= 0 ? neighbor : -neighbor;
                    int aa = a;
                    int bb = b;
                    while (bb != 0) {
                        int t = aa % bb;
                        aa = bb;
                        bb = t;
                    }
                    sum += aa;
                }

                nr = r;
                nc = c + 1;
                if (nc < cols) {
                    int neighbor = matrix[nr * cols + nc];
                    int b = neighbor >= 0 ? neighbor : -neighbor;
                    int aa = a;
                    int bb = b;
                    while (bb != 0) {
                        int t = aa % bb;
                        aa = bb;
                        bb = t;
                    }
                    sum += aa;
                }

                out[r * cols + c] = sum;
            }
            continue;
        }

        {
            int c = 0;
            int center = matrix[r * cols + c];
            int a = center >= 0 ? center : -center;
            int sum = 0;

            int neighbor = matrix[(r - 1) * cols + c];
            {
                int b = neighbor >= 0 ? neighbor : -neighbor;
                int aa = a;
                int bb = b;
                while (bb != 0) {
                    int t = aa % bb;
                    aa = bb;
                    bb = t;
                }
                sum += aa;
            }

            neighbor = matrix[(r + 1) * cols + c];
            {
                int b = neighbor >= 0 ? neighbor : -neighbor;
                int aa = a;
                int bb = b;
                while (bb != 0) {
                    int t = aa % bb;
                    aa = bb;
                    bb = t;
                }
                sum += aa;
            }

            neighbor = matrix[r * cols + (c + 1)];
            {
                int b = neighbor >= 0 ? neighbor : -neighbor;
                int aa = a;
                int bb = b;
                while (bb != 0) {
                    int t = aa % bb;
                    aa = bb;
                    bb = t;
                }
                sum += aa;
            }

            out[r * cols + c] = sum;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int *row_ptr = matrix + r * cols + c;
            const int *up_ptr = matrix + (r - 1) * cols + c;
            const int *dn_ptr = matrix + (r + 1) * cols + c;
            const int *lf_ptr = matrix + r * cols + (c - 1);
            const int *rt_ptr = matrix + r * cols + (c + 1);

            vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
            vint32m1_t v_center_neg = __riscv_vneg_v_i32m1(v_center, vl);
            vint32m1_t v_a = __riscv_vmax_vv_i32m1(v_center, v_center_neg, vl);

            vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)up_ptr, vl);
            vint32m1_t v_up_neg = __riscv_vneg_v_i32m1(v_up, vl);
            vint32m1_t v_b = __riscv_vmax_vv_i32m1(v_up, v_up_neg, vl);
            {
                vint32m1_t a1 = v_a;
                vint32m1_t b1 = v_b;
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b1, 0, vl);
                while (__riscv_vfirst_m_b32(m, vl) >= 0) {
                    vint32m1_t rem = __riscv_vrem_vv_i32m1(a1, b1, vl);
                    a1 = __riscv_vmerge_vvm_i32m1(a1, b1, m, vl);
                    b1 = __riscv_vmerge_vvm_i32m1(b1, rem, m, vl);
                    m = __riscv_vmsne_vx_i32m1_b32(b1, 0, vl);
                }
                v_sum = __riscv_vadd_vv_i32m1(v_sum, a1, vl);
            }

            vint32m1_t v_dn = __riscv_vle32_v_i32m1((const int32_t *)dn_ptr, vl);
            vint32m1_t v_dn_neg = __riscv_vneg_v_i32m1(v_dn, vl);
            v_b = __riscv_vmax_vv_i32m1(v_dn, v_dn_neg, vl);
            {
                vint32m1_t a1 = v_a;
                vint32m1_t b1 = v_b;
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b1, 0, vl);
                while (__riscv_vfirst_m_b32(m, vl) >= 0) {
                    vint32m1_t rem = __riscv_vrem_vv_i32m1(a1, b1, vl);
                    a1 = __riscv_vmerge_vvm_i32m1(a1, b1, m, vl);
                    b1 = __riscv_vmerge_vvm_i32m1(b1, rem, m, vl);
                    m = __riscv_vmsne_vx_i32m1_b32(b1, 0, vl);
                }
                v_sum = __riscv_vadd_vv_i32m1(v_sum, a1, vl);
            }

            vint32m1_t v_lf = __riscv_vle32_v_i32m1((const int32_t *)lf_ptr, vl);
            vint32m1_t v_lf_neg = __riscv_vneg_v_i32m1(v_lf, vl);
            v_b = __riscv_vmax_vv_i32m1(v_lf, v_lf_neg, vl);
            {
                vint32m1_t a1 = v_a;
                vint32m1_t b1 = v_b;
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b1, 0, vl);
                while (__riscv_vfirst_m_b32(m, vl) >= 0) {
                    vint32m1_t rem = __riscv_vrem_vv_i32m1(a1, b1, vl);
                    a1 = __riscv_vmerge_vvm_i32m1(a1, b1, m, vl);
                    b1 = __riscv_vmerge_vvm_i32m1(b1, rem, m, vl);
                    m = __riscv_vmsne_vx_i32m1_b32(b1, 0, vl);
                }
                v_sum = __riscv_vadd_vv_i32m1(v_sum, a1, vl);
            }

            vint32m1_t v_rt = __riscv_vle32_v_i32m1((const int32_t *)rt_ptr, vl);
            vint32m1_t v_rt_neg = __riscv_vneg_v_i32m1(v_rt, vl);
            v_b = __riscv_vmax_vv_i32m1(v_rt, v_rt_neg, vl);
            {
                vint32m1_t a1 = v_a;
                vint32m1_t b1 = v_b;
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b1, 0, vl);
                while (__riscv_vfirst_m_b32(m, vl) >= 0) {
                    vint32m1_t rem = __riscv_vrem_vv_i32m1(a1, b1, vl);
                    a1 = __riscv_vmerge_vvm_i32m1(a1, b1, m, vl);
                    b1 = __riscv_vmerge_vvm_i32m1(b1, rem, m, vl);
                    m = __riscv_vmsne_vx_i32m1_b32(b1, 0, vl);
                }
                v_sum = __riscv_vadd_vv_i32m1(v_sum, a1, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(out + r * cols + c), v_sum, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int center = matrix[r * cols + c_last];
            int a = center >= 0 ? center : -center;
            int sum = 0;

            int neighbor = matrix[(r - 1) * cols + c_last];
            {
                int b = neighbor >= 0 ? neighbor : -neighbor;
                int aa = a;
                int bb = b;
                while (bb != 0) {
                    int t = aa % bb;
                    aa = bb;
                    bb = t;
                }
                sum += aa;
            }

            neighbor = matrix[(r + 1) * cols + c_last];
            {
                int b = neighbor >= 0 ? neighbor : -neighbor;
                int aa = a;
                int bb = b;
                while (bb != 0) {
                    int t = aa % bb;
                    aa = bb;
                    bb = t;
                }
                sum += aa;
            }

            neighbor = matrix[r * cols + (c_last - 1)];
            {
                int b = neighbor >= 0 ? neighbor : -neighbor;
                int aa = a;
                int bb = b;
                while (bb != 0) {
                    int t = aa % bb;
                    aa = bb;
                    bb = t;
                }
                sum += aa;
            }

            out[r * cols + c_last] = sum;
        }
    }
}
