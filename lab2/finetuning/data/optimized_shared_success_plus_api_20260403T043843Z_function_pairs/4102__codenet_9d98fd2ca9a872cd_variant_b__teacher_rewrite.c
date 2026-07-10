/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4102
 * Dataset record id: teacher::codenet_9d98fd2ca9a872cd_variant_b::grounded_direct_v1
 * sample_id: codenet_9d98fd2ca9a872cd_variant_b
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
int compute_inner_row_neighbor_gcd(const int *matrix, int rows, int cols, int *row_gcd_out)
{
    if (matrix == 0 || row_gcd_out == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int i = 1;
    while (i < rows - 1) {
        int j = 1;
        int row_gcd = 0;

        while (j < cols - 1) {
            int sum = 0;
            int di = -1;
            while (di <= 1) {
                int dj = -1;
                while (dj <= 1) {
                    sum += matrix[(i + di) * cols + (j + dj)];
                    dj++;
                }
                di++;
            }

            if (sum < 0) {
                sum = -sum;
            }

            if (sum != 0) {
                if (row_gcd == 0) {
                    row_gcd = sum;
                } else {
                    int m = row_gcd;
                    int n = sum;
                    int r = m % n;
                    while (r != 0) {
                        m = n;
                        n = r;
                        r = m % n;
                    }
                    row_gcd = n;
                }
            }

            j++;
        }

        row_gcd_out[i - 1] = row_gcd;
        i++;
    }

    return rows - 2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_inner_row_neighbor_gcd(const int *matrix, int rows, int cols, int *row_gcd_out)
{
    if (matrix == 0 || row_gcd_out == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        int j = 1;
        int inner_end = cols - 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(inner_end - j));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (j < inner_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - j));

            const int *r0 = matrix + (i - 1) * cols + (j - 1);
            const int *r1 = matrix + i * cols + (j - 1);
            const int *r2 = matrix + (i + 1) * cols + (j - 1);

            vint32m1_t sumv = __riscv_vle32_v_i32m1(r0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(r0 + 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(r0 + 2, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(r1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(r1 + 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(r1 + 2, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(r2, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(r2 + 1, vl), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vle32_v_i32m1(r2 + 2, vl), vl);

            vbool32_t sneg = __riscv_vmslt_vx_i32m1_b32(sumv, 0, vl);
            vint32m1_t snegv = __riscv_vneg_v_i32m1(sumv, vl);
            vint32m1_t v = __riscv_vmerge_vvm_i32m1(sumv, snegv, sneg, vl);

            vint32m1_t a = vacc;
            vint32m1_t b = v;
            for (;;) {
                vbool32_t bnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                if (__riscv_vcpop_m_b32(bnz, vl) == 0) {
                    break;
                }

                vbool32_t bz = __riscv_vmnot_m_b32(bnz, vl);
                vint32m1_t b_safe = __riscv_vmerge_vxm_i32m1(b, 1, bz, vl);
                vint32m1_t r = __riscv_vrem_vv_i32m1(a, b_safe, vl);

                a = __riscv_vmerge_vvm_i32m1(a, b, bnz, vl);
                b = __riscv_vmerge_vvm_i32m1(b, r, bnz, vl);
            }

            vacc = a;

            j += (int)vl;
        }

        size_t vl = vlmax;
        while (vl > 1) {
            (void)__riscv_vsetvl_e32m1(vl);
            size_t half = (vl + 1u) >> 1;
            vint32m1_t shifted = __riscv_vslidedown_vx_i32m1(vacc, half, vl);

            size_t vlh = __riscv_vsetvl_e32m1(half);
            vint32m1_t a = vacc;
            vint32m1_t b = shifted;
            for (;;) {
                vbool32_t bnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vlh);
                if (__riscv_vcpop_m_b32(bnz, vlh) == 0) {
                    break;
                }

                vbool32_t bz = __riscv_vmnot_m_b32(bnz, vlh);
                vint32m1_t b_safe = __riscv_vmerge_vxm_i32m1(b, 1, bz, vlh);
                vint32m1_t r = __riscv_vrem_vv_i32m1(a, b_safe, vlh);

                a = __riscv_vmerge_vvm_i32m1(a, b, bnz, vlh);
                b = __riscv_vmerge_vvm_i32m1(b, r, bnz, vlh);
            }

            vacc = a;
            vl = half;
        }

        (void)__riscv_vsetvl_e32m1(1);
        row_gcd_out[i - 1] = __riscv_vmv_x_s_i32m1_i32(vacc);
    }

    return rows - 2;
}
