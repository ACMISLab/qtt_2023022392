/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6626
 * Dataset record id: teacher::codenet_051b4848b2897186_variant_b::grounded_direct_v1
 * sample_id: codenet_051b4848b2897186_variant_b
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
void digit_neighborhood_accumulate(const int *matrix, int rows, int cols, int stride, int *row_scores) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        int score = 0;
        while (c < cols) {
            int rr = r - 1;
            int cell_score = 0;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            long long value = matrix[rr * stride + cc];
                            if (value < 0) {
                                value = -value;
                            }
                            int digits = 1;
                            while (value >= 10) {
                                value /= 10;
                                digits++;
                            }
                            cell_score += digits;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            score += cell_score;
            c++;
        }
        row_scores[r] = score;
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void digit_neighborhood_accumulate(const int *matrix, int rows, int cols, int stride, int *row_scores)
{
    int r = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    const int int_min = (-2147483647 - 1);
    while (r < rows) {
        vint32m1_t vsum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int endpoint_sum = 0;

        for (int rr = r - 1; rr <= r + 1; ++rr) {
            if (rr < 0 || rr >= rows || cols <= 0) {
                continue;
            }

            const int *row = matrix + (ptrdiff_t)rr * (ptrdiff_t)stride;
            {
                long long v0 = (long long)row[0];
                if (v0 < 0) {
                    v0 = -v0;
                }
                int d0 = 1;
                while (v0 >= 10) {
                    v0 /= 10;
                    d0++;
                }

                long long v1 = (long long)row[cols - 1];
                if (v1 < 0) {
                    v1 = -v1;
                }
                int d1 = 1;
                while (v1 >= 10) {
                    v1 /= 10;
                    d1++;
                }
                endpoint_sum += d0 + d1;
            }
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

                vint32m1_t vsrc = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t vsign = __riscv_vsra_vx_i32m1(vsrc, 31, vl);
                vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vsrc, vsign, vl), vsign, vl);

                vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 10, vl), vdigits, 1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 100, vl), vdigits, 1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl), vdigits, 1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl), vdigits, 1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl), vdigits, 1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl), vdigits, 1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl), vdigits, 1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl), vdigits, 1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl), vdigits, 1, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vsrc, int_min, vl), vdigits, 9, vl);

                vint32m1_t vdigits3 = __riscv_vmul_vx_i32m1(vdigits, 3, vl);
                vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, vdigits3, vl);

                c += (int)vl;
            }
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vzero, vlmax);
        row_scores[r] = __riscv_vmv_x_s_i32m1_i32(vred) - endpoint_sum;
        r++;
    }
}
