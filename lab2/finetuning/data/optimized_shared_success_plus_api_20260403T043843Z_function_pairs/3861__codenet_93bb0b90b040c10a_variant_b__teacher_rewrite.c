/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3861
 * Dataset record id: teacher::codenet_93bb0b90b040c10a_variant_b::grounded_direct_v1
 * sample_id: codenet_93bb0b90b040c10a_variant_b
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
int compute_neighborhood_gcd_metric(const int *matrix, int rows, int cols, int stride, int *out) {
    int r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int center = matrix[r * stride + c];
            int north = matrix[(r - 1) * stride + c];
            int south = matrix[(r + 1) * stride + c];
            int west = matrix[r * stride + (c - 1)];
            int east = matrix[r * stride + (c + 1)];

            int a = center - north;
            if (a < 0) a = -a;
            int b = east - west;
            if (b < 0) b = -b;

            if (a < b) {
                int t = a;
                a = b;
                b = t;
            }

            int g;
            if (a == 0) {
                g = b;
            } else if (b == 0) {
                g = a;
            } else {
                while (a != b) {
                    a -= b;
                    if (a < b) {
                        int t = a;
                        a = b;
                        b = t;
                    }
                }
                g = a;
            }

            int lap = north + south + west + east - 4 * center;
            if (lap < 0) lap = -lap;
            out[r * stride + c] = g + lap;

            c++;
        }
        r++;
    }

    return (rows > 2 && cols > 2) ? (rows - 2) * (cols - 2) : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_neighborhood_gcd_metric(const int *matrix, int rows, int cols, int stride, int *out)
{
    int r = 1;
    while (r < rows - 1) {
        const int *row = matrix + r * stride;
        const int *row_n = matrix + (r - 1) * stride;
        const int *row_s = matrix + (r + 1) * stride;
        int *out_row = out + r * stride;

        int c = 1;
        while (c < cols - 1) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            const vint32m1_t v_center = __riscv_vle32_v_i32m1(row + c, vl);
            const vint32m1_t v_north = __riscv_vle32_v_i32m1(row_n + c, vl);
            const vint32m1_t v_south = __riscv_vle32_v_i32m1(row_s + c, vl);
            const vint32m1_t v_west = __riscv_vle32_v_i32m1(row + (c - 1), vl);
            const vint32m1_t v_east = __riscv_vle32_v_i32m1(row + (c + 1), vl);

            vint32m1_t a = __riscv_vsub_vv_i32m1(v_center, v_north, vl);
            const vbool32_t a_neg = __riscv_vmslt_vx_i32m1_b32(a, 0, vl);
            const vint32m1_t na = __riscv_vsub_vv_i32m1(vzero, a, vl);
            a = __riscv_vmerge_vvm_i32m1(a, na, a_neg, vl);

            vint32m1_t b = __riscv_vsub_vv_i32m1(v_east, v_west, vl);
            const vbool32_t b_neg = __riscv_vmslt_vx_i32m1_b32(b, 0, vl);
            const vint32m1_t nb = __riscv_vsub_vv_i32m1(vzero, b, vl);
            b = __riscv_vmerge_vvm_i32m1(b, nb, b_neg, vl);

            vint32m1_t ga = a;
            vint32m1_t gb = b;
            vbool32_t active = __riscv_vmsne_vx_i32m1_b32(gb, 0, vl);
            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                const vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, ga, gb, vl);
                ga = __riscv_vmerge_vvm_i32m1(ga, gb, active, vl);
                gb = __riscv_vmerge_vvm_i32m1(gb, rem, active, vl);
                active = __riscv_vmsne_vx_i32m1_b32(gb, 0, vl);
            }

            const vint32m1_t sum_ns = __riscv_vadd_vv_i32m1(v_north, v_south, vl);
            const vint32m1_t sum_we = __riscv_vadd_vv_i32m1(v_west, v_east, vl);
            const vint32m1_t sum_nsw = __riscv_vadd_vv_i32m1(sum_ns, sum_we, vl);
            const vint32m1_t c2 = __riscv_vadd_vv_i32m1(v_center, v_center, vl);
            const vint32m1_t c4 = __riscv_vadd_vv_i32m1(c2, c2, vl);
            vint32m1_t lap = __riscv_vsub_vv_i32m1(sum_nsw, c4, vl);

            const vbool32_t lap_neg = __riscv_vmslt_vx_i32m1_b32(lap, 0, vl);
            const vint32m1_t nlap = __riscv_vsub_vv_i32m1(vzero, lap, vl);
            lap = __riscv_vmerge_vvm_i32m1(lap, nlap, lap_neg, vl);

            const vint32m1_t v_out = __riscv_vadd_vv_i32m1(ga, lap, vl);
            __riscv_vse32_v_i32m1(out_row + c, v_out, vl);

            c += (int)vl;
        }
        r++;
    }

    return (rows > 2 && cols > 2) ? (rows - 2) * (cols - 2) : 0;
}
