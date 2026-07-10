/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1844
 * Dataset record id: teacher::codenet_4223b894c6819bf0_variant_b::grounded_direct_v1
 * sample_id: codenet_4223b894c6819bf0_variant_b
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
int neighborhood_gcd_3x3(const int *matrix, int rows, int cols, int stride) {
    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    int r = 1;
    int global_gcd = 0;

    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int sum = 0;

            int dr = -1;
            while (dr <= 1) {
                int dc = -1;
                while (dc <= 1) {
                    sum += matrix[(r + dr) * stride + (c + dc)];
                    dc++;
                }
                dr++;
            }

            if (sum < 0) {
                sum = -sum;
            }

            if (sum != 0) {
                if (global_gcd == 0) {
                    global_gcd = sum;
                } else {
                    int x = global_gcd;
                    int y = sum;
                    while (y != 0) {
                        int rem = x % y;
                        x = y;
                        y = rem;
                    }
                    global_gcd = (x < 0) ? -x : x;
                }
            }

            c++;
        }
        r++;
    }

    return global_gcd;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_3x3(const int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vgcd = vzero;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; c += (int)vlmax) {
            const unsigned int remaining = (unsigned int)((cols - 1) - c);
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            const int *top = matrix + (r - 1) * stride + (c - 1);
            const int *mid = matrix + r * stride + (c - 1);
            const int *bot = matrix + (r + 1) * stride + (c - 1);

            const vint32m1_t t0 = __riscv_vle32_v_i32m1_m(m, top, vlmax);
            const vint32m1_t t1 = __riscv_vle32_v_i32m1_m(m, top + 1, vlmax);
            const vint32m1_t t2 = __riscv_vle32_v_i32m1_m(m, top + 2, vlmax);

            const vint32m1_t m0 = __riscv_vle32_v_i32m1_m(m, mid, vlmax);
            const vint32m1_t m1 = __riscv_vle32_v_i32m1_m(m, mid + 1, vlmax);
            const vint32m1_t m2 = __riscv_vle32_v_i32m1_m(m, mid + 2, vlmax);

            const vint32m1_t b0 = __riscv_vle32_v_i32m1_m(m, bot, vlmax);
            const vint32m1_t b1 = __riscv_vle32_v_i32m1_m(m, bot + 1, vlmax);
            const vint32m1_t b2 = __riscv_vle32_v_i32m1_m(m, bot + 2, vlmax);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vlmax);
            sum = __riscv_vmerge_vvm_i32m1(vzero, sum, m, vlmax);

            vint32m1_t x = vgcd;
            const vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(sum, 0, vlmax);
            const vint32m1_t neg_sum = __riscv_vsub_vv_i32m1(vzero, sum, vlmax);
            vint32m1_t y = __riscv_vmerge_vvm_i32m1(sum, neg_sum, neg, vlmax);

            vbool32_t my = __riscv_vmsne_vx_i32m1_b32(y, 0, vlmax);
            while (__riscv_vcpop_m_b32(my, vlmax) != 0) {
                const vint32m1_t rem = __riscv_vrem_vv_i32m1_m(my, x, y, vlmax);
                x = __riscv_vmerge_vvm_i32m1(x, y, my, vlmax);
                y = __riscv_vmerge_vvm_i32m1(y, rem, my, vlmax);
                my = __riscv_vmsne_vx_i32m1_b32(y, 0, vlmax);
            }

            vgcd = x;
        }
    }

    int lane_buf[vlmax];
    __riscv_vse32_v_i32m1(lane_buf, vgcd, vlmax);

    int global_gcd = 0;
    for (size_t i = 0; i < vlmax; ++i) {
        int s = lane_buf[i];
        if (s == 0) {
            continue;
        }
        if (global_gcd == 0) {
            global_gcd = s;
            continue;
        }

        int x = global_gcd;
        int y = s;
        while (y != 0) {
            int rem = x % y;
            x = y;
            y = rem;
        }
        global_gcd = (x < 0) ? -x : x;
    }

    return global_gcd;
}
