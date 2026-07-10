/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3621
 * Dataset record id: teacher::codenet_8ad06a7458f06f6f_variant_b::grounded_direct_v1
 * sample_id: codenet_8ad06a7458f06f6f_variant_b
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
void neighborhood_accumulate_i32(const int *src, int *dst, int rows, int cols, int stride, int radius) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            long long sum = 0;
            int rr = r0;
            while (rr <= r1) {
                const int *row_ptr = src + rr * stride;
                int cc = c0;
                while (cc <= c1) {
                    sum += row_ptr[cc];
                    cc++;
                }
                rr++;
            }

            dst[r * stride + c] = (int)sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_accumulate_i32(const int *src, int *dst, int rows, int cols, int stride, int radius)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            long long sum = 0;
            int rr = r0;
            while (rr <= r1) {
                const int *row_ptr = src + rr * stride;
                const int width = c1 - c0 + 1;
                const size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                int cc = 0;
                while (cc < width) {
                    unsigned int remaining = (unsigned int)(width - cc);
                    unsigned int lane_count = remaining < (unsigned int)vlmax ? remaining : (unsigned int)vlmax;
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, lane_count, vlmax);

                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_ptr + c0 + cc), vlmax);
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vlmax);
                    vacc = __riscv_vadd_vv_i64m2_m(m, vacc, v64, vlmax);
                    cc += (int)vlmax;
                }

                vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
                int64_t row_sum = 0;
                __riscv_vse64_v_i64m1(&row_sum, vred, 1);
                sum += (long long)row_sum;
                rr++;
            }

            dst[r * stride + c] = (int)sum;
            c++;
        }
        r++;
    }
}
