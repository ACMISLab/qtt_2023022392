/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5003
 * Dataset record id: teacher::codenet_c3edc8e74262dc88_variant_b::grounded_direct_v1
 * sample_id: codenet_c3edc8e74262dc88_variant_b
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
void accumulate_fan_window(const int *src, int rows, int cols, int max_depth, int *dst) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int index = max_depth;
            if (index > r) index = r;
            if (index > c) index = c;
            if (index < 0) index = 0;

            if (index == 0) {
                dst[r * cols + c] = src[r * cols + c];
                continue;
            }

            int acc = src[r * cols + c];
            for (int i = index - 1; i >= 0; --i) {
                int rr = r - (index - i);
                for (int j = i; j >= 0; --j) {
                    int cc = c - j;
                    acc += src[rr * cols + cc];
                }
            }
            dst[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_fan_window(const int *src, int rows, int cols, int max_depth, int *dst)
{
    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int index = max_depth;
            if (index > r) index = r;
            if (index > c) index = c;
            if (index < 0) index = 0;

            const int base = r * cols + c;
            if (index == 0) {
                dst32[base] = src32[base];
                continue;
            }

            int acc = src32[base];
            for (int i = index - 1; i >= 0; --i) {
                int rr = r - (index - i);
                const int32_t *p = src32 + rr * cols + (c - i);
                int remaining = i + 1;
                int32_t lane0[1];
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    p += vl;
                    remaining -= (int)vl;
                }

                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
                __riscv_vse32_v_i32m1(lane0, red, 1);
                acc += lane0[0];
            }

            dst32[base] = acc;
        }
    }
}
