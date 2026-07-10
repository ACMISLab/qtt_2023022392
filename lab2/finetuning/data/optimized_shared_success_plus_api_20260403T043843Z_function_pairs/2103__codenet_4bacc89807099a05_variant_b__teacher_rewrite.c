/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2103
 * Dataset record id: teacher::codenet_4bacc89807099a05_variant_b::grounded_direct_v1
 * sample_id: codenet_4bacc89807099a05_variant_b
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
int count_windows_with_distinct_digit_sum(const int *matrix, int rows, int cols, int win_h, int win_w, int target_sum) {
    if (!matrix || rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0 || win_h > rows || win_w > cols) {
        return 0;
    }

    int matches = 0;
    for (int r = 0; r <= rows - win_h; ++r) {
        for (int c = 0; c <= cols - win_w; ++c) {
            int used[10];
            for (int d = 0; d < 10; ++d) {
                used[d] = 0;
            }

            for (int i = 0; i < win_h; ++i) {
                const int *row_ptr = matrix + (r + i) * cols + c;
                for (int j = 0; j < win_w; ++j) {
                    int v = row_ptr[j];
                    if (v >= 0 && v <= 9) {
                        used[v] = 1;
                    }
                }
            }

            int sum = 0;
            for (int d = 0; d < 10; ++d) {
                if (used[d]) {
                    sum += d;
                }
            }

            if (sum == target_sum) {
                ++matches;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_windows_with_distinct_digit_sum(const int *matrix, int rows, int cols, int win_h, int win_w, int target_sum)
{
    if (!matrix || rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0 || win_h > rows || win_w > cols) {
        return 0;
    }

    int matches = 0;
    for (int r = 0; r <= rows - win_h; ++r) {
        for (int c = 0; c <= cols - win_w; ++c) {
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)win_w);
            vuint32m1_t vor_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

            for (int i = 0; i < win_h; ++i) {
                const int *row_ptr = matrix + (r + i) * cols + c;
                int j = 0;
                for (; j + (int)vlmax <= win_w; j += (int)vlmax) {
                    vuint32m1_t v = __riscv_vle32_v_u32m1((const uint32_t *)(row_ptr + j), vlmax);
                    vbool32_t m = __riscv_vmsleu_vx_u32m1_b32(v, 9u, vlmax);
                    vuint32m1_t bits = __riscv_vsll_vv_u32m1(__riscv_vmv_v_x_u32m1(1u, vlmax), v, vlmax);
                    vor_acc = __riscv_vor_vv_u32m1_m(m, vor_acc, bits, vlmax);
                }
                if (j < win_w) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(win_w - j));
                    vuint32m1_t v = __riscv_vle32_v_u32m1((const uint32_t *)(row_ptr + j), vl);
                    vbool32_t m = __riscv_vmsleu_vx_u32m1_b32(v, 9u, vl);
                    vuint32m1_t bits = __riscv_vsll_vv_u32m1(__riscv_vmv_v_x_u32m1(1u, vl), v, vl);
                    vor_acc = __riscv_vor_vv_u32m1_m(m, vor_acc, bits, vl);
                }
            }

            const vuint32m1_t vred = __riscv_vredor_vs_u32m1_u32m1(vor_acc, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
            uint32_t bits = __riscv_vmv_x_s_u32m1_u32(vred) & 0x3FFu;
            int sum = 0;
            while (bits) {
                unsigned int b = bits & (uint32_t)-(int32_t)bits;
                sum += __builtin_ctz(b);
                bits ^= b;
            }

            if (sum == target_sum) {
                ++matches;
            }
        }
    }

    return matches;
}
