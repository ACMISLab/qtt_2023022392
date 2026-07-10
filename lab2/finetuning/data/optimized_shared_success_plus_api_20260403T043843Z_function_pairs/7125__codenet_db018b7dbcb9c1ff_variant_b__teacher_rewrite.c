/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7125
 * Dataset record id: teacher::codenet_db018b7dbcb9c1ff_variant_b::grounded_direct_v1
 * sample_id: codenet_db018b7dbcb9c1ff_variant_b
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
int weekly_weighted_stencil(const int *input, int rows, int cols, int start_day, int *output) {
    int day = start_day;
    int total;
    int i;

    if (!input || !output || rows <= 0 || cols <= 0) {
        return start_day;
    }

    while (day < 0) {
        day += 7;
    }
    while (day >= 7) {
        day -= 7;
    }

    total = rows * cols;
    for (i = 0; i < total; ++i) {
        output[i] = input[i];
    }

    if (rows < 3 || cols < 3) {
        return day;
    }

    {
        int kernel[3][3] = {
            {1, 1, 1},
            {1, 2, 1},
            {1, 1, 1}
        };
        int r, c, kr, kc;

        for (r = 1; r < rows - 1; ++r) {
            for (c = 1; c < cols - 1; ++c) {
                int acc = 0;
                for (kr = 0; kr < 3; ++kr) {
                    const int *row_ptr = input + (r + kr - 1) * cols;
                    for (kc = 0; kc < 3; ++kc) {
                        acc += row_ptr[c + kc - 1] * kernel[kr][kc];
                    }
                }
                output[r * cols + c] = acc + day;
                day++;
                if (day == 7) {
                    day = 0;
                }
            }
        }
    }

    return day;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weekly_weighted_stencil(const int *input, int rows, int cols, int start_day, int *output)
{
    int day = start_day;
    int total;
    int i;

    if (!input || !output || rows <= 0 || cols <= 0) {
        return start_day;
    }

    while (day < 0) {
        day += 7;
    }
    while (day >= 7) {
        day -= 7;
    }

    total = rows * cols;
    i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(input + i, vl);
        __riscv_vse32_v_i32m1(output + i, v, vl);
        i += (int)vl;
    }

    if (rows < 3 || cols < 3) {
        return day;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = input + (r - 1) * cols;
        const int *row1 = input + r * cols;
        const int *row2 = input + (r + 1) * cols;
        int *out_row = output + r * cols;
        int c = 1;

        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c - 1, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c - 1, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2 + c - 1, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + c + 1, vl);

            vint32m1_t sum0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, v02, vl);

            vint32m1_t center2 = __riscv_vmul_vx_i32m1(v11, 2, vl);
            vint32m1_t sum1 = __riscv_vadd_vv_i32m1(v10, center2, vl);
            sum1 = __riscv_vadd_vv_i32m1(sum1, v12, vl);

            vint32m1_t sum2 = __riscv_vadd_vv_i32m1(v20, v21, vl);
            sum2 = __riscv_vadd_vv_i32m1(sum2, v22, vl);

            vint32m1_t acc = __riscv_vadd_vv_i32m1(sum0, sum1, vl);
            acc = __riscv_vadd_vv_i32m1(acc, sum2, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vdayu = __riscv_vadd_vx_u32m1(vid, (uint32_t)day, vl);
            vdayu = __riscv_vremu_vx_u32m1(vdayu, 7u, vl);
            acc = __riscv_vadd_vv_i32m1(acc, __riscv_vreinterpret_v_u32m1_i32m1(vdayu), vl);
            day += (int)vl;
            while (day >= 7) {
                day -= 7;
            }

            __riscv_vse32_v_i32m1(out_row + c, acc, vl);
            c += (int)vl;
        }
    }

    return day;
}
