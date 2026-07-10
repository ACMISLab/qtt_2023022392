/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3072
 * Dataset record id: teacher::codenet_7334778b373e938f_variant_b::grounded_direct_v1
 * sample_id: codenet_7334778b373e938f_variant_b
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
int count_feasible_2x2_blocks(const int *matrix, int rows, int cols, int limit) {
    int r, c;
    int count = 0;

    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (r = 0; r + 1 < rows; ++r) {
        const int *row0 = matrix + r * cols;
        const int *row1 = matrix + (r + 1) * cols;

        for (c = 0; c + 1 < cols; ++c) {
            int a = row0[c];
            int b = limit - a;

            if (b < 0) {
                continue;
            }

            if (row0[c + 1] + row1[c] + row1[c + 1] <= b) {
                count++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_feasible_2x2_blocks(const int *matrix, int rows, int cols, int limit)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r + 1 < rows; ++r) {
        const int *row0 = matrix + r * cols;
        const int *row1 = matrix + (r + 1) * cols;
        const int n = cols - 1;

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        const int vec = n - (n % (int)vlmax);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vlimit = __riscv_vmv_v_x_i32m1(limit, vlmax);

        int c = 0;
        for (; c < vec; c += (int)vlmax) {
            const size_t vl = vlmax;
            vint32m1_t va = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

            vint32m1_t vs = __riscv_vadd_vv_i32m1(v01, v10, vl);
            vs = __riscv_vadd_vv_i32m1(vs, v11, vl);

            vbool32_t ma = __riscv_vmsle_vx_i32m1_b32(va, limit, vl);
            vint32m1_t vb = __riscv_vsub_vv_i32m1(vlimit, va, vl);
            vbool32_t ms = __riscv_vmsle_vv_i32m1_b32(vs, vb, vl);
            vbool32_t m = __riscv_vmand_mm_b32(ma, ms, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
        int32_t row_cnt = 0;
        __riscv_vse32_v_i32m1(&row_cnt, vsum, 1);
        count += (int)row_cnt;

        for (; c < n; ++c) {
            int a = row0[c];
            int b = limit - a;
            if (b < 0) continue;
            if (row0[c + 1] + row1[c] + row1[c + 1] <= b) {
                ++count;
            }
        }
    }

    return count;
}
