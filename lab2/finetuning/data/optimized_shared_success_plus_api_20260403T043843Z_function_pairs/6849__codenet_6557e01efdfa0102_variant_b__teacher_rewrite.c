/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6849
 * Dataset record id: teacher::codenet_6557e01efdfa0102_variant_b::grounded_direct_v1
 * sample_id: codenet_6557e01efdfa0102_variant_b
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
int count_block_diagonal_balance(const int *matrix, int rows, int cols, int a, int b) {
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int tmp = rows - a - b;
    int count = 0;
    const int block = 8;

    for (int br = 0; br < rows - 1; br += block) {
        int r_end = br + block;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 0; bc < cols - 1; bc += block) {
            int c_end = bc + block;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                int row0 = r * cols;
                int row1 = (r + 1) * cols;
                for (int c = bc; c < c_end; ++c) {
                    int diag = matrix[row0 + c] + matrix[row1 + c + 1];
                    int anti = matrix[row0 + c + 1] + matrix[row1 + c];
                    if (diag - anti == tmp) {
                        count++;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_diagonal_balance(const int *matrix, int rows, int cols, int a, int b)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int tmp = rows - a - b;
    int count = 0;
    size_t vlmax64 = __riscv_vsetvlmax_e64m2();

    for (int r = 0; r < rows - 1; ++r) {
        int row0 = r * cols;
        int row1 = (r + 1) * cols;

        int c = 0;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int32_t *p00 = (const int32_t *)(matrix + row0 + c);
            const int32_t *p11 = (const int32_t *)(matrix + row1 + c + 1);
            const int32_t *p01 = (const int32_t *)(matrix + row0 + c + 1);
            const int32_t *p10 = (const int32_t *)(matrix + row1 + c);

            vint32m1_t v00 = __riscv_vle32_v_i32m1(p00, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(p11, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(p01, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(p10, vl);

            vint32m1_t vdiag = __riscv_vadd_vv_i32m1(v00, v11, vl);
            vint32m1_t vanti = __riscv_vadd_vv_i32m1(v01, v10, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vdiag, vanti, vl);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vdiff, tmp, vl);
            vint32m1_t vcnt = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_eq, vl);
            vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, __riscv_vwadd_vx_i64m2(vcnt, 0, vl), vl);

            c += (int)vl;
        }

        count += (int)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_s_x_i64m1(0, vlmax64), vlmax64));
    }

    return count;
}
