/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3855
 * Dataset record id: teacher::codenet_93915c1a7587f758_variant_b::grounded_direct_v1
 * sample_id: codenet_93915c1a7587f758_variant_b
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
int count_neighbor_value_matches(int rows, int cols, const int a[rows][cols], const int b[rows][cols]) {
    int total = 0;
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int v = a[i][j];
            int r_begin = (i > 0) ? (i - 1) : i;
            int r_end = (i + 1 < rows) ? (i + 1) : i;
            int c_begin = (j > 0) ? (j - 1) : j;
            int c_end = (j + 1 < cols) ? (j + 1) : j;

            for (int r = r_begin; r <= r_end; ++r) {
                for (int c = c_begin; c <= c_end; ++c) {
                    if ((r != i || c != j) && v == b[r][c]) {
                        ++total;
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighbor_value_matches(int rows, int cols, const int a[rows][cols], const int b[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    unsigned long vlmax = __riscv_vsetvl_e32m1((unsigned long)cols);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < rows; ++i) {
        const int *a_row = a[i];

        for (int dr = -1; dr <= 1; ++dr) {
            int r = i + dr;
            if ((unsigned)r >= (unsigned)rows) {
                continue;
            }
            const int *b_row = b[r];

            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) {
                    continue;
                }

                int j_begin = (dc < 0) ? -dc : 0;
                int j_end = (dc > 0) ? (cols - dc) : cols;

                for (int j = j_begin; j < j_end; ) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(j_end - j));
                    const vint32m1_t va = __riscv_vle32_v_i32m1(a_row + j, vl);
                    const vint32m1_t vb = __riscv_vle32_v_i32m1(b_row + j + dc, vl);

                    const vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    const vint32m1_t vadd = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);

                    j += (int)vl;
                }
            }
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
