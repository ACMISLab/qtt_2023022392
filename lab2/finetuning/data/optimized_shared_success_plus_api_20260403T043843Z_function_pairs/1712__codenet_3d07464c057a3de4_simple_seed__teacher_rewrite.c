/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1712
 * Dataset record id: teacher::codenet_3d07464c057a3de4_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d07464c057a3de4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void mark_row_runs5(int p_row[restrict static 5]) {
    for (int j = 0; j < 5; ++j) {
        int num = p_row[j];
        int nj = j;
        int active = (num != -1);

        for (int k = j + 1; k < 5; ++k) {
            int same = active && (num == p_row[k]);
            nj = same ? k : nj;
            active = same;
        }

        int mark = (num != -1) && (nj - j + 1 >= 3);
        for (int k = j; k <= nj; ++k) {
            p_row[k] = mark ? -1 : p_row[k];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_row_runs5(int p_row[restrict static 5])
{
    for (int j = 0; j < 5; ++j) {
        int num = p_row[j];
        int nj = j;
        int active = (num != -1);

        for (int k = j + 1; k < 5; ++k) {
            int same = active && (num == p_row[k]);
            nj = same ? k : nj;
            active = same;
        }

        int mark = (num != -1) && (nj - j + 1 >= 3);

        if (mark) {
            int k = j;
            int remaining = nj - j + 1;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                int32_t *base = (int32_t *)(p_row + k);
                vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
                __riscv_vse32_v_i32m1(base, v, vl);
                k += (int)vl;
                remaining -= (int)vl;
            }
        }
    }
}
