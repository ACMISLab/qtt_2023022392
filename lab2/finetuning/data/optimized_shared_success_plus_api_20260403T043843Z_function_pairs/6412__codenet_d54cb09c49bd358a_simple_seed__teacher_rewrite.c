/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6412
 * Dataset record id: teacher::codenet_d54cb09c49bd358a_simple_seed::skeleton_first_v1
 * sample_id: codenet_d54cb09c49bd358a_simple_seed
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
void apply_row_flip(int *mat, int *col_cnt, int row_id, int c, int flip) {
    if (flip) {
        for (int i = 0; i < c; i++) {
            int idx = row_id * c + i;
            if (mat[idx]) {
                mat[idx] = 0;
                col_cnt[i]--;
            } else {
                mat[idx] = 1;
                col_cnt[i]++;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_row_flip(int *mat, int *col_cnt, int row_id, int c, int flip)
{
    if (!flip) return;
    if (c <= 0) return;

    int row_base = row_id * c;
    int *row = mat + row_base;

    size_t n = (size_t)c;
    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);

        vint32m1_t vmat = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
        vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(vmat, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(vzero, 1, mz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(row + i), vnew, vl);

        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vdelta = __riscv_vmerge_vxm_i32m1(vneg1, 1, mz, vl);
        vint32m1_t vcol = __riscv_vle32_v_i32m1((const int32_t *)(col_cnt + i), vl);
        vint32m1_t vcol2 = __riscv_vadd_vv_i32m1(vcol, vdelta, vl);
        __riscv_vse32_v_i32m1((int32_t *)(col_cnt + i), vcol2, vl);

        i += vl;
    }
}
