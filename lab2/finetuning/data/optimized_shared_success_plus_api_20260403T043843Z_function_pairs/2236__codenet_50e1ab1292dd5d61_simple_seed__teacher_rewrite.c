/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2236
 * Dataset record id: teacher::codenet_50e1ab1292dd5d61_simple_seed::grounded_direct_v1
 * sample_id: codenet_50e1ab1292dd5d61_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void fill_columns_by_row_mask(int R, int C, const int gyou[R], int d[R][C]) {
    for (int j = 0; j < C; j++) {
        int sum = 0;
        for (int i = 0; i < R; i++) {
            if (gyou[i]) {
                if (d[i][j] == 0) {
                    sum++;
                }
            } else {
                sum += d[i][j];
            }
        }
        if (sum > R / 2) {
            for (int i = 0; i < R; i++) {
                d[i][j] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_columns_by_row_mask(int R, int C, const int gyou[R], int d[R][C])
{
    int32_t thr = (int32_t)(R / 2);
    for (int j = 0; j < C; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
        vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t zerov = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < R; i++) {
            const int32_t *rowp = (const int32_t *)(d[i] + j);
            vint32m1_t dv = __riscv_vle32_v_i32m1(rowp, vl);
            if (gyou[i]) {
                vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(dv, 0, vl);
                vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zerov, 1, mz, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, inc, vl);
            } else {
                sumv = __riscv_vadd_vv_i32m1(sumv, dv, vl);
            }
        }

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(sumv, thr, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        for (int i = 0; i < R; i++) {
            int32_t *rowp = (int32_t *)(d[i] + j);
            __riscv_vse32_v_i32m1_m(mgt, rowp, vone, vl);
        }

        j += (int)vl;
    }
}
