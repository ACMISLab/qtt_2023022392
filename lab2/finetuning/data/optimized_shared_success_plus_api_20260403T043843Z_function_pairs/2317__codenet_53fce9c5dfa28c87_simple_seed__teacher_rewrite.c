/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2317
 * Dataset record id: teacher::codenet_53fce9c5dfa28c87_simple_seed::grounded_direct_v1
 * sample_id: codenet_53fce9c5dfa28c87_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int accumulate_column_majority(const int *map, int row, int col) {
    int sum = 0;
    for (int i = 0; i < col; ++i) {
        int tmp = 0;
        for (int j = 0; j < row; ++j) {
            tmp += map[j * col + i];
        }
        tmp = tmp > row - tmp ? tmp : row - tmp;
        sum += tmp;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_column_majority(const int *map, int row, int col)
{
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;
    const int32_t *map32 = (const int32_t *)map;

    for (int i = 0; i < col; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(col - i));

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        const int32_t *ptr = map32 + i;
        for (int j = 0; j < row; ++j) {
            vint32m1_t vrow = __riscv_vle32_v_i32m1(ptr, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
            ptr += col;
        }

        vint32m1_t vrow_cnt = __riscv_vmv_v_x_i32m1(row, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vrow_cnt, vacc, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vacc, vother, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
