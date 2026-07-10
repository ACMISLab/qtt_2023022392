/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0808
 * Dataset record id: teacher::codenet_11ae6ca09d6dfcc4_simple_seed::grounded_direct_v1
 * sample_id: codenet_11ae6ca09d6dfcc4_simple_seed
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
int update_cnt_by_column_majority(const int *map, int row, int col, int cnt)
{
    int sum = 0;
    for (int c = 0; c < col; ++c) {
        int ones = 0;
        for (int r = 0; r < row; ++r) {
            ones += map[r * col + c];
        }
        int zeros = row - ones;
        sum += (ones > zeros) ? ones : zeros;
    }
    return (cnt > sum) ? cnt : sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_cnt_by_column_majority(const int *map, int row, int col, int cnt)
{
    if (col <= 0 || row <= 0) {
        return (cnt > 0) ? cnt : 0;
    }

    const int32_t *map32 = (const int32_t *)map;
    size_t col_sz = (size_t)col;

    size_t vlmax = __riscv_vsetvl_e32m1(col_sz);
    int vlmax_i = (int)vlmax;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int c = 0;
    while (c + vlmax_i <= col) {
        size_t vl = vlmax;
        vint32m1_t vones = __riscv_vmv_v_x_i32m1(0, vl);

        for (int r = 0; r < row; ++r) {
            const int32_t *base = map32 + (size_t)r * col_sz + (size_t)c;
            vint32m1_t vrow = __riscv_vle32_v_i32m1(base, vl);
            vones = __riscv_vadd_vv_i32m1(vones, vrow, vl);
        }

        vint32m1_t vrowcnt = __riscv_vmv_v_x_i32m1(row, vl);
        vint32m1_t vzeros = __riscv_vsub_vv_i32m1(vrowcnt, vones, vl);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vones, vzeros, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vmaj, vl);
        c += vlmax_i;
    }

    if (c < col) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(col - c));
        vint32m1_t vones = __riscv_vmv_v_x_i32m1(0, vl);

        for (int r = 0; r < row; ++r) {
            const int32_t *base = map32 + (size_t)r * col_sz + (size_t)c;
            vint32m1_t vrow = __riscv_vle32_v_i32m1(base, vl);
            vones = __riscv_vadd_vv_i32m1(vones, vrow, vl);
        }

        vint32m1_t vrowcnt = __riscv_vmv_v_x_i32m1(row, vl);
        vint32m1_t vzeros = __riscv_vsub_vv_i32m1(vrowcnt, vones, vl);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vones, vzeros, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmaj, vl);
    }

    {
        size_t vl = __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vl);

        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, red, 1);

        int sum_i = (int)sum;
        return (cnt > sum_i) ? cnt : sum_i;
    }
}
