/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3533
 * Dataset record id: teacher::codenet_878a4d81b30e7f1f_simple_seed::grounded_direct_v1
 * sample_id: codenet_878a4d81b30e7f1f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int update_best_column_majority_score(const int *matrix, int rows, int cols, int best){
    int cnt = 0;
    int col = 0;
    while(col < cols){
        int sum = 0;
        int row = 0;
        while(row < rows){
            sum += *(matrix + row * cols + col);
            row++;
        }
        cnt += (sum * 2 > rows) ? sum : (rows - sum);
        col++;
    }
    return (cnt > best) ? cnt : best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_best_column_majority_score(const int *matrix, int rows, int cols, int best)
{
    if (cols <= 0) {
        return (0 > best) ? 0 : best;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int col = 0;
    while (col < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - col));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int row = 0; row < rows; ++row) {
            const int32_t *base = (const int32_t *)(matrix + (ptrdiff_t)row * (ptrdiff_t)cols + col);
            vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t vtwosum = __riscv_vadd_vv_i32m1(vsum, vsum, vl);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vtwosum, rows, vl);
        vint32m1_t vrows = __riscv_vmv_v_x_i32m1(rows, vl);
        vint32m1_t vrows_minus = __riscv_vsub_vv_i32m1(vrows, vsum, vl);
        vint32m1_t vscore = __riscv_vmerge_vvm_i32m1(vrows_minus, vsum, m, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vscore, vl);
        col += (int)vl;
    }

    vint32m1_t vreduced = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int cnt = (int)__riscv_vmv_x_s_i32m1_i32(vreduced);
    return (cnt > best) ? cnt : best;
}
