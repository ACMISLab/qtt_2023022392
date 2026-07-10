/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5704
 * Dataset record id: teacher::codenet_e8f6fea86482e66a_simple_seed::grounded_direct_v1
 * sample_id: codenet_e8f6fea86482e66a_simple_seed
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
int finalize_columns_score(const int *arr, int r, int c, int res) {
    int num = 0;
    for (int j = 0; j < c; ++j) {
        int col_sum = 0;
        for (int i = 0; i < r; ++i) {
            col_sum += arr[i * c + j];
        }
        num += (col_sum > (r - col_sum)) ? col_sum : (r - col_sum);
    }
    return (num > res) ? num : res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int finalize_columns_score(const int *arr, int r, int c, int res)
{
    int num = 0;

    for (int j = 0; j < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < r; ++i) {
            const int32_t *base = (const int32_t *)(arr + (i * c + j));
            vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1((int32_t)r, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vsum, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsum, vother, vl);

        vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmax, vacc0, vl);
        int32_t chunk_sum = 0;
        __riscv_vse32_v_i32m1(&chunk_sum, vred, (size_t)1);
        num += (int)chunk_sum;

        j += (int)vl;
    }

    return (num > res) ? num : res;
}
