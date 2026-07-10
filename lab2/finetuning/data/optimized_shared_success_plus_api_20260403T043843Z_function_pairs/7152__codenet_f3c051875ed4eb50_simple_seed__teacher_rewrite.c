/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7152
 * Dataset record id: teacher::codenet_f3c051875ed4eb50_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3c051875ed4eb50_simple_seed
 * split: val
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
void add_arith_progression(int *arr, int n, int a, int d) {
    int count = 0;
    while (count < n) {
        int sum = a + count * d;
        arr[count] = arr[count] + sum;
        count++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void add_arith_progression(int *arr, int n, int a, int d)
{
    int i = 0;
    int32_t *base = (int32_t *)arr;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v_arr = __riscv_vle32_v_i32m1(base + i, vl);
        vuint32m1_t uidx = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)i, vl);
        vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(uidx);
        vint32m1_t v_sum = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(idx, (int32_t)d, vl), (int32_t)a, vl);
        vint32m1_t v_out = __riscv_vadd_vv_i32m1(v_arr, v_sum, vl);
        __riscv_vse32_v_i32m1(base + i, v_out, vl);

        i += (int)vl;
    }
}
