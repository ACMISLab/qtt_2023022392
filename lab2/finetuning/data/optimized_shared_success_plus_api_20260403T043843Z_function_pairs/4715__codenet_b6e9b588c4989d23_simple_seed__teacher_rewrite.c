/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4715
 * Dataset record id: teacher::codenet_b6e9b588c4989d23_simple_seed::grounded_direct_v1
 * sample_id: codenet_b6e9b588c4989d23_simple_seed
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
void power(int *arr, int n){
    for(int i = 0; i < n; i++){
        arr[i] = arr[i] * 10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void power(int *arr, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(arr + i, vl);
        v = __riscv_vmul_vx_i32m1(v, 10, vl);
        __riscv_vse32_v_i32m1(arr + i, v, vl);
        i += (int)vl;
    }
}
