/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2653
 * Dataset record id: teacher::codenet_616df9d31fc9980e_simple_seed::grounded_direct_v1
 * sample_id: codenet_616df9d31fc9980e_simple_seed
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
void Era(int *arr, int max){
    for(int i = 0; i <= max; ++i){
        int v = arr[i];
        arr[i] = (v != 0) && (i >= 2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Era(int *arr, int max)
{
    if (max < 0) return;

    arr[0] = 0;
    if (max < 1) return;

    arr[1] = 0;
    if (max < 2) return;

    for (int i = 2; i <= max; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i + 1));
        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(vin, 0, vl);

        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(zeros, ones, nz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vout, vl);

        i += (int)vl;
    }
}
