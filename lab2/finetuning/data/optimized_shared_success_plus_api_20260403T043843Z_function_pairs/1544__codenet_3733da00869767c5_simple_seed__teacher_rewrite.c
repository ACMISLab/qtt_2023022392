/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1544
 * Dataset record id: teacher::codenet_3733da00869767c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_3733da00869767c5_simple_seed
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
void rt(const int *arr, int *out, int n, int pow) {
    int i = 0;
    while (i < n) {
        out[i] = arr[i] * pow;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rt(const int *arr, int *out, int n, int pow)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vc = __riscv_vmul_vx_i32m1(va, (int32_t)pow, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vc, vl);
        i += (int)vl;
    }
}
