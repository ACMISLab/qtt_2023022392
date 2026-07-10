/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2825
 * Dataset record id: teacher::codenet_67cc056e25bf7d9f_simple_seed::grounded_direct_v1
 * sample_id: codenet_67cc056e25bf7d9f_simple_seed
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
void Eratosthenes(int N, int *arr) {
    for (int i = 0; i <= N; ++i) {
        arr[i] = (i >= 2) ? 1 : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Eratosthenes(int N, int *arr)
{
    if (N < 0) return;

    arr[0] = 0;
    if (N < 1) return;
    arr[1] = 0;
    if (N < 2) return;

    int i = 2;
    while (i <= N) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i + 1));
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)arr + i, v1, vl);
        i += (int)vl;
    }
}
