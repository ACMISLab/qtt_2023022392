/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6389
 * Dataset record id: teacher::codenet_a7ce2f002227f97e_simple_seed::skeleton_first_v1
 * sample_id: codenet_a7ce2f002227f97e_simple_seed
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
int simple_seed_func(int *arr, int Y, int M, int D) {
    int res = 0;
    int end = (Y % 3 == 0 || M % 2 != 0) ? 20 : 19;
    for (int dd = D; dd <= end; ++dd) {
        arr[dd] = arr[dd] + 1;
        res++;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_func(int *arr, int Y, int M, int D)
{
    int end = ((Y % 3) == 0 || (M % 2) != 0) ? 20 : 19;

    if (D > end) {
        return 0;
    }

    int n = end - D + 1;
    int *p = arr + D;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        v = __riscv_vadd_vx_i32m1(v, 1, vl);
        __riscv_vse32_v_i32m1(p + i, v, vl);
        i += (int)vl;
    }

    return n;
}
