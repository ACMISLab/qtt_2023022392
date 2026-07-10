/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4559
 * Dataset record id: teacher::codenet_b021b5adbec602e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_b021b5adbec602e5_simple_seed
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
int getMinM(const int *arr, int n){
    if (n <= 0) return 0;
    int mini = arr[0];
    for (int i = 1; i < n; ++i){
        if (arr[i] < mini) mini = arr[i];
    }
    return mini;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int getMinM(const int *arr, int n)
{
    if (n <= 0) return 0;

    int mini = arr[0];

    if (n == 1) return mini;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)mini, vlmax);

    int i = 1;
    while ((size_t)(n - i) >= vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vlmax);
        vmin = __riscv_vmin_vv_i32m1(vmin, v, vlmax);
        i += (int)vlmax;
    }

    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)mini, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
