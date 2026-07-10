/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0911
 * Dataset record id: teacher::codenet_1b0e517cf1d79f0f_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b0e517cf1d79f0f_simple_seed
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
    int mini = 2147483647;
    for(int i = 0; i < n; ++i){
        int v = arr[i];
        if(v < mini) mini = v;
    }
    return mini;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int getMinM(const int *arr, int n)
{
    int mini = 2147483647;
    if (n <= 0) {
        return mini;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(mini, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
        i += (int)vl;
    }

    vint32m1_t vseed = __riscv_vmv_v_x_i32m1(mini, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vseed, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
