/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1309
 * Dataset record id: teacher::codenet_2ea38c02e8d7ebdd_simple_seed::grounded_direct_v1
 * sample_id: codenet_2ea38c02e8d7ebdd_simple_seed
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
int solve(int *arr, int n, int E) {
    int ans = E;
    for (int i = 0; i < n; ++i) {
        int x = E - arr[i];
        arr[i] = x;
        ans = (x < ans) ? x : ans;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int *arr, int n, int E)
{
    if (n <= 0)
        return E;
    int ans = E;
    size_t i = 0;
    const size_t n_u = (size_t)n;

    const size_t vl = __riscv_vsetvl_e32m1(n_u);
    const size_t limit = (n_u / vl) * vl;
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(E, vl);
    for (; i < limit; i += vl) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vx = __riscv_vrsub_vx_i32m1(va, (int32_t)E, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vx, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vx, vl);
    }
    for (; i < n_u; ++i) {
        int x = E - arr[i];
        arr[i] = x;
        if (x < ans)
            ans = x;
    }

    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, __riscv_vmv_v_x_i32m1(ans, vl), vl);
    ans = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return ans;
}
