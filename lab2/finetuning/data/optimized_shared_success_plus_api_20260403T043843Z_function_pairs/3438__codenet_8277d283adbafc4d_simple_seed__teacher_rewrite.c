/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3438
 * Dataset record id: teacher::codenet_8277d283adbafc4d_simple_seed::grounded_direct_v1
 * sample_id: codenet_8277d283adbafc4d_simple_seed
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
int max_k_sum(const int *arr, int n, int k) {
    int i;
    int current = 0;
    int best = 0;
    int ready = 0;

    if (k <= 0 || k > n) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        current += arr[i];
        if (i >= k) {
            current -= arr[i - k];
        }
        if (i >= k - 1 && (!ready || current > best)) {
            best = current;
            ready = 1;
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_k_sum(const int *arr, int n, int k)
{
    if (k <= 0 || k > n) {
        return 0;
    }

    int32_t prefix[n + 1];
    prefix[0] = 0;
    int32_t running = 0;
    for (int i = 0; i < n; ++i) {
        running = (int32_t)(running + (int32_t)arr[i]);
        prefix[i + 1] = running;
    }

    int m = n - k + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);

    int j = 0;
    size_t vl = vlmax;
    vint32m1_t vhi = __riscv_vle32_v_i32m1(prefix + k, vl);
    vint32m1_t vlo = __riscv_vle32_v_i32m1(prefix, vl);
    vint32m1_t vmaxv =
        __riscv_vadd_vv_i32m1(vhi, __riscv_vmul_vx_i32m1(vlo, (int32_t)-1, vl), vl);
    j += (int)vl;

    while (j < m) {
        vl = __riscv_vsetvl_e32m1((size_t)(m - j));
        vhi = __riscv_vle32_v_i32m1(prefix + j + k, vl);
        vlo = __riscv_vle32_v_i32m1(prefix + j, vl);
        vint32m1_t vs =
            __riscv_vadd_vv_i32m1(vhi, __riscv_vmul_vx_i32m1(vlo, (int32_t)-1, vl), vl);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vs, vl);
        j += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(prefix[k], vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vinit, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, 1);
    return (int)out[0];
}
