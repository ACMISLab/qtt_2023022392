/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0950
 * Dataset record id: teacher::codenet_1de046c2844e4868_simple_seed::grounded_direct_v1
 * sample_id: codenet_1de046c2844e4868_simple_seed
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
int cmax(int n, int s[200]) {
    if (n <= 0) return 0;
    int max = s[0];
    for (int i = 1; i < n; ++i) {
        int v = s[i];
        max = (v > max) ? v : max;
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cmax(int n, int s[200])
{
    if (n <= 0) return 0;

    int32_t maxv = (int32_t)s[0];
    if (n == 1) return (int)maxv;

    int i = 1;
    size_t vl0 = __riscv_vsetvl_e32m1((size_t)(n - i));
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(maxv, vl0);

    for (; (size_t)(n - i) >= vl0; i += (int)vl0) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(s + i), vl0);
        vmax = __riscv_vmax_vv_i32m1(vmax, v, vl0);
    }

    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(s + i), vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, v, vl);
    }

    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax, vmax, vl0);
    maxv = __riscv_vmv_x_s_i32m1_i32(red);
    return (int)maxv;
}
