/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0861
 * Dataset record id: teacher::codenet_14dfee7b7d90eaa0_simple_seed::grounded_direct_v1
 * sample_id: codenet_14dfee7b7d90eaa0_simple_seed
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
int max_window_sum_k(const int *a, int n, int k) {
    if (a == 0 || n <= 0 || k <= 0 || k > n) return 0;
    int running = 0;
    int best = 0;
    int ready = 0;
    for (int i = 0; i < n; ++i) {
        running += a[i];
        if (i >= k) running -= a[i - k];
        if (i >= k - 1) {
            if (!ready || running > best) {
                best = running;
                ready = 1;
            }
        }
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_window_sum_k(const int *a, int n, int k)
{
    if (a == 0 || n <= 0 || k <= 0 || k > n) return 0;

    const int m = n - k + 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(INT32_MIN, vlmax);

    for (int s = 0; s < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - s));

        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        const int32_t *base = (const int32_t *)(a + s);

        for (int t = 0; t < k; ++t) {
            vint32m1_t v = __riscv_vle32_v_i32m1(base + t, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vmax = __riscv_vmax_vv_i32m1(vmax, vsum, vl);
        s += (int)vl;
    }

    vint32m1_t init = __riscv_vmv_v_x_i32m1(INT32_MIN, vlmax);
    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax, init, vlmax);
    int32_t best = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&best, red, vl1);
    return (int)best;
}
