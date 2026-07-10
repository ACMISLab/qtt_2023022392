/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0965
 * Dataset record id: teacher::codenet_1f8790a4e2222305_simple_seed::grounded_direct_v1
 * sample_id: codenet_1f8790a4e2222305_simple_seed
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
int func(int n, const int *P, int *DP) {
    int min_t = n;
    for (int t = 1; t <= n; ++t) {
        int temp = DP[n - t] + P[t];
        min_t = temp < min_t ? temp : min_t;
    }
    DP[n] = min_t;
    return DP[n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int func(int n, const int *P, int *DP)
{
    int min_t = n;
    if (n > 0) {
        const int32_t *p32 = (const int32_t *)P;
        const int32_t *dp32 = (const int32_t *)DP;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)min_t, vlmax);

        int t = 1;
        while (t <= n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - t + 1));

            const int32_t *dp_base = dp32 + (n - t);
            vint32m1_t vdp = __riscv_vlse32_v_i32m1(dp_base, -(ptrdiff_t)sizeof(int32_t), vl);
            vint32m1_t vp = __riscv_vle32_v_i32m1(p32 + t, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdp, vp, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, vsum, vl);

            t += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)min_t, vlmax);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
        int32_t out;
        __riscv_vse32_v_i32m1(&out, vred, 1);
        min_t = (int)out;
    }

    DP[n] = min_t;
    return DP[n];
}
