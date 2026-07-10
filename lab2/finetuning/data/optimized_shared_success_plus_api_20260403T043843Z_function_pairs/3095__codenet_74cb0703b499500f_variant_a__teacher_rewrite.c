/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3095
 * Dataset record id: teacher::codenet_74cb0703b499500f_variant_a::grounded_direct_v1
 * sample_id: codenet_74cb0703b499500f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int remax(int *a, int q, int N){
    int max = 0;
    int found = 0;
    for (int t = 0; t < N; t++) {
        if (t == q) {
            continue;
        }
        int v = *(a + t);
        if (!found || v > max) {
            max = v;
            found = 1;
        }
    }
    return found ? max : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int remax(int *a, int q, int N)
{
    if (N <= 0) {
        return 0;
    }

    int skip = (q >= 0 && q < N) ? q : -1;
    int kept = N - (skip >= 0 ? 1 : 0);
    if (kept <= 0) {
        return 0;
    }

    const int32_t neg_inf = (int32_t)(-2147483647 - 1);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)kept);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);

    int end0 = (skip >= 0) ? skip : N;
    for (int i = 0; i < end0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end0 - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, v, vl);
        i += (int)vl;
    }

    if (skip >= 0) {
        for (int i = skip + 1; i < N; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, v, vl);
            i += (int)vl;
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(neg_inf, 1);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, 1);
    return (int)out[0];
}
