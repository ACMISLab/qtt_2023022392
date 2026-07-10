/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5353
 * Dataset record id: teacher::codenet_d508936bce78204b_simple_seed::grounded_direct_v1
 * sample_id: codenet_d508936bce78204b_simple_seed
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
void solve_simple_seed(int *A, const int *greatest, const int *least, int a, int n) {
    A[0] = a;
    for (int i = 0; i < n; ++i) {
        A[i + 1] = greatest[i] - least[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve_simple_seed(int *A, const int *greatest, const int *least, int a, int n)
{
    A[0] = a;
    if (n <= 0) return;

    int *out = A + 1;
    uintptr_t out_b = (uintptr_t)out;
    uintptr_t out_e = out_b + (uintptr_t)n * sizeof(int);
    uintptr_t g_b = (uintptr_t)greatest;
    uintptr_t g_e = g_b + (uintptr_t)n * sizeof(int);
    uintptr_t l_b = (uintptr_t)least;
    uintptr_t l_e = l_b + (uintptr_t)n * sizeof(int);

    if (!((out_e <= g_b) || (g_e <= out_b)) || !((out_e <= l_b) || (l_e <= out_b))) {
        for (int i = 0; i < n; ++i) out[i] = greatest[i] - least[i];
        return;
    }

    int i = 0;
    int32_t *pout = (int32_t *)out;
    const int32_t *pg = (const int32_t *)greatest;
    const int32_t *pl = (const int32_t *)least;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vg = __riscv_vle32_v_i32m8(pg + i, vl);
        vint32m8_t vlst = __riscv_vle32_v_i32m8(pl + i, vl);
        vint32m8_t vres = __riscv_vsub_vv_i32m8(vg, vlst, vl);
        __riscv_vse32_v_i32m8(pout + i, vres, vl);
        i += (int)vl;
    }
}
