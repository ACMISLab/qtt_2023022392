/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6686
 * Dataset record id: teacher::codenet_268c69f424cf58fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_268c69f424cf58fd_simple_seed
 * split: val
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
void build_diff_array(const int *greatest, const int *least, int *A, int n) {
    for (int i = 0; i < n; ++i) {
        A[i + 1] = greatest[i] - least[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_diff_array(const int *greatest, const int *least, int *A, int n)
{
    if (n <= 0) {
        return;
    }

    __UINTPTR_TYPE__ out_start = (__UINTPTR_TYPE__)(A + 1);
    __UINTPTR_TYPE__ out_end = out_start + (__UINTPTR_TYPE__)(size_t)n * (__UINTPTR_TYPE__)sizeof(int);
    __UINTPTR_TYPE__ g_start = (__UINTPTR_TYPE__)greatest;
    __UINTPTR_TYPE__ g_end = g_start + (__UINTPTR_TYPE__)(size_t)n * (__UINTPTR_TYPE__)sizeof(int);
    __UINTPTR_TYPE__ l_start = (__UINTPTR_TYPE__)least;
    __UINTPTR_TYPE__ l_end = l_start + (__UINTPTR_TYPE__)(size_t)n * (__UINTPTR_TYPE__)sizeof(int);

    int overlap_g = !(out_end <= g_start || out_start >= g_end);
    int overlap_l = !(out_end <= l_start || out_start >= l_end);
    if (overlap_g || overlap_l) {
        for (int i = 0; i < n; ++i) {
            A[i + 1] = greatest[i] - least[i];
        }
        return;
    }

    const int32_t *pg = (const int32_t *)greatest;
    const int32_t *pl = (const int32_t *)least;
    int32_t *out = (int32_t *)(A + 1);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vg = __riscv_vle32_v_i32m1(pg + i, vl);
        vint32m1_t vlv = __riscv_vle32_v_i32m1(pl + i, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vg, vlv, vl);
        __riscv_vse32_v_i32m1(out + i, vdiff, vl);
        i += (int)vl;
    }
}
