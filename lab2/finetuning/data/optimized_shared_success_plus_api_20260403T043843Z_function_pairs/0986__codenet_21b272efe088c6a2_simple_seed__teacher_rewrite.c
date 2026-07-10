/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0986
 * Dataset record id: teacher::codenet_21b272efe088c6a2_simple_seed::grounded_direct_v1
 * sample_id: codenet_21b272efe088c6a2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int check(const int *restrict a, int n, int p) {
    int idx = -1;
    for (int i = 0; i < n; ++i) {
        int take = (idx == -1 && a[i] == p);
        idx = take ? i : idx;
    }
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(const int *restrict a, int n, int p)
{
    if (n <= 0) return -1;

    size_t i = 0;
    const size_t N = (size_t)n;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m1(N - i);
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(va, p, vl);

        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            return (int)(i + (size_t)first);
        }

        i += vl;
    }
    return -1;
}
