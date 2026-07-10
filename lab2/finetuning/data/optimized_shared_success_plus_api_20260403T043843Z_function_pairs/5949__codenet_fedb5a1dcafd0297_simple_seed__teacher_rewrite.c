/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5949
 * Dataset record id: teacher::codenet_fedb5a1dcafd0297_simple_seed::grounded_direct_v1
 * sample_id: codenet_fedb5a1dcafd0297_simple_seed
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
int search(const int *restrict v, int n, int in) {
    int first = -1;
    for (int i = 0; i < n; ++i) {
        int match = (v[i] == in);
        first = (first < 0 && match) ? i : first;
    }
    return first;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(const int *restrict v, int n, int in)
{
    if (n <= 0) return -1;

    const int32_t *v32 = (const int32_t *)v;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vec = __riscv_vle32_v_i32m1(v32 + i, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vec, (int32_t)in, vl);
        long pos = __riscv_vfirst_m_b32(m, vl);
        if (pos >= 0) return i + (int)pos;
        i += (int)vl;
    }
    return -1;
}
