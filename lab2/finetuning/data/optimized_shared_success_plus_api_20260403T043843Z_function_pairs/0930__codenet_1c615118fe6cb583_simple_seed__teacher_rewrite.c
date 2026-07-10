/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0930
 * Dataset record id: teacher::codenet_1c615118fe6cb583_simple_seed::grounded_direct_v1
 * sample_id: codenet_1c615118fe6cb583_simple_seed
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
int check(const int *restrict a, int until) {
    if (until <= 0) {
        return -1;
    }

    int key = a[until];
    int idx = -1;
    for (int i = 0; i < until; ++i) {
        int match = (a[i] == key);
        int take = (idx < 0) & match;
        idx = take ? i : idx;
    }
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(const int *restrict a, int until)
{
    if (until <= 0) {
        return -1;
    }

    const int32_t key = (int32_t)a[until];
    int i = 0;

    while (i < until) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(until - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(va, key, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            return i + (int)first;
        }
        i += (int)vl;
    }

    return -1;
}
