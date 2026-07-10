/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6875
 * Dataset record id: teacher::codenet_7035de62b2ee6432_simple_seed::grounded_direct_v1
 * sample_id: codenet_7035de62b2ee6432_simple_seed
 * split: val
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
int checker(const int *restrict ai, int j) {
    int flag = -1;
    for (int i = 0; i < j; ++i) {
        flag = (flag == -1 && ai[i] == ai[j]) ? i : flag;
    }
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int checker(const int *restrict ai, int j)
{
    if (j <= 0) {
        return -1;
    }

    const int key = ai[j];

    for (int i = 0; i < j; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(j - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(ai + i), vl);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)key, vl);
        long k = __riscv_vfirst_m_b32(m, vl);
        if (k >= 0) {
            return i + (int)k;
        }
        i += (int)vl;
    }

    return -1;
}
