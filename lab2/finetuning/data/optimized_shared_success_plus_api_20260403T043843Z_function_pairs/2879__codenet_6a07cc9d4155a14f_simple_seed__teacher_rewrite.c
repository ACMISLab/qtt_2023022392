/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2879
 * Dataset record id: teacher::codenet_6a07cc9d4155a14f_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a07cc9d4155a14f_simple_seed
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
void maketbl(int *p, int maxn) {
    for (int i = 0; i < maxn; ++i) {
        p[i] = (i < 2) ? 1 : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void maketbl(int *p, int maxn)
{
    if (maxn <= 0) return;

    p[0] = 1;
    if (maxn > 1) p[1] = 1;

    int i = (maxn < 2) ? maxn : 2;
    int32_t *dst = (int32_t *)p + i;
    int remaining = maxn - i;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst, vz, vl);
        dst += vl;
        remaining -= (int)vl;
    }
}
