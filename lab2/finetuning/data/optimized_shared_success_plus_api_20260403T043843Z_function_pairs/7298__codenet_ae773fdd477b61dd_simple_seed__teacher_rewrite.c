/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7298
 * Dataset record id: teacher::codenet_ae773fdd477b61dd_simple_seed::grounded_direct_v1
 * sample_id: codenet_ae773fdd477b61dd_simple_seed
 * split: test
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
int next(const int *src, int *dst, int n, int l) {
    int i = 0;
    while (i < n) {
        dst[i] = src[i] + l;
        ++i;
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int next(const int *src, int *dst, int n, int l)
{
    if (n <= 0) {
        return n;
    }

    const int32_t *ps = (const int32_t *)src;
    int32_t *pd = (int32_t *)dst;
    size_t i = 0;
    size_t nn = (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32m4(nn - i);
        vint32m4_t vsrc = __riscv_vle32_v_i32m4(ps, vl);
        vint32m4_t vdst = __riscv_vadd_vx_i32m4(vsrc, (int32_t)l, vl);
        __riscv_vse32_v_i32m4(pd, vdst, vl);
        ps += vl;
        pd += vl;
        i += vl;
    }
    return n;
}
