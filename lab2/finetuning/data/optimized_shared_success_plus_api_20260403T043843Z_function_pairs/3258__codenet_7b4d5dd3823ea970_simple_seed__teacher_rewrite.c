/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3258
 * Dataset record id: teacher::codenet_7b4d5dd3823ea970_simple_seed::grounded_direct_v1
 * sample_id: codenet_7b4d5dd3823ea970_simple_seed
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
int f(int p, int l, int *a) {
    if (l <= 0 || a == 0) return 0;
    int maxv = 0;
    int minv = 9;
    for (int i = 0; i < l; ++i) {
        int d = p % 10;
        if (d < 0) d = -d;
        if (d > maxv) maxv = d;
        if (d < minv) minv = d;
        a[i] = d;
        p /= 10;
    }
    return maxv - minv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int f(int p, int l, int *a)
{
    if (l <= 0 || a == 0) return 0;

    int maxv = 0;
    int minv = 9;
    int limit = l < 10 ? l : 10;

    for (int i = 0; i < limit; ++i) {
        int d = p % 10;
        if (d < 0) d = -d;
        if (d > maxv) maxv = d;
        if (d < minv) minv = d;
        a[i] = d;
        p /= 10;
    }

    if (l > limit) {
        int32_t *ap = (int32_t *)a + limit;
        for (int i = 0, n = l - limit; n > 0; ) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)n);
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(ap + i, vz, vl);
            i += (int)vl;
            n -= (int)vl;
        }
        return maxv;
    }
    return maxv - minv;
}
