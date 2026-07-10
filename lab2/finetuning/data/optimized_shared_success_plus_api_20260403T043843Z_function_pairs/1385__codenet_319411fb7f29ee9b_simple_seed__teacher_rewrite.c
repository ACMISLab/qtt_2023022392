/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1385
 * Dataset record id: teacher::codenet_319411fb7f29ee9b_simple_seed::grounded_direct_v1
 * sample_id: codenet_319411fb7f29ee9b_simple_seed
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
long long int maxmin(const long long int *a, long long int l) {
    if (l <= 0) {
        return 0;
    }
    long long int i = 1;
    long long int maxv = a[0];
    long long int minv = a[0];
    while (i < l) {
        long long int v = *(a + i);
        maxv = v > maxv ? v : maxv;
        minv = v < minv ? v : minv;
        i++;
    }
    return maxv - minv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long maxmin(const long long int *a, long long int l)
{
    if (l <= 0) {
        return 0;
    }

    long long int maxv = a[0];
    long long int minv = a[0];

    if (l <= 1) {
        return 0;
    }

    long long int i = 1;
    const int64_t *pa = (const int64_t *)a;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)(l - i));
    vint64m1_t vmax = __riscv_vmv_v_x_i64m1((int64_t)maxv, vlmax);
    vint64m1_t vmin = __riscv_vmv_v_x_i64m1((int64_t)minv, vlmax);

    for (; i + (long long int)vlmax <= l; i += (long long int)vlmax) {
        vint64m1_t v = __riscv_vle64_v_i64m1(pa + i, vlmax);
        vmax = __riscv_vmax_vv_i64m1(vmax, v, vlmax);
        vmin = __riscv_vmin_vv_i64m1(vmin, v, vlmax);
    }

    vint64m1_t vmax_red = __riscv_vredmax_vs_i64m1_i64m1(vmax, vmax, vlmax);
    vint64m1_t vmin_red = __riscv_vredmin_vs_i64m1_i64m1(vmin, vmin, vlmax);
    maxv = (long long int)__riscv_vmv_x_s_i64m1_i64(vmax_red);
    minv = (long long int)__riscv_vmv_x_s_i64m1_i64(vmin_red);

    for (; i < l; ++i) {
        long long int x = a[i];
        maxv = x > maxv ? x : maxv;
        minv = x < minv ? x : minv;
    }

    return (long long)(maxv - minv);
}
