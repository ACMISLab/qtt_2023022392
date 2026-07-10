/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7187
 * Dataset record id: teacher::codenet_9dff09ed42f66acd_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9dff09ed42f66acd_simple_seed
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
long long int maxmin(const long long int *arr, long long int l){
    if (l <= 0) return 0;
    long long int mi = arr[0];
    long long int ma = arr[0];
    for (long long int i = 1; i < l; ++i) {
        long long int v = arr[i];
        if (v < mi) mi = v;
        if (v > ma) ma = v;
    }
    return ma - mi;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long maxmin(const long long int *arr, long long int l)
{
    if (l <= 0) return 0;

    const size_t n = (size_t)l;

    size_t vlmax = __riscv_vsetvl_e64m1(n);
    vint64m1_t vminv = __riscv_vle64_v_i64m1((const int64_t *)arr, vlmax);
    vint64m1_t vmaxv = vminv;

    size_t i = vlmax;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - i);
        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(arr + i), vl);
        vminv = __riscv_vmin_vv_i64m1(vminv, v, vl);
        vmaxv = __riscv_vmax_vv_i64m1(vmaxv, v, vl);
        i += vl;
    }

    (void)__riscv_vsetvl_e64m1(vlmax);
    const int64_t init_min = (int64_t)0x7fffffffffffffffLL;
    const int64_t init_max = (int64_t)(-0x7fffffffffffffffLL - 1);
    vint64m1_t vmi = __riscv_vredmin_vs_i64m1_i64m1(vminv, __riscv_vmv_v_x_i64m1(init_min, vlmax), vlmax);
    vint64m1_t vma = __riscv_vredmax_vs_i64m1_i64m1(vmaxv, __riscv_vmv_v_x_i64m1(init_max, vlmax), vlmax);
    long long int mi = (long long int)__riscv_vmv_x_s_i64m1_i64(vmi);
    long long int ma = (long long int)__riscv_vmv_x_s_i64m1_i64(vma);
    return ma - mi;
}
