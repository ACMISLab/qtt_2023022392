/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5815
 * Dataset record id: teacher::codenet_f348e1c55da8d935_variant_a::grounded_direct_v1
 * sample_id: codenet_f348e1c55da8d935_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int find_first_divisible_multiple(const int *arr, int n, int x, int y) {
    int i;
    if (arr == 0 || n <= 0 || y <= 0) {
        return 0;
    }
    for (i = 1; i <= y && i <= n; i++) {
        if (*(arr + (i - 1)) > 0 && (x * i) % y == 0) {
            return x * i;
        }
    }
    return x * y;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_first_divisible_multiple(const int *arr, int n, int x, int y)
{
    if (arr == 0 || n <= 0 || y <= 0) {
        return 0;
    }

    int limit = (y < n) ? y : n;
    if (x == 0) {
        return 0;
    }

    long long ax = (long long)x;
    if (ax < 0) {
        ax = -ax;
    }

    long long a = ax;
    long long b = (long long)y;
    while (b != 0) {
        long long t = a % b;
        a = b;
        b = t;
    }

    int k = y / (int)a;
    int count = limit / k;
    if (count <= 0) {
        return x * y;
    }

    const int32_t *base = (const int32_t *)arr + (k - 1);
    const ptrdiff_t stride = (ptrdiff_t)((size_t)k * sizeof(int32_t));

    size_t m = 0;
    while (m < (size_t)count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)count - m);
        const int32_t *p = base + (ptrdiff_t)(m * (size_t)k);

        vint32m1_t v = __riscv_vlse32_v_i32m1(p, stride, vl);
        vbool32_t mp = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        long first = __riscv_vfirst_m_b32(mp, vl);
        if (first >= 0) {
            int i_val = (int)((m + (size_t)first + 1) * (size_t)k);
            return x * i_val;
        }

        m += vl;
    }

    return x * y;
}
