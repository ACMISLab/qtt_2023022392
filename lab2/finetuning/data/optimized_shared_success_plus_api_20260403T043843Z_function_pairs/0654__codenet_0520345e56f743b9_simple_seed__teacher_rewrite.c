/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0654
 * Dataset record id: teacher::codenet_0520345e56f743b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_0520345e56f743b9_simple_seed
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
int find_sum_hit(const int *arr, int n, int y, int m, int d) {
    int sum = 0;
    int ans = -1;
    for (int i = 0; i < n; ++i) {
        int j = *(arr + i);
        int k0 = (j % 2 != 0 || i % 3 == 0) ? 20 : 19;
        int hit = (i == y && j == m && d > 0 && d <= k0);
        int candidate = sum + (k0 - d + 1);
        ans = (ans < 0 && hit) ? candidate : ans;
        sum += k0;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_sum_hit(const int *arr, int n, int y, int m, int d)
{
    if (y < 0 || y >= n || d <= 0) return -1;

    int jy = arr[y];
    int k0y = (((jy & 1) != 0) || (y % 3 == 0)) ? 20 : 19;
    if (jy != m || d > k0y) return -1;

    int count_odd = 0;
    for (int i = 0; i < y;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(y - i));
        vint32m1_t vj =
            __riscv_vle32_v_i32m1((const int32_t *)(const void *)(arr + i), vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vj, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
        count_odd += (int)__riscv_vcpop_m_b32(modd, vl);

        i += (int)vl;
    }

    const int count_mult3 = (y + 2) / 3;
    int count_odd_mult3 = 0;
    for (int t = 0; t < count_mult3;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count_mult3 - t));
        const int32_t *base = (const int32_t *)(const void *)(arr + t * 3);
        vint32m1_t vj =
            __riscv_vlse32_v_i32m1(base, (ptrdiff_t)(3 * (ptrdiff_t)sizeof(int32_t)), vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vj, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
        count_odd_mult3 += (int)__riscv_vcpop_m_b32(modd, vl);

        t += (int)vl;
    }

    int count_true = count_odd + count_mult3 - count_odd_mult3;
    int sum = 19 * y + count_true;

    return sum + (k0y - d + 1);
}
