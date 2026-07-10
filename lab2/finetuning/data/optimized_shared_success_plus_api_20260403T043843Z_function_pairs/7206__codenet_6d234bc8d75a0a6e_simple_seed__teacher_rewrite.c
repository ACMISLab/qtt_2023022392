/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7206
 * Dataset record id: teacher::codenet_6d234bc8d75a0a6e_simple_seed::skeleton_first_v1
 * sample_id: codenet_6d234bc8d75a0a6e_simple_seed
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
int parity_column_flip_cost(const int *a, const int *b, int n, int m) {
    int i, j, re = 0;
    for (i = 0; i < m; ++i) {
        int k = 0;
        for (j = 0; j < n; ++j) {
            k += (a[j * m + i] + b[j]) % 2;
        }
        re += (k < n - k) ? k : (n - k);
    }
    return re;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parity_column_flip_cost(const int *a, const int *b, int n, int m)
{
    const int32_t *ap = (const int32_t *)a;
    const int32_t *bp = (const int32_t *)b;

    int re = 0;
    const size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    const vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vl1);

    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t vk = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < n; ++j) {
            const int32_t bj = bp[j];
            vint32m1_t va = __riscv_vle32_v_i32m1(ap + (size_t)j * (size_t)m + (size_t)i, vl);
            vint32m1_t vx = __riscv_vxor_vx_i32m1(va, bj, vl);
            vint32m1_t vp = __riscv_vand_vx_i32m1(vx, 1, vl);
            vk = __riscv_vadd_vv_i32m1(vk, vp, vl);
        }
        vint32m1_t vnk = __riscv_vrsub_vx_i32m1(vk, n, vl);
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(vk, vnk, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmin, vzero1, vl);
        int32_t partial;
        __riscv_vse32_v_i32m1(&partial, vred, vl1);
        re += (int)partial;

        i += (int)vl;
    }

    return re;
}
