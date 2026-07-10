/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5762
 * Dataset record id: teacher::codenet_ed9d9c490fcaaada_simple_seed::grounded_direct_v1
 * sample_id: codenet_ed9d9c490fcaaada_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int dfs_base_case(const int *cookie, int r, int c, int ans) {
    int sum = 0;
    for (int i = 0; i < c; i++) {
        int csum = 0;
        for (int j = 0; j < r; j++) {
            csum += cookie[j * c + i];
        }
        sum += (csum > (r - csum)) ? csum : (r - csum);
    }
    return (ans > sum) ? ans : sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs_base_case(const int *cookie, int r, int c, int ans)
{
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t csum_v = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; j++) {
            const int *p = cookie + (size_t)j * (size_t)c + (size_t)i;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)p, vl);
            csum_v = __riscv_vadd_vv_i32m1(csum_v, v, vl);
        }

        vint32m1_t other_v = __riscv_vrsub_vx_i32m1(csum_v, r, vl);
        vint32m1_t best_v = __riscv_vmax_vv_i32m1(csum_v, other_v, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, best_v, vl);

        i += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int sum = (int)__riscv_vmv_x_s_i32m1_i32(vs);

    return (ans > sum) ? ans : sum;
}
