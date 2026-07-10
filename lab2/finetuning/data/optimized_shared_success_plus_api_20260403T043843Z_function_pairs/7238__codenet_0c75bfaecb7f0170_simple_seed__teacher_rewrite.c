/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7238
 * Dataset record id: teacher::codenet_0c75bfaecb7f0170_simple_seed::grounded_direct_v1
 * sample_id: codenet_0c75bfaecb7f0170_simple_seed
 * split: test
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
void dfs(int row_id, int flip, int r, int c, const int *col_cnt, int *result) {
    (void)flip;
    if (row_id != r) return;

    int res = 0;
    for (int i = 0; i < c; i++) {
        int a = col_cnt[i];
        int b = r - a;
        res += (a > b) ? a : b;
    }

    if (res > *result) *result = res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int row_id, int flip, int r, int c, const int *col_cnt, int *result)
{
    (void)flip;
    if (row_id != r) return;

    if (c <= 0) return;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        const vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(col_cnt + i), vl);
        const vint32m1_t vb = __riscv_vrsub_vx_i32m1(va, r, vl);
        const vint32m1_t vmax = __riscv_vmax_vv_i32m1(va, vb, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmax, vl);
        i += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t res32 = 0;
    __riscv_vse32_v_i32m1(&res32, vsum, 1);
    const int res = (int)res32;

    if (res > *result) *result = res;
}
