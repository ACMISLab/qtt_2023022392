/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1567
 * Dataset record id: teacher::codenet_37d84d756689ac26_simple_seed::grounded_direct_v1
 * sample_id: codenet_37d84d756689ac26_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int evaluate_subset_score(const int *one, const int *mat, int m, int n, int mask)
{
    int cnt = 0;
    for (int k = 0; k < n; ++k) {
        int v = one[k];
        for (int j = 0; j < m; ++j) {
            if ((mask >> j) & 1) {
                v += mat[j * n + k] ? -1 : 1;
            }
        }
        cnt += (v > m - v) ? v : (m - v);
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_subset_score(const int *one, const int *mat, int m, int n, int mask)
{
    int row_offsets[(m > 0) ? m : 1];
    int selected_count = 0;
    for (int j = 0; j < m; ++j) {
        if ((mask >> j) & 1) {
            row_offsets[selected_count++] = j * n;
        }
    }

    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(one + k), vl);
        v = __riscv_vadd_vx_i32m1(v, (int32_t)selected_count, vl);

        for (int r = 0; r < selected_count; ++r) {
            const int *base = mat + row_offsets[r] + k;
            const vint32m1_t vmat = __riscv_vle32_v_i32m1((const int32_t *)base, vl);
            const vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vmat, 0, vl);
            v = __riscv_vadd_vx_i32m1_m(mnz, v, (int32_t)-2, vl);
        }

        const vint32m1_t vm = __riscv_vmv_v_x_i32m1(m, vl);
        const vint32m1_t mv = __riscv_vsub_vv_i32m1(vm, v, vl);
        const vint32m1_t vmax = __riscv_vmax_vv_i32m1(v, mv, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vl);

        k += (int)vl;
    }

    const vint32m1_t vcnt = __riscv_vredsum_vs_i32m1_i32m1(
        vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t cnt = 0;
    __riscv_vse32_v_i32m1(&cnt, vcnt, 1);
    return (int)cnt;
}
