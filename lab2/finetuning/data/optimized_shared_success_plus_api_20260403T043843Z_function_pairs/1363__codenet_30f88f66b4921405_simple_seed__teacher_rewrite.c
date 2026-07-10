/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1363
 * Dataset record id: teacher::codenet_30f88f66b4921405_simple_seed::grounded_direct_v1
 * sample_id: codenet_30f88f66b4921405_simple_seed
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
void update_best_score_if_complete(int x, int n, int m, const int *s, int *ans)
{
    if (x != n) {
        return;
    }

    int sum = 0;
    for (int j = 0; j < m; ++j) {
        int ones = 0;
        for (int i = 0; i < n; ++i) {
            if (s[i * m + j] != 0) {
                ++ones;
            }
        }
        int zeros = n - ones;
        sum += (ones > zeros) ? ones : zeros;
    }

    if (sum > *ans) {
        *ans = sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_best_score_if_complete(int x, int n, int m, const int *s, int *ans)
{
    if (x != n) {
        return;
    }

    int sum = 0;

    for (int j = 0; j < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < n; ++i) {
            const int32_t *rowp = (const int32_t *)(s + (ptrdiff_t)i * (ptrdiff_t)m + (ptrdiff_t)j);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vl);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, nz, vl);
            vcount = __riscv_vadd_vv_i32m1(vcount, inc, vl);
        }

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vzeros = __riscv_vsub_vv_i32m1(vn, vcount, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcount, vzeros, vl);

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);
        sum += __riscv_vmv_x_s_i32m1_i32(vred);

        j += (int)vl;
    }

    if (sum > *ans) {
        *ans = sum;
    }
}
