/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6398
 * Dataset record id: teacher::codenet_aa63b2109c55f142_simple_seed::skeleton_first_v1
 * sample_id: codenet_aa63b2109c55f142_simple_seed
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
int column_majority_sum(int n, int m, const int b[n][m]) {
    int r = 0;
    for (int ii = 0; ii < m; ++ii) {
        int up = 0;
        for (int io = 0; io < n; ++io) {
            if (b[io][ii]) {
                ++up;
            }
        }
        r += (up > n - up) ? up : (n - up);
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(int n, int m, const int b[n][m])
{
    int r = 0;
    if (n <= 0 || m <= 0) {
        return 0;
    }

    for (int ii = 0; ii < m;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - ii));
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int io = 0; io < n; ++io) {
            const int32_t *rowp = (const int32_t *)&b[io][ii];
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_nz, vl);
            vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vl);
        }

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vdown = __riscv_vsub_vv_i32m1(vn, vcount, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcount, vdown, vl);

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);
        r += (int)__riscv_vmv_x_s_i32m1_i32(vred);
        ii += (int)vl;
    }

    return r;
}
