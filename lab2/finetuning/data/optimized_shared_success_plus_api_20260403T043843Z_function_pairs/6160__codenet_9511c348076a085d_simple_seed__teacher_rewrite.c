/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6160
 * Dataset record id: teacher::codenet_9511c348076a085d_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9511c348076a085d_simple_seed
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
void update_res_if_done(int id, int n, int m, const int *A, int *res) {
    if (id != n) {
        return;
    }

    int cnt = 0;
    for (int j = 0; j < m; ++j) {
        int tmp = 0;
        for (int i = 0; i < n; ++i) {
            if (A[i * m + j] == 0) {
                ++tmp;
            }
        }
        int other = n - tmp;
        cnt += (tmp > other) ? tmp : other;
    }

    if (cnt > *res) {
        *res = cnt;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_res_if_done(int id, int n, int m, const int *A, int *res)
{
    if (id != n) {
        return;
    }

    int cnt = 0;

    for (int j = 0; j < m; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcount = vzero;

        for (int i = 0; i < n; ++i) {
            const int *row = A + (ptrdiff_t)i * (ptrdiff_t)m + j;
            const vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)row, vl);
            const vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(va, 0, vl);
            const vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, mz, vl);
            vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vl);
        }

        const vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        const vint32m1_t vother = __riscv_vsub_vv_i32m1(vn, vcount, vl);
        const vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcount, vother, vl);

        const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);
        int32_t chunk;
        __riscv_vse32_v_i32m1(&chunk, vsum, 1);
        cnt += (int)chunk;

        j += (int)vl;
    }

    if (cnt > *res) {
        *res = cnt;
    }
}
