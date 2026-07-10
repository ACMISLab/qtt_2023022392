/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3530
 * Dataset record id: teacher::codenet_87491c1eb6936b4a_simple_seed::grounded_direct_v1
 * sample_id: codenet_87491c1eb6936b4a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int column_major_majority_score(const int *grid, const int *status, int r, int c) {
    int ret = 0;
    for (int col = 0; col < c; ++col) {
        int mismatch = 0;
        const int *p = grid + col;
        for (int row = 0; row < r; ++row) {
            mismatch += ((*p) ^ status[row]) != 0;
            p += c;
        }
        int match = r - mismatch;
        ret += (match > mismatch) ? match : mismatch;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_major_majority_score(const int *grid, const int *status, int r, int c)
{
    if (r <= 0 || c <= 0) return 0;

    const int32_t *g = (const int32_t *)grid;
    const int32_t *s = (const int32_t *)status;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vret = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int col0 = 0; col0 < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - col0));

        vint32m1_t vmismatch = __riscv_vmv_v_x_i32m1(0, vl);

        for (int row = 0; row < r; ++row) {
            const int32_t *rowp = g + (ptrdiff_t)row * (ptrdiff_t)c + col0;
            vint32m1_t vgrid = __riscv_vle32_v_i32m1(rowp, vl);

            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vgrid, s[row], vl);
            vmismatch = __riscv_vadd_vx_i32m1_m(m, vmismatch, 1, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vmatch = __riscv_vsub_vv_i32m1(vr, vmismatch, vl);
        vint32m1_t vscore = __riscv_vmax_vv_i32m1(vmatch, vmismatch, vl);

        vret = __riscv_vadd_vv_i32m1(vret, vscore, vl);

        col0 += (int)vl;
    }

    vint32m1_t vreduced = __riscv_vredsum_vs_i32m1_i32m1(vret, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vreduced);
}
