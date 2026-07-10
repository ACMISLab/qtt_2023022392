/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5133
 * Dataset record id: teacher::codenet_ca7f606ca97a9f98_simple_seed::grounded_direct_v1
 * sample_id: codenet_ca7f606ca97a9f98_simple_seed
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
void process(int idx, int r, int c, const int *grid, int *ans) {
    if (idx != r) {
        return;
    }

    int sum = 0;
    for (int i = 0; i < c; ++i) {
        int tempsum = 0;
        for (int j = 0; j < r; ++j) {
            if (grid[j * c + i] == 1) {
                tempsum++;
            }
        }
        int other = r - tempsum;
        sum += (tempsum > other) ? tempsum : other;
    }

    if (sum > *ans) {
        *ans = sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void process(int idx, int r, int c, const int *grid, int *ans)
{
    if (idx != r)
        return;

    if (c <= 0 || r <= 0)
        return;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vlmax);

    vint32m1_t vsum = vzeros;

    int col = 0;
    for (; col + (int)vlmax <= c; col += (int)vlmax)
    {
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int row = 0; row < r; ++row)
        {
            const int32_t *rowp = (const int32_t *)(grid + (ptrdiff_t)row * c + col);
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vlmax);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vones, 0, m, vlmax);
            vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vlmax);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vlmax);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vcount, vlmax);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcount, vother, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vlmax);
    }

    vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vacc0, vlmax);

    int32_t sum_buf[1];
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(sum_buf, vred, vl1);

    int sum = (int)sum_buf[0];

    for (; col < c; ++col)
    {
        int tempsum = 0;
        for (int row = 0; row < r; ++row)
        {
            if (grid[(ptrdiff_t)row * c + col] == 1)
                tempsum++;
        }
        int other = r - tempsum;
        sum += (tempsum > other) ? tempsum : other;
    }

    if (sum > *ans)
        *ans = sum;
}
