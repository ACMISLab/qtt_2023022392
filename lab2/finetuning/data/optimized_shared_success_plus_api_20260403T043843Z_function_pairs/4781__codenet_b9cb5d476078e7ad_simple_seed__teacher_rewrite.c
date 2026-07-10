/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4781
 * Dataset record id: teacher::codenet_b9cb5d476078e7ad_simple_seed::grounded_direct_v1
 * sample_id: codenet_b9cb5d476078e7ad_simple_seed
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
void update_ans_if_done(int d, int m, int n, const int a[m][n], int *ans)
{
    if (d == m)
    {
        int temp = 0;
        for (int j = 0; j < n; j++)
        {
            int up = 0;
            for (int i = 0; i < m; i++)
            {
                if (a[i][j])
                    up++;
            }
            temp += (up > (m - up)) ? up : (m - up);
        }
        if (temp > *ans)
            *ans = temp;
        return;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_ans_if_done(int d, int m, int n, const int a[m][n], int *ans)
{
    if (d != m) {
        return;
    }

    int temp = 0;
    if (n <= 0 || m <= 0) {
        if (temp > *ans) {
            *ans = temp;
        }
        return;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vint32m1_t vm = __riscv_vmv_v_x_i32m1(m, vlmax);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < n; j += (int)vlmax) {
        int rem = n - j;
        vbool32_t valid;
        if (rem >= (int)vlmax) {
            valid = __riscv_vmset_m_b32(vlmax);
        } else {
            valid = __riscv_vmsltu_vx_u32m1_b32(vidx, (unsigned)rem, vlmax);
        }

        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int i = 0; i < m; ++i) {
            const int32_t *rowp = (const int32_t *)&a[i][j];
            vint32m1_t v = __riscv_vle32_v_i32m1_m(valid, rowp, vlmax);

            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
            nz = __riscv_vmand_mm_b32(nz, valid, vlmax);

            vint32m1_t incr = __riscv_vmerge_vxm_i32m1(vzero, 1, nz, vlmax);
            vcount = __riscv_vadd_vv_i32m1(vcount, incr, vlmax);
        }

        vint32m1_t vdown = __riscv_vsub_vv_i32m1(vm, vcount, vlmax);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcount, vdown, vlmax);

        vbool32_t invalid = __riscv_vmnot_m_b32(valid, vlmax);
        vint32m1_t vmax_valid = __riscv_vmerge_vxm_i32m1(vmax, 0, invalid, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmax_valid, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vred, 1);
    temp = (int)tmp[0];

    if (temp > *ans) {
        *ans = temp;
    }
}
