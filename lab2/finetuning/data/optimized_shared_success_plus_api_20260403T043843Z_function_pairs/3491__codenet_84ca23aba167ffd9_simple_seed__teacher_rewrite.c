/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3491
 * Dataset record id: teacher::codenet_84ca23aba167ffd9_simple_seed::grounded_direct_v1
 * sample_id: codenet_84ca23aba167ffd9_simple_seed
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
int calc(int n, int sum, const int *a, int rows, int cols) {
    for (int i = 0; i < cols; i++) {
        int pr = 0;
        for (int j = 0; j < rows; j++) {
            int v = a[j * cols + i];
            if ((n >> j) & 1) {
                pr += v ? -1 : 1;
            } else {
                pr += v ? 1 : -1;
            }
        }
        if (pr > 0) {
            sum += pr;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(int n, int sum, const int *a, int rows, int cols)
{
    if (cols <= 0 || rows <= 0) {
        return sum;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    int i = 0;
    while (i + (int)vlmax <= cols) {
        size_t vl = vlmax;
        vint32m1_t pr_v = vzero;

        for (int j = 0; j < rows; j++) {
            const int32_t *base = (const int32_t *)(a + (size_t)j * (size_t)cols + (size_t)i);
            vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);

            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            int32_t c_nz = ((n >> j) & 1) ? -1 : 1;
            int32_t c_z = -c_nz;

            vint32m1_t contrib = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(c_z, vl), c_nz, nz, vl);
            pr_v = __riscv_vadd_vv_i32m1(pr_v, contrib, vl);
        }

        vbool32_t pos = __riscv_vmsgt_vx_i32m1_b32(pr_v, 0, vl);
        vint32m1_t pr_pos = __riscv_vmerge_vvm_i32m1(vzero, pr_v, pos, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, pr_pos, vl);

        i += (int)vlmax;
    }

    for (; i < cols; ++i) {
        int pr = 0;
        for (int j = 0; j < rows; ++j) {
            int v = a[j * cols + i];
            if ((n >> j) & 1) {
                pr += v ? -1 : 1;
            } else {
                pr += v ? 1 : -1;
            }
        }
        if (pr > 0) {
            sum += pr;
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    sum += __riscv_vmv_x_s_i32m1_i32(vred);
    return sum;
}
