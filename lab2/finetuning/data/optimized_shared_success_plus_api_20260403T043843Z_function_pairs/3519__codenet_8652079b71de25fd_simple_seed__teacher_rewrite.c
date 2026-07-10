/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3519
 * Dataset record id: teacher::codenet_8652079b71de25fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_8652079b71de25fd_simple_seed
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
int update_max_active_cells(const int *mp, int r, int c, int current_max) {
    int step = 0;
    int total = r * c;
    for (int idx = 0; idx < total; idx++) {
        if (*(mp + idx) != 0) {
            step++;
        }
    }
    if (step > current_max) {
        current_max = step;
    }
    return current_max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_max_active_cells(const int *mp, int r, int c, int current_max)
{
    int step = 0;
    int total = r * c;

    if (total > 0) {
        const int32_t *p = (const int32_t *)mp;
        size_t remaining = (size_t)total;
        size_t vlmax = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining >= vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzeros, 1, m, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, inc, vlmax);

            p += vlmax;
            remaining -= vlmax;
        }

        for (size_t i = 0; i < remaining; i++) {
            if (p[i] != 0) {
                step++;
            }
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzeros, vlmax);
        step += (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    }

    if (step > current_max) {
        current_max = step;
    }
    return current_max;
}
