/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5591
 * Dataset record id: teacher::codenet_e05762ec564cadc4_simple_seed::grounded_direct_v1
 * sample_id: codenet_e05762ec564cadc4_simple_seed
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
int column_majority_sum(const int *d, int r, int c) {
    int max = 0;
    int i, j;
    for (i = 0; i < c; i++) {
        int jk = 0;
        for (j = 0; j < r; j++) {
            jk += d[j * c + i];
        }
        if (jk > r - jk) {
            max += jk;
        } else {
            max += r - jk;
        }
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(const int *d, int r, int c)
{
    if (c <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vtot = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t *rowp = (const int32_t *)(d + (size_t)j * (size_t)c + (size_t)i);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vacc, vl);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vacc, vother, vl);
        vtot = __riscv_vadd_vv_i32m1(vtot, vmaj, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtot, vzero, vlmax);
    int32_t out_buf[1];
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(out_buf, vred, vl1);
    return (int)out_buf[0];
}
