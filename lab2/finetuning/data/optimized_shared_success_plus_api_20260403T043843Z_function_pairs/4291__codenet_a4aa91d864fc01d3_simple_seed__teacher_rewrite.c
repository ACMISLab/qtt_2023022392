/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4291
 * Dataset record id: teacher::codenet_a4aa91d864fc01d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4aa91d864fc01d3_simple_seed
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
int simple_seed(const int *field, int r, int c) {
    int ret = 0;
    for (int i = 0; i < c; i++) {
        int a = 0, b = 0;
        for (int j = 0; j < r; j++) {
            int v = field[j * c + i];
            a += v;
            b += !v;
        }
        ret += (a > b) ? a : b;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *field, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)field;
    int ret = 0;

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));

        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t *rowp = p + (size_t)j * (size_t)c + (size_t)i;
            vint32m1_t vx = __riscv_vle32_v_i32m1(rowp, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vx, vl);

            vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vx, 0, vl);
            vint32m1_t vincr = __riscv_vmerge_vxm_i32m1(vzero, 1, mzero, vl);
            vzeros = __riscv_vadd_vv_i32m1(vzeros, vincr, vl);
        }

        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsum, vzeros, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);

        int32_t partial = 0;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&partial, vred, vl1);
        ret += (int)partial;

        i += (int)vl;
    }

    return ret;
}
