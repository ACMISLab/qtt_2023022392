/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5650
 * Dataset record id: teacher::codenet_e52ae501ec4a1cf9_simple_seed::grounded_direct_v1
 * sample_id: codenet_e52ae501ec4a1cf9_simple_seed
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
int simple_seed(const int *osenbei, int r, int c) {
    int i, j, total = 0;
    for (i = 0; i < c; i++) {
        int tmp = 1;
        int base = osenbei[i];
        for (j = 1; j < r; j++) {
            if (osenbei[j * c + i] == base) {
                tmp++;
            }
        }
        if (tmp < r - tmp) {
            tmp = r - tmp;
        }
        total += tmp;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *osenbei, int r, int c)
{
    if (c <= 0) {
        return 0;
    }

    const int32_t *os = (const int32_t *)(const void *)osenbei;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));

        vint32m1_t vbase = __riscv_vle32_v_i32m1(os + i, vl);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(1, vl);

        for (int j = 1; j < r; ++j) {
            const int32_t *rowp = os + (size_t)j * (size_t)c + (size_t)i;
            vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vrow, vbase, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(meq, vcnt, 1, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vcnt, (int32_t)r, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, vother, vl);
        vtotal = __riscv_vadd_vv_i32m1(vtotal, vmax, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, 1);
    return (int)out[0];
}
