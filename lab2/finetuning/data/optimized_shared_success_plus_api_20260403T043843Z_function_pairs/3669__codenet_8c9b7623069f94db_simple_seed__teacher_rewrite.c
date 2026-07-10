/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3669
 * Dataset record id: teacher::codenet_8c9b7623069f94db_simple_seed::grounded_direct_v1
 * sample_id: codenet_8c9b7623069f94db_simple_seed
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
int solve(char *tizu, int rows, int cols) {
    int i = 0;
    int re = 0;
    int total = rows * cols;
    while (i < total) {
        if (tizu[i] == '.') {
            tizu[i] = '@';
            re++;
        }
        i++;
    }
    return re;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(char *tizu, int rows, int cols)
{
    int total = rows * cols;

    if (total <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e8mf4((size_t)(total - i));

        vuint8mf4_t v = __riscv_vle8_v_u8mf4((const uint8_t *)(tizu + i), vl);
        vbool32_t m = __riscv_vmseq_vx_u8mf4_b32(v, (uint8_t)'.', vl);
        vuint8mf4_t out = __riscv_vmerge_vxm_u8mf4(v, (uint8_t)'@', m, vl);
        __riscv_vse8_v_u8mf4((uint8_t *)(tizu + i), out, vl);

        vint32m1_t inc = __riscv_vmv_v_x_i32m1(0, vl);
        inc = __riscv_vmerge_vxm_i32m1(inc, 1, m, vl);
        acc = __riscv_vadd_vv_i32m1(acc, inc, vl);

        i += (int)vl;
    }

    vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(acc, zero, vlmax);
    int32_t red_tmp[1];
    __riscv_vse32_v_i32m1(red_tmp, red, 1);
    return red_tmp[0];
}
