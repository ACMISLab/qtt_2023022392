/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3708
 * Dataset record id: teacher::codenet_8e44a25803854b32_simple_seed::grounded_direct_v1
 * sample_id: codenet_8e44a25803854b32_simple_seed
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
int search(int h, int w, const char *field, int num) {
    int sum = 0;
    for (int ii = 0; ii < h; ii++) {
        for (int jj = 0; jj < w; jj++) {
            if (field[ii * w + jj] == (char)('0' + num)) {
                sum += 1;
            }
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(int h, int w, const char *field, int num)
{
    if (h <= 0 || w <= 0) {
        return 0;
    }

    const size_t total = (size_t)h * (size_t)w;
    const uint8_t *p = (const uint8_t *)field;
    const uint8_t target = (uint8_t)('0' + num);

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0u, vlmax);

    size_t i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m4(total - i);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);
        vacc = __riscv_vadd_vx_u32m4_m(m, vacc, 1u, vl);
        i += vl;
    }

    vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc, __riscv_vmv_v_x_u32m1(0u, (size_t)1), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}
