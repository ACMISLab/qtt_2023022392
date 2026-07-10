/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5988
 * Dataset record id: teacher::codenet_19561f8abb7a8d80_simple_seed::whitelist_strict_v1
 * sample_id: codenet_19561f8abb7a8d80_simple_seed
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
int getnum(int r, int c, const _Bool *status) {
    int num = 0;
    for (int i = 0; i < r * c; i++) {
        if (status[i]) num++;
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int getnum(int r, int c, const _Bool *status)
{
    int n = r * c;
    if (n <= 0) return 0;

    const unsigned char *p = (const unsigned char *)status;

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e8m1((size_t)n);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0u, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v8 = __riscv_vle8_v_u8m1(p + i, vl);
        vuint32m4_t v32 = __riscv_vzext_vf4_u32m4(v8, vl);
        vacc = __riscv_vadd_vv_u32m4_tu(vacc, vacc, v32, vl);
        i += (int)vl;
    }

    vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc, __riscv_vmv_v_x_u32m1(0u, 1), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}
