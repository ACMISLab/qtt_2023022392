/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4906
 * Dataset record id: teacher::codenet_c005d63922be516e_simple_seed::grounded_direct_v1
 * sample_id: codenet_c005d63922be516e_simple_seed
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
int count_zero_on_line(int R, int C, const int osenbei[R][C], int line) {
    int cnt = 0;
    for (int i = 0; i < R; i++) {
        if (osenbei[i][line] == 0) cnt++;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_zero_on_line(int R, int C, const int osenbei[R][C], int line)
{
    if (R <= 0) return 0;

    const char *p = (const char *)&osenbei[0][line];
    ptrdiff_t stride = (ptrdiff_t)C * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    size_t remaining = (size_t)R;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, stride, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        vacc = __riscv_vadd_vx_u32m1_m(m, vacc, 1, vl);
        p += (ptrdiff_t)vl * stride;
        remaining -= vl;
    }

    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
