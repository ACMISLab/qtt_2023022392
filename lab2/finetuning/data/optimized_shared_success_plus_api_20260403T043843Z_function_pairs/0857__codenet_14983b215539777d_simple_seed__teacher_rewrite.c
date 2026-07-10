/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0857
 * Dataset record id: teacher::codenet_14983b215539777d_simple_seed::grounded_direct_v1
 * sample_id: codenet_14983b215539777d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int solve(const int *a, const int *b, int n, int S, int X, int Y) {
    int maximum = 0;
    for (int i = 0; i < n; ++i) {
        int sum_x = (a[i] * (100 + X)) / 100 + (b[i] * (100 + X)) / 100;
        int sum_y = (a[i] * (100 + Y)) / 100 + (b[i] * (100 + Y)) / 100;
        if (sum_x == S && sum_y > maximum) {
            maximum = sum_y;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *a, const int *b, int n, int S, int X, int Y)
{
    if (n <= 0) return 0;

    const int32_t mx = (int32_t)(100 + X);
    const int32_t my = (int32_t)(100 + Y);

    const size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    vint32m1_t vmax = vzero;
    for (size_t i = 0; i < (size_t)n; i += vl) {
        const size_t rem = (size_t)n - i;
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(a + i), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(b + i), vl);
        va = __riscv_vmerge_vxm_i32m1(va, 0, m, vl);
        vb = __riscv_vmerge_vxm_i32m1(vb, 0, m, vl);

        vint32m1_t vax = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(va, mx, vl), 100, vl);
        vint32m1_t vbx = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vb, mx, vl), 100, vl);
        vint32m1_t vay = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(va, my, vl), 100, vl);
        vint32m1_t vby = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vb, my, vl), 100, vl);

        const vint32m1_t sum_x = __riscv_vadd_vv_i32m1(vax, vbx, vl);
        const vint32m1_t sum_y = __riscv_vadd_vv_i32m1(vay, vby, vl);

        vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(sum_x, (int32_t)S, vl);
        m_hit = __riscv_vmand_mm_b32(m_hit, m, vl);
        const vint32m1_t y_sel = __riscv_vmerge_vxm_i32m1(sum_y, 0, m_hit, vl);

        vmax = __riscv_vmax_vv_i32m1(vmax, y_sel, vl);
    }

    const vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax, vzero, vl);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
