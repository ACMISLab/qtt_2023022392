/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6601
 * Dataset record id: teacher::codenet_2dac92c8353c899e_variant_a::typed_lane_retry_v1
 * sample_id: codenet_2dac92c8353c899e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int integrate_sparse_curve(const int *curve, int n, int step, int dx, int cap)
{
    if (curve == 0 || n <= 0 || step <= 0 || dx <= 0 || cap < 0) {
        return 0;
    }

    int area = 0;
    for (int i = 0; i < n; i += step) {
        int y = *(curve + i);
        if (y < 0) {
            y = 0;
        } else if (y > cap) {
            y = cap + (y - cap) / 4;
        }
        area += y * dx;
    }

    return area;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int integrate_sparse_curve(const int *curve, int n, int step, int dx, int cap)
{
    if (curve == 0 || n <= 0 || step <= 0 || dx <= 0 || cap < 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        const int remaining = (n - i + step - 1) / step;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        const int *base = curve + i;
        vint32m1_t vy = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vy = __riscv_vmax_vx_i32m1(vy, 0, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vy, cap, vl);
        vint32m1_t diff = __riscv_vsub_vx_i32m1(vy, cap, vl);
        diff = __riscv_vsra_vx_i32m1(diff, 2, vl);
        vint32m1_t adj = __riscv_vadd_vx_i32m1(diff, cap, vl);
        vy = __riscv_vmerge_vvm_i32m1(vy, adj, m_gt, vl);

        vint32m1_t vprod = __riscv_vmul_vx_i32m1(vy, dx, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);

        i += (int)vl * step;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
