/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3852
 * Dataset record id: teacher::codenet_9381ce6f7dc31777_variant_a::grounded_direct_v1
 * sample_id: codenet_9381ce6f7dc31777_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
double integrate_strided_state(double *x, double *y, const double *dy, int n, int stride, double dx, double clip_window)
{
    int i;
    double x_half;
    double reduced = 0.0;

    if (x == 0 || y == 0 || dy == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    x_half = *x + 0.5 * dx;
    if (clip_window < 0.0) {
        clip_window = -clip_window;
    }

    for (i = 0; i < n; ++i) {
        int idx = i * stride;
        double mid = y[idx] + 0.5 * dx * dy[idx];
        double next = y[idx] + dx * (dy[idx] - 0.03 * x_half * mid);

        if (next > mid + clip_window) {
            next = mid + clip_window;
        } else if (next < mid - clip_window) {
            next = mid - clip_window;
        }

        y[idx] = next;
        reduced += next;
    }

    *x += dx;
    return reduced / (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double integrate_strided_state(double *x, double *y, const double *dy, int n, int stride, double dx, double clip_window)
{
    if (x == 0 || y == 0 || dy == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    double x_half = *x + 0.5 * dx;
    if (clip_window < 0.0) {
        clip_window = -clip_window;
    }

    const double half_dx = 0.5 * dx;
    const double k = 0.03 * x_half;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
    size_t vl_acc = 0;
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, 1);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        if (vl_acc == 0) {
            vl_acc = vl;
            vsum = __riscv_vfmv_v_f_f64m1(0.0, vl_acc);
        }

        double *y_ptr = y + (ptrdiff_t)i * (ptrdiff_t)stride;
        const double *dy_ptr = dy + (ptrdiff_t)i * (ptrdiff_t)stride;

        vfloat64m1_t vy = __riscv_vlse64_v_f64m1(y_ptr, byte_stride, vl);
        vfloat64m1_t vdy = __riscv_vlse64_v_f64m1(dy_ptr, byte_stride, vl);

        vfloat64m1_t vmid = __riscv_vfadd_vv_f64m1(vy, __riscv_vfmul_vf_f64m1(vdy, half_dx, vl), vl);
        vfloat64m1_t vtmp = __riscv_vfsub_vv_f64m1(vdy, __riscv_vfmul_vf_f64m1(vmid, k, vl), vl);
        vfloat64m1_t vnext = __riscv_vfadd_vv_f64m1(vy, __riscv_vfmul_vf_f64m1(vtmp, dx, vl), vl);

        vfloat64m1_t v_hi = __riscv_vfadd_vf_f64m1(vmid, clip_window, vl);
        vfloat64m1_t v_lo = __riscv_vfsub_vf_f64m1(vmid, clip_window, vl);
        vnext = __riscv_vfmin_vv_f64m1(vnext, v_hi, vl);
        vnext = __riscv_vfmax_vv_f64m1(vnext, v_lo, vl);

        __riscv_vsse64_v_f64m1(y_ptr, byte_stride, vnext, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vnext, vl);

        i += (int)vl;
    }

    double reduced = 0.0;
    if (vl_acc != 0) {
        vfloat64m1_t v_init = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t v_sum = __riscv_vfredusum_vs_f64m1_f64m1(vsum, v_init, vl_acc);
        reduced = __riscv_vfmv_f_s_f64m1_f64(v_sum);
    }

    *x += dx;
    return reduced / (double)n;
}
