/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1646
 * Dataset record id: teacher::codenet_3aaefcd6d7d50fd8_simple_seed::grounded_direct_v1
 * sample_id: codenet_3aaefcd6d7d50fd8_simple_seed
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
int max_fixed_window_sum(const int *a, int n, int k){
    int i, sum = 0, best = 0;
    for (i = 0; i < n; ++i) {
        sum += a[i];
        if (i >= k) sum -= a[i - k];
        if (i == k - 1) best = sum;
        if (i >= k && sum > best) best = sum;
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_fixed_window_sum(const int *a, int n, int k)
{
    if (n <= 0 || k <= 0 || k > n) return 0;

    const int32_t *pa = (const int32_t *)a;
    const size_t n0 = (size_t)k;

    size_t vlmax0 = __riscv_vsetvl_e32m1(n0);
    vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vlmax0);
    for (size_t j = 0; j < n0; ) {
        size_t vl = __riscv_vsetvl_e32m1(n0 - j);
        vint32m1_t v = __riscv_vle32_v_i32m1(pa + j, vl);
        vacc0 = __riscv_vadd_vv_i32m1(vacc0, v, vl);
        j += vl;
    }
    vint32m1_t vzero0 = __riscv_vmv_v_x_i32m1(0, vlmax0);
    vint32m1_t vsum0v = __riscv_vredsum_vs_i32m1_i32m1(vacc0, vzero0, vlmax0);
    int sum0 = (int)__riscv_vmv_x_s_i32m1_i32(vsum0v);

    if (k == n) return sum0;

    const size_t nd = (size_t)(n - k);
    size_t vlmax = __riscv_vsetvl_e32m1(nd);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(sum0, vlmax);

    int running = sum0;
    for (size_t idx = 0; idx < nd; ) {
        size_t vl = __riscv_vsetvl_e32m1(nd - idx);

        vint32m1_t vnew = __riscv_vle32_v_i32m1(pa + idx + (size_t)k, vl);
        vint32m1_t vold = __riscv_vle32_v_i32m1(pa + idx, vl);
        vint32m1_t vpref = __riscv_vsub_vv_i32m1(vnew, vold, vl);

        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t vshift = vpref;
            for (size_t s = 0; s < offset; ++s) {
                vshift = __riscv_vslide1up_vx_i32m1(vshift, 0, vl);
            }
            vpref = __riscv_vadd_vv_i32m1(vpref, vshift, vl);
        }

        vint32m1_t vrun = __riscv_vmv_v_x_i32m1(running, vl);
        vint32m1_t vsums = __riscv_vadd_vv_i32m1(vpref, vrun, vl);
        vbest = __riscv_vmax_vv_i32m1(vbest, vsums, vl);

        vint32m1_t vlast = vpref;
        for (size_t s = 1; s < vl; ++s) {
            vlast = __riscv_vslide1down_vx_i32m1(vlast, 0, vl);
        }
        running += (int)__riscv_vmv_x_s_i32m1_i32(vlast);

        idx += vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(sum0, vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
