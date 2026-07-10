/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5448
 * Dataset record id: teacher::codenet_d8c7dcfa781013d2_simple_seed::grounded_direct_v1
 * sample_id: codenet_d8c7dcfa781013d2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int max_subarray_sum_k(const int *num, int n, int k) {
    if (k <= 0 || k > n) return 0;

    int ans = 0;
    for (int i = 0; i < k; ++i) {
        ans += num[i];
    }

    int temp = ans;
    if (k != n) {
        for (int i = k; i < n; ++i) {
            temp = temp + num[i] - num[i - k];
            if (temp > ans) ans = temp;
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_subarray_sum_k(const int *num, int n, int k)
{
    if (k <= 0 || k > n) return 0;

    const int32_t *a = (const int32_t *)num;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(a + i, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        i += (int)vl;
    }

    size_t vlred = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlred);
    vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlred);
    int32_t temp = __riscv_vmv_x_s_i32m1_i32(vsum_red);

    if (k == n) return (int)temp;

    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(temp, vlmax);

    for (int i = k; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vnew = __riscv_vle32_v_i32m1(a + i, vl);
        vint32m1_t vold = __riscv_vle32_v_i32m1(a + i - k, vl);
        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vnew, vold, vl);

        vint32m1_t vprefix = vdelta;
        vint32m1_t vfill0 = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t ofs = 1; ofs < vl; ofs <<= 1) {
            vint32m1_t vsh = __riscv_vslideup_vx_i32m1(vfill0, vprefix, ofs, vl);
            vprefix = __riscv_vadd_vv_i32m1(vprefix, vsh, vl);
        }

        vint32m1_t vtemp = __riscv_vadd_vx_i32m1(vprefix, temp, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vtemp, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vprefix, vl - 1, vl);
        temp += __riscv_vmv_x_s_i32m1_i32(vlast);

        i += (int)vl;
    }

    vlred = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(INT32_MIN, vlred);
    vint32m1_t vmax_red = __riscv_vredmax_vs_i32m1_i32m1(vmax, vmin_init, vlred);
    return (int)__riscv_vmv_x_s_i32m1_i32(vmax_red);
}
