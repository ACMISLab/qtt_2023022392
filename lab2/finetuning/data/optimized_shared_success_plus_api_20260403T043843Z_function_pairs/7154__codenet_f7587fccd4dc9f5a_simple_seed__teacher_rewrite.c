/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7154
 * Dataset record id: teacher::codenet_f7587fccd4dc9f5a_simple_seed::grounded_direct_v1
 * sample_id: codenet_f7587fccd4dc9f5a_simple_seed
 * split: val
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
int min_window_sum(const int *a, int n, int k) {
    int sum = 0;
    int m = 0;
    int i;
    if (k <= 0 || k > n) {
        return 0;
    }
    for (i = 0; i < k; i++) {
        sum += a[i];
    }
    m = sum;
    for (i = k; i < n; i++) {
        sum += a[i] - a[i - k];
        if (sum < m) {
            m = sum;
        }
    }
    return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_window_sum(const int *a, int n, int k)
{
    if (k <= 0 || k > n) {
        return 0;
    }

    int num_windows = n - k + 1;
    if (num_windows <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(2147483647, vlmax);

    for (int s = 0; s < num_windows; s += (int)vlmax) {
        int win_rem = num_windows - s;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)win_rem, vlmax);

        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        const int32_t *base = (const int32_t *)a + s;
        for (int off = 0; off < k; ++off) {
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, base + off, vlmax);
            v = __riscv_vmerge_vvm_i32m1(vzero, v, m_active, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
        }

        vint32m1_t vtmp = __riscv_vmin_vv_i32m1(vmin, vsum, vlmax);
        vmin = __riscv_vmerge_vvm_i32m1(vmin, vtmp, m_active, vlmax);
    }

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vacc, vlmax);
    int32_t lane0;
    __riscv_vse32_v_i32m1(&lane0, vred, 1);
    return (int)lane0;
}
