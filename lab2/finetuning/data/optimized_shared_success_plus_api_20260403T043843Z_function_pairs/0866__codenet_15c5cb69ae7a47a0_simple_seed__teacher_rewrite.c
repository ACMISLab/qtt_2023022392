/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0866
 * Dataset record id: teacher::codenet_15c5cb69ae7a47a0_simple_seed::grounded_direct_v1
 * sample_id: codenet_15c5cb69ae7a47a0_simple_seed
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
int max_k_sum(const int *a, int n, int k) {
    if (k <= 0 || k > n) return 0;
    int s = 0;
    for (int i = 0; i < k; ++i) {
        s += a[i];
    }
    int max_s = s;
    for (int i = k; i < n; ++i) {
        s += a[i] - a[i - k];
        if (max_s < s) max_s = s;
    }
    return max_s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_k_sum(const int *a, int n, int k)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    if (k <= 0 || k > n) return 0;

    const int32_t *a32 = (const int32_t *)a;
    int wcount = n - k + 1;

    const int32_t int32_min = (int32_t)0x80000000u;
    size_t vl = __riscv_vsetvl_e32m1((size_t)wcount);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(int32_min, vl);
    vint32m1_t vmax = vmin;

    for (int start = 0; start < wcount; start += (int)vl) {
        size_t remaining = (size_t)(wcount - start);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vint32m1_t vsum = vzero;
        const int32_t *p = a32 + start;
        for (int j = 0; j < k; ++j) {
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, p + j, vl);
            v = __riscv_vmerge_vvm_i32m1(vzero, v, m, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vsum = __riscv_vmerge_vvm_i32m1(vmin, vsum, m, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vsum, vl);
    }

    vint32m1_t init = __riscv_vmv_v_x_i32m1(int32_min, (size_t)1);
    vint32m1_t max_v = __riscv_vredmax_vs_i32m1_i32m1(vmax, init, vl);
    int32_t max_s = 0;
    __riscv_vse32_v_i32m1(&max_s, max_v, (size_t)1);
    return (int)max_s;
}
