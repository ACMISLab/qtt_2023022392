/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6888
 * Dataset record id: teacher::codenet_77df192e8fd88951_simple_seed::grounded_direct_v1
 * sample_id: codenet_77df192e8fd88951_simple_seed
 * split: val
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
int max(int n, const int *restrict a) {
    int k = 0;
    for (int j = 0; j < n; ++j) {
        k = (a[j] > k) ? a[j] : k;
    }
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max(int n, const int *restrict a)
{
    if (n <= 0) return 0;

    const int32_t *base = (const int32_t *)a;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vint32m1_t va = __riscv_vle32_v_i32m1(base + i, vlmax);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, va, vlmax);
    }

    if (i < n) {
        const size_t rem = (size_t)(n - i);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);
        vint32m1_t va = __riscv_vle32_v_i32m1_m(m, base + i, vlmax);
        va = __riscv_vmerge_vxm_i32m1(va, 0, __riscv_vmnot_m_b32(m, vlmax), vlmax);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, va, vlmax);
    }

    const vint32m1_t vred =
        __riscv_vredmax_vs_i32m1_i32m1(vmaxv, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
