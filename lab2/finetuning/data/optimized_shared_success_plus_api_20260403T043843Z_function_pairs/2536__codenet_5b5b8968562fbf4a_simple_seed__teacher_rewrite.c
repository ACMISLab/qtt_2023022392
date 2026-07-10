/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2536
 * Dataset record id: teacher::codenet_5b5b8968562fbf4a_simple_seed::grounded_direct_v1
 * sample_id: codenet_5b5b8968562fbf4a_simple_seed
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
int limit(const int *arr, int n, int lim, int exp) {
    int res = -1;
    for (int i = 0; i < n; ++i) {
        int value = arr[i] * exp;
        res = (value < lim + 1) ? i : res;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int limit(const int *arr, int n, int lim, int exp)
{
    int res = -1;
    if (n <= 0) return res;

    const int lim_plus1 = lim + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vmax = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(arr + i, vl);
        v = __riscv_vmul_vx_i32m1(v, exp, vl);

        vbool32_t m = __riscv_vmslt_vx_i32m1_b32(v, lim_plus1, vl);
        vbool32_t m_false = __riscv_vmnot_m_b32(m, vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t idx_plus1 = __riscv_vadd_vx_u32m1(idx, 1u, vl);
        vuint32m1_t cand = __riscv_vmerge_vxm_u32m1(idx_plus1, 0u, m_false, vl);
        vmax = __riscv_vmaxu_vv_u32m1(vmax, cand, vl);

        i += (int)vl;
    }

    vuint32m1_t vred = __riscv_vredmaxu_vs_u32m1_u32m1(vmax, __riscv_vmv_v_x_u32m1(0u, vlmax), vlmax);
    uint32_t max_plus1 = __riscv_vmv_x_s_u32m1_u32(vred);
    return (int)max_plus1 - 1;
}
