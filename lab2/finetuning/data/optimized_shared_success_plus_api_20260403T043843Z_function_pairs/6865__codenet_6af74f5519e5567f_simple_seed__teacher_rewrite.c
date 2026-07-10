/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6865
 * Dataset record id: teacher::codenet_6af74f5519e5567f_simple_seed::grounded_direct_v1
 * sample_id: codenet_6af74f5519e5567f_simple_seed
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
int max_window_diff(const int *DpSum, int N, int K) {
    int sum = -1000000001;
    for (int i = 1; i + K <= N; ++i) {
        int v = DpSum[i + K] - DpSum[i];
        if (v > sum) sum = v;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_window_diff(const int *DpSum, int N, int K)
{
    int sum = -1000000001;
    int limit = N - K;
    if (limit < 1) return sum;

    const int32_t *base = (const int32_t *)DpSum;

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1((int32_t)sum, vl);
    for (size_t i = 1; i <= (size_t)limit; i += vl) {
        size_t n = (size_t)limit - i + 1;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)n, vl);

        vint32m1_t v0 = __riscv_vle32_v_i32m1_m(m, base + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1_m(m, base + i + (size_t)K, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v1, v0, vl);

        vdiff = __riscv_vmerge_vxm_i32m1(
            vdiff, (int32_t)sum, __riscv_vmnot_m_b32(m, vl), vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vdiff, vl);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)sum, 1);
    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit, vl);
    __riscv_vse32_v_i32m1((int32_t *)&sum, red, 1);
    return sum;
}
