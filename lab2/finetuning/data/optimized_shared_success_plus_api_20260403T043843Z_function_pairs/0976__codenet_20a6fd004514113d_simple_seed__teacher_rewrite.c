/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0976
 * Dataset record id: teacher::codenet_20a6fd004514113d_simple_seed::grounded_direct_v1
 * sample_id: codenet_20a6fd004514113d_simple_seed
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
int simple_seed_score(const int *arr, int n) {
    int ans = 2147483647;
    for (int i = 0; i < n; ++i) {
        int tmp = arr[i] - i * i * i;
        int j = i;
        int v = i + j + tmp - j * j;
        ans = v < ans ? v : ans;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score(const int *arr, int n)
{
    int ans = 2147483647;
    if (n <= 0) return ans;

    size_t vl = __riscv_vsetvl_e32m8((size_t)n);
    vint32m8_t vmin_acc = __riscv_vmv_v_x_i32m8(ans, vl);

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
        vuint32m8_t idxu = __riscv_vadd_vx_u32m8(vid, (uint32_t)i, vl);
        vint32m8_t idx = __riscv_vreinterpret_v_u32m8_i32m8(idxu);

        vint32m8_t idx2 = __riscv_vmul_vv_i32m8(idx, idx, vl);
        vint32m8_t idx3 = __riscv_vmul_vv_i32m8(idx2, idx, vl);
        vint32m8_t twoi = __riscv_vsll_vx_i32m8(idx, 1, vl);
        vint32m8_t term = __riscv_vsub_vv_i32m8(twoi, idx2, vl);
        term = __riscv_vsub_vv_i32m8(term, idx3, vl);

        vint32m8_t va = __riscv_vle32_v_i32m8((const int32_t *)(arr + i), vl);
        vint32m8_t vv = __riscv_vadd_vv_i32m8(va, term, vl);
        vmin_acc = __riscv_vmin_vv_i32m8(vmin_acc, vv, vl);
    }

    int rem = n - i;
    if (rem > 0) {
        vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
        vbool4_t m = __riscv_vmsltu_vx_u32m8_b4(vid, (uint32_t)rem, vl);

        vuint32m8_t idxu = __riscv_vadd_vx_u32m8(vid, (uint32_t)i, vl);
        vint32m8_t idx = __riscv_vreinterpret_v_u32m8_i32m8(idxu);

        vint32m8_t idx2 = __riscv_vmul_vv_i32m8(idx, idx, vl);
        vint32m8_t idx3 = __riscv_vmul_vv_i32m8(idx2, idx, vl);
        vint32m8_t twoi = __riscv_vsll_vx_i32m8(idx, 1, vl);
        vint32m8_t term = __riscv_vsub_vv_i32m8(twoi, idx2, vl);
        term = __riscv_vsub_vv_i32m8(term, idx3, vl);

        vint32m8_t va = __riscv_vle32_v_i32m8_m(m, (const int32_t *)(arr + i), vl);
        vint32m8_t vv = __riscv_vadd_vv_i32m8(va, term, vl);
        vv = __riscv_vmerge_vxm_i32m8(vv, ans, m, vl);
        vmin_acc = __riscv_vmin_vv_i32m8(vmin_acc, vv, vl);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(ans, 1);
    vint32m1_t vred = __riscv_vredmin_vs_i32m8_i32m1(vmin_acc, vinit, vl);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
