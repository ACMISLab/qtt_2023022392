/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4540
 * Dataset record id: teacher::codenet_af962ac0041da379_simple_seed::grounded_direct_v1
 * sample_id: codenet_af962ac0041da379_simple_seed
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
int calc(const int *arr, int n, int pp, int x, int y) {
    int p = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i];
        if (v * (100 + x) / 100 == pp) {
            p = v;
        }
    }
    return p * (100 + y) / 100;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(const int *arr, int n, int pp, int x, int y)
{
    if (n <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)arr;
    const int32_t factor = (int32_t)(100 + x);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmax_idx = __riscv_vmv_v_x_i32m1((int32_t)-1, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vv = __riscv_vle32_v_i32m1(base + i, vl);
        vint32m1_t vprod = __riscv_vmul_vx_i32m1(vv, factor, vl);
        vint32m1_t vquot = __riscv_vdiv_vx_i32m1(vprod, (int32_t)100, vl);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vquot, (int32_t)pp, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(idx_u);

        vmax_idx = __riscv_vmax_vv_i32m1_m(m, vmax_idx, idx, vl);

        i += (int)vl;
    }

    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)-1, 1);
    const vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax_idx, vinit, vlmax);
    int max_idx = __riscv_vmv_x_s_i32m1_i32(red);
    int p = (max_idx >= 0) ? (int)base[max_idx] : 0;
    return p * (100 + y) / 100;
}
