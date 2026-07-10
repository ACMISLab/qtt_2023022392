/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1833
 * Dataset record id: teacher::codenet_41f6ca881c654c51_simple_seed::grounded_direct_v1
 * sample_id: codenet_41f6ca881c654c51_simple_seed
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
int compute_tmp_gap(const int *v, int l) {
    int tmp = 0;
    int tmp2 = 0;
    for (int i = 0; i < l; ++i) {
        tmp += v[i] * (i + 1);
        tmp2 += v[l - 1 - i] * (i + 1);
    }
    return tmp2 - tmp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_tmp_gap(const int *v, int l)
{
    if (l <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
    vint32m1_t vL = __riscv_vmv_v_x_i32m1((int32_t)(l - 1), vl);

    for (size_t off = 0; off < (size_t)l; off += vl) {
        size_t rem = (size_t)l - off;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

        vint32m1_t vx = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(v + off), vl);

        vuint32m1_t idx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)off, vl);
        vuint32m1_t two_idx_u = __riscv_vsll_vx_u32m1(idx_u, 1, vl);
        vint32m1_t two_idx = __riscv_vreinterpret_v_u32m1_i32m1(two_idx_u);
        vint32m1_t w = __riscv_vsub_vv_i32m1(vL, two_idx, vl);

        vint64m2_t prod = __riscv_vwmul_vv_i64m2(vx, w, vl);
        vsum = __riscv_vadd_vv_i64m2_m(m, vsum, prod, vl);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vl);
    int64_t out[1];
    __riscv_vse64_v_i64m1(out, vred, 1);
    return (int)out[0];
}
