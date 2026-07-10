/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1058
 * Dataset record id: teacher::codenet_258afcd47e867943_simple_seed::grounded_direct_v1
 * sample_id: codenet_258afcd47e867943_simple_seed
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
void fill_tetrahedral_sequence(int *p, int size) {
    for (int i = 0; i <= size; ++i) {
        long long ans = (long long)i * (i + 1LL) * (i + 2LL) / 6LL;
        p[i] = (int)ans;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_tetrahedral_sequence(int *p, int size)
{
    if (size < 0) {
        return;
    }

    size_t n = (size_t)size + 1u;
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vi_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t vi = __riscv_vreinterpret_v_u32m1_i32m1(vi_u);

        vint32m1_t vi1 = __riscv_vadd_vx_i32m1(vi, 1, vl);
        vint32m1_t vi2 = __riscv_vadd_vx_i32m1(vi, 2, vl);

        vint64m2_t prod = __riscv_vwmul_vv_i64m2(vi, vi1, vl);
        vint64m2_t vi2_64 = __riscv_vsext_vf2_i64m2(vi2, vl);
        prod = __riscv_vmul_vv_i64m2(prod, vi2_64, vl);
        prod = __riscv_vdiv_vx_i64m2(prod, 6, vl);

        vint32m1_t out = __riscv_vnsra_wx_i32m1(prod, 0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(p + i), out, vl);
        i += vl;
    }
}
