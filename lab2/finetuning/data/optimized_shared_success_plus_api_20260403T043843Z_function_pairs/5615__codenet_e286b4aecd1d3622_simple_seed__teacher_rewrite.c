/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5615
 * Dataset record id: teacher::codenet_e286b4aecd1d3622_simple_seed::grounded_direct_v1
 * sample_id: codenet_e286b4aecd1d3622_simple_seed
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
void fill_binom3_prefix(int *restrict p, int size) {
    for (int i = 0; i <= size; ++i) {
        long long ans = (long long)i * (i + 1LL) * (i + 2LL) / 6LL;
        p[i] = (int)ans;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_binom3_prefix(int *restrict p, int size)
{
    if (size < 0) {
        return;
    }

    for (int i = 0; i <= size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i + 1));

        long long ii = (long long)i;
        long long a0_64 = (ii * (ii + 1LL) * (ii + 2LL)) / 6LL;
        long long d1_64 = ((ii + 2LL) * (ii + 1LL)) / 2LL;
        long long d2_64 = (ii + 2LL);

        int32_t a0 = (int32_t)a0_64;
        int32_t d1 = (int32_t)d1_64;
        int32_t d2 = (int32_t)d2_64;

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vint32m1_t vt = __riscv_vreinterpret_v_u32m1_i32m1(vidx);
        vint32m1_t vt1 = __riscv_vsub_vx_i32m1(vt, 1, vl);
        vint32m1_t vt2 = __riscv_vsub_vx_i32m1(vt, 2, vl);

        vint32m1_t vprod2 = __riscv_vmul_vv_i32m1(vt, vt1, vl);
        vint32m1_t vc2 = __riscv_vsra_vx_i32m1(vprod2, 1, vl);
        vint32m1_t vprod3 = __riscv_vmul_vv_i32m1(vprod2, vt2, vl);
        vint32m1_t vc3 = __riscv_vdiv_vx_i32m1(vprod3, 6, vl);

        vint32m1_t term1 = __riscv_vmul_vx_i32m1(vt, d1, vl);
        vint32m1_t term2 = __riscv_vmul_vx_i32m1(vc2, d2, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(term1, term2, vl);
        vout = __riscv_vadd_vv_i32m1(vout, vc3, vl);
        vout = __riscv_vadd_vx_i32m1(vout, a0, vl);

        __riscv_vse32_v_i32m1((int32_t *)(p + i), vout, vl);
        i += (int)vl;
    }
}
