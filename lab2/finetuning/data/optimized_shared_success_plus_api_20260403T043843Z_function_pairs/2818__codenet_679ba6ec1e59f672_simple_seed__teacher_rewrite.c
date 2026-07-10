/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2818
 * Dataset record id: teacher::codenet_679ba6ec1e59f672_simple_seed::grounded_direct_v1
 * sample_id: codenet_679ba6ec1e59f672_simple_seed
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
void update_simple_seed(const int *dp1, const int *dp2, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int best = dp1[i] < dp2[i] ? dp1[i] : dp2[i];
        int list_i = (int)(((long long)i * (i + 1) * (i + 2)) / 6);
        out[i] = best + list_i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_simple_seed(const int *dp1, const int *dp2, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vdp1 = __riscv_vle32_v_i32m1((const int32_t *)(dp1 + i), vl);
        vint32m1_t vdp2 = __riscv_vle32_v_i32m1((const int32_t *)(dp2 + i), vl);
        vint32m1_t vbest = __riscv_vmin_vv_i32m1(vdp1, vdp2, vl);

        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid_u, (uint32_t)i, vl);
        vuint32m1_t vidx1_u = __riscv_vadd_vx_u32m1(vidx_u, 1u, vl);
        vuint32m1_t vidx2_u = __riscv_vadd_vx_u32m1(vidx_u, 2u, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        vint32m1_t vidx1 = __riscv_vreinterpret_v_u32m1_i32m1(vidx1_u);
        vint32m1_t vidx2 = __riscv_vreinterpret_v_u32m1_i32m1(vidx2_u);

        vint64m2_t prod = __riscv_vwmul_vv_i64m2(vidx, vidx1, vl);

        __riscv_vsetvl_e64m2(vl);
        vint64m2_t vidx2_w = __riscv_vsext_vf2_i64m2(vidx2, vl);
        prod = __riscv_vmul_vv_i64m2(prod, vidx2_w, vl);
        prod = __riscv_vdiv_vx_i64m2(prod, 6, vl);

        __riscv_vsetvl_e32m1(vl);
        vint32m1_t vlist = __riscv_vnclip_wx_i32m1(prod, 0, 0, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vbest, vlist, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        i += (int)vl;
    }
}
