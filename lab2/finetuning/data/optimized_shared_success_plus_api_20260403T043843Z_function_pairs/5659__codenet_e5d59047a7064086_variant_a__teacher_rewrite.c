/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5659
 * Dataset record id: teacher::codenet_e5d59047a7064086_variant_a::grounded_direct_v1
 * sample_id: codenet_e5d59047a7064086_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int reduce_strided_window(const int *src, int *state, int n, int stride, int limit) {
    int sum = 0;
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int pos = i * stride;
        int v = src[pos];
        int slot = (i + 1) % 10;

        if (v > limit) {
            state[slot] = v - limit;
        } else {
            state[slot] = v + limit;
        }

        if ((state[slot] & 1) == 0) {
            sum += state[slot];
        } else {
            sum += state[slot] - i;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_window(const int *src, int *state, int n, int stride, int limit)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)10);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        const size_t remaining = (size_t)(n - i);
        const size_t req = remaining < (size_t)10 ? remaining : (size_t)10;
        const size_t vl = __riscv_vsetvl_e32m1(req);

        const int32_t *base = (const int32_t *)src + (ptrdiff_t)i * (ptrdiff_t)stride;
        const vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, (int32_t)limit, vl);
        const vint32m1_t v_minus = __riscv_vadd_vx_i32m1(vv, -(int32_t)limit, vl);
        const vint32m1_t v_plus = __riscv_vadd_vx_i32m1(vv, (int32_t)limit, vl);
        const vint32m1_t vstate = __riscv_vmerge_vvm_i32m1(v_plus, v_minus, m_gt, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vind_u32 = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        const vuint32m1_t vip1 = __riscv_vadd_vx_u32m1(vind_u32, 1u, vl);
        const vuint32m1_t vslot = __riscv_vremu_vx_u32m1(vip1, 10u, vl);
        const vuint32m1_t voff = __riscv_vsll_vx_u32m1(vslot, 2, vl);
        __riscv_vsuxei32_v_i32m1((int32_t *)state, voff, vstate, vl);

        const vint32m1_t vind_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vind_u32);
        const vint32m1_t vpar = __riscv_vand_vx_i32m1(vstate, 1, vl);
        const vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vpar, 0, vl);
        const vint32m1_t vsub = __riscv_vsub_vv_i32m1(vstate, vind_i32, vl);
        const vint32m1_t vaddend = __riscv_vmerge_vvm_i32m1(vstate, vsub, m_odd, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vaddend, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
