/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1740
 * Dataset record id: teacher::codenet_3e606b4ef08c6dbc_variant_a::grounded_direct_v1
 * sample_id: codenet_3e606b4ef08c6dbc_variant_a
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
int transform_reduce_stride(const int *x, int x_len, int *y, int y_len, int stride, int limit) {
    if (!x || !y || x_len <= 0 || y_len <= 0 || stride <= 0 || limit < 0) {
        return 0;
    }

    int total = 0;
    int bias = 0;
    for (int i = 0, p = 0; i < y_len && p < x_len; ++i, p += stride) {
        int v = *(x + p) + bias;
        if (v > limit) {
            v = limit - (v - limit) / 2;
        } else if (v < -limit) {
            v = -limit;
        } else if ((i & 1) && v > 0) {
            v -= i;
        }
        *(y + i) = v;
        total += v;
        bias += 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_reduce_stride(const int *x, int x_len, int *y, int y_len, int stride, int limit)
{
    if (!x || !y || x_len <= 0 || y_len <= 0 || stride <= 0 || limit < 0) {
        return 0;
    }

    long x_count_long = ((long)x_len + (long)stride - 1L) / (long)stride;
    int x_count = (int)x_count_long;
    int count = y_len < x_count ? y_len : x_count;

    if (count <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < count; i += (int)vlmax) {
        const size_t rem = (size_t)(count - i);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid_u, (uint32_t)rem, vlmax);

        const int32_t *base = (const int32_t *)(x + (ptrdiff_t)i * (ptrdiff_t)stride);
        const vint32m1_t vx = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vlmax);

        const vint32m1_t idx = __riscv_vadd_vx_i32m1(vid_i, i, vlmax);
        vint32m1_t v = __riscv_vadd_vv_i32m1(vx, idx, vlmax);

        const vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(v, limit, vlmax);
        const vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(v, -limit, vlmax);

        const vint32m1_t diff = __riscv_vsub_vx_i32m1(v, limit, vlmax);
        const vint32m1_t half = __riscv_vsra_vx_i32m1(diff, 1, vlmax);
        const vint32m1_t v_hi = __riscv_vrsub_vx_i32m1(half, limit, vlmax);

        v = __riscv_vmerge_vvm_i32m1(v, v_hi, m_hi, vlmax);
        v = __riscv_vmerge_vxm_i32m1(v, -limit, m_lo, vlmax);

        const vbool32_t m_hilo = __riscv_vmor_mm_b32(m_hi, m_lo, vlmax);
        const vbool32_t m_mid = __riscv_vmnot_m_b32(m_hilo, vlmax);

        const vint32m1_t mod = __riscv_vand_vx_i32m1(idx, 1, vlmax);
        const vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(mod, 0, vlmax);
        const vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        vbool32_t m_sub = __riscv_vmand_mm_b32(m_mid, m_odd, vlmax);
        m_sub = __riscv_vmand_mm_b32(m_sub, m_pos, vlmax);
        m_sub = __riscv_vmand_mm_b32(m_sub, m, vlmax);
        v = __riscv_vsub_vv_i32m1_m(m_sub, v, idx, vlmax);

        __riscv_vse32_v_i32m1_m(m, (int32_t *)(y + i), v, vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(m, vsum, v, vlmax);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
