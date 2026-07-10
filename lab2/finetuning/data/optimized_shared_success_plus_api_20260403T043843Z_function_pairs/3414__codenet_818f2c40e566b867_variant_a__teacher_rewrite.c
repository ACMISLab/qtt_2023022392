/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3414
 * Dataset record id: teacher::codenet_818f2c40e566b867_variant_a::grounded_direct_v1
 * sample_id: codenet_818f2c40e566b867_variant_a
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
int mark_right_triangle_triples(const int *data, int triplet_count, int stride, unsigned char *is_right) {
    if (!data || !is_right || triplet_count <= 0 || stride < 3) {
        return 0;
    }

    int total = 0;
    for (int t = 0; t < triplet_count; ++t) {
        const int *p = data + t * stride;
        int a = p[0];
        int b = p[1];
        int c = p[2];

        if (a > b) { int tmp = a; a = b; b = tmp; }
        if (b > c) { int tmp = b; b = c; c = tmp; }
        if (a > b) { int tmp = a; a = b; b = tmp; }

        long long lhs = (long long)a * a + (long long)b * b;
        long long rhs = (long long)c * c;
        unsigned char ok = (a > 0 && lhs == rhs) ? 1u : 0u;

        is_right[t] = ok;
        total += ok;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_right_triangle_triples(const int *data, int triplet_count, int stride, unsigned char *is_right)
{
    if (!data || !is_right || triplet_count <= 0 || stride < 3) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vtotal = __riscv_vmv_v_x_u32m1(0, vlmax);

    int t = 0;
    while (t < triplet_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(triplet_count - t));
        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)t * (ptrdiff_t)stride);

        vint32m1_t va = __riscv_vlse32_v_i32m1(base + 0, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(base + 1, byte_stride, vl);
        vint32m1_t vc = __riscv_vlse32_v_i32m1(base + 2, byte_stride, vl);

        vint32m1_t vminab = __riscv_vmin_vv_i32m1(va, vb, vl);
        vint32m1_t vmaxab = __riscv_vmax_vv_i32m1(va, vb, vl);
        va = vminab;
        vb = vmaxab;

        vint32m1_t vminbc = __riscv_vmin_vv_i32m1(vb, vc, vl);
        vint32m1_t vmaxbc = __riscv_vmax_vv_i32m1(vb, vc, vl);
        vb = vminbc;
        vc = vmaxbc;

        vminab = __riscv_vmin_vv_i32m1(va, vb, vl);
        vmaxab = __riscv_vmax_vv_i32m1(va, vb, vl);
        va = vminab;
        vb = vmaxab;

        vint64m2_t va64 = __riscv_vsext_vf2_i64m2(va, vl);
        vint64m2_t vb64 = __riscv_vsext_vf2_i64m2(vb, vl);
        vint64m2_t vc64 = __riscv_vsext_vf2_i64m2(vc, vl);

        vint64m2_t va2 = __riscv_vmul_vv_i64m2(va64, va64, vl);
        vint64m2_t vb2 = __riscv_vmul_vv_i64m2(vb64, vb64, vl);
        vint64m2_t vc2 = __riscv_vmul_vv_i64m2(vc64, vc64, vl);
        vint64m2_t lhs = __riscv_vadd_vv_i64m2(va2, vb2, vl);

        vbool32_t m_a_pos = __riscv_vmsgt_vx_i32m1_b32(va, 0, vl);
        vbool32_t m_eq = __riscv_vmseq_vv_i64m2_b32(lhs, vc2, vl);
        vbool32_t m_ok = __riscv_vmand_mm_b32(m_a_pos, m_eq, vl);

        vuint8mf4_t vz8 = __riscv_vmv_v_x_u8mf4(0, vl);
        vuint8mf4_t vout8 = __riscv_vmerge_vxm_u8mf4(vz8, 1, m_ok, vl);
        __riscv_vse8_v_u8mf4((uint8_t *)(is_right + t), vout8, vl);

        vuint32m1_t vz32 = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vinc = __riscv_vmerge_vxm_u32m1(vz32, 1, m_ok, vl);
        vtotal = __riscv_vadd_vv_u32m1(vtotal, vinc, vl);

        t += (int)vl;
    }

    vuint32m1_t vzero1 = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vtotal, vzero1, vlmax);
    uint32_t out = 0;
    __riscv_vse32_v_u32m1(&out, vred, 1);
    return (int)out;
}
