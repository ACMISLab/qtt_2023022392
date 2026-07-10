/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6057
 * Dataset record id: teacher::codenet_47d9392d0c3be968_simple_seed::whitelist_strict_v1
 * sample_id: codenet_47d9392d0c3be968_simple_seed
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
int detect_row_triplets5(const int *v, int *f, int h) {
    int ret = 0;
    for (int i = 0; i < h; ++i) {
        int base = i * 5;
        int v0 = v[base];
        int v1 = v[base + 1];
        int v2 = v[base + 2];
        int v3 = v[base + 3];
        int v4 = v[base + 4];
        int m0 = (v0 > 0 && v0 == v1 && v0 == v2);
        int m1 = (v1 > 0 && v1 == v2 && v1 == v3);
        int m2 = (v2 > 0 && v2 == v3 && v2 == v4);
        f[base] = m0;
        f[base + 1] = m0 || m1;
        f[base + 2] = m0 || m1 || m2;
        f[base + 3] = m1 || m2;
        f[base + 4] = m2;
        ret |= (m0 || m1 || m2);
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_row_triplets5(const int *v, int *f, int h) {
    if (h <= 0) return 0;

    const int32_t *v32 = (const int32_t *)v;
    int32_t *f32 = (int32_t *)f;

    const ptrdiff_t row_stride = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc_any = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= h; i += (int)vlmax) {
        const int32_t *in = v32 + (size_t)i * 5u;
        int32_t *out = f32 + (size_t)i * 5u;

        vint32m1_t v0 = __riscv_vlse32_v_i32m1(in + 0, row_stride, vlmax);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1(in + 1, row_stride, vlmax);
        vint32m1_t v2 = __riscv_vlse32_v_i32m1(in + 2, row_stride, vlmax);
        vint32m1_t v3 = __riscv_vlse32_v_i32m1(in + 3, row_stride, vlmax);
        vint32m1_t v4 = __riscv_vlse32_v_i32m1(in + 4, row_stride, vlmax);

        vbool32_t m0 = __riscv_vmsgt_vx_i32m1_b32(v0, 0, vlmax);
        m0 = __riscv_vmand_mm_b32(m0, __riscv_vmseq_vv_i32m1_b32(v0, v1, vlmax), vlmax);
        m0 = __riscv_vmand_mm_b32(m0, __riscv_vmseq_vv_i32m1_b32(v0, v2, vlmax), vlmax);

        vbool32_t m1 = __riscv_vmsgt_vx_i32m1_b32(v1, 0, vlmax);
        m1 = __riscv_vmand_mm_b32(m1, __riscv_vmseq_vv_i32m1_b32(v1, v2, vlmax), vlmax);
        m1 = __riscv_vmand_mm_b32(m1, __riscv_vmseq_vv_i32m1_b32(v1, v3, vlmax), vlmax);

        vbool32_t m2 = __riscv_vmsgt_vx_i32m1_b32(v2, 0, vlmax);
        m2 = __riscv_vmand_mm_b32(m2, __riscv_vmseq_vv_i32m1_b32(v2, v3, vlmax), vlmax);
        m2 = __riscv_vmand_mm_b32(m2, __riscv_vmseq_vv_i32m1_b32(v2, v4, vlmax), vlmax);

        vbool32_t m01 = __riscv_vmor_mm_b32(m0, m1, vlmax);
        vbool32_t m12 = __riscv_vmor_mm_b32(m1, m2, vlmax);
        vbool32_t m012 = __riscv_vmor_mm_b32(m01, m2, vlmax);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vm0 = __riscv_vmerge_vxm_i32m1(vzero, 1, m0, vlmax);
        vint32m1_t vm01 = __riscv_vmerge_vxm_i32m1(vzero, 1, m01, vlmax);
        vint32m1_t vm012 = __riscv_vmerge_vxm_i32m1(vzero, 1, m012, vlmax);
        vint32m1_t vm12 = __riscv_vmerge_vxm_i32m1(vzero, 1, m12, vlmax);
        vint32m1_t vm2 = __riscv_vmerge_vxm_i32m1(vzero, 1, m2, vlmax);

        __riscv_vsse32_v_i32m1(out + 0, row_stride, vm0, vlmax);
        __riscv_vsse32_v_i32m1(out + 1, row_stride, vm01, vlmax);
        __riscv_vsse32_v_i32m1(out + 2, row_stride, vm012, vlmax);
        __riscv_vsse32_v_i32m1(out + 3, row_stride, vm12, vlmax);
        __riscv_vsse32_v_i32m1(out + 4, row_stride, vm2, vlmax);

        vacc_any = __riscv_vor_vv_i32m1(vacc_any, vm012, vlmax);
    }

    int tail_ret = 0;
    for (; i < h; ++i) {
        int base = i * 5;
        int v0s = v[base];
        int v1s = v[base + 1];
        int v2s = v[base + 2];
        int v3s = v[base + 3];
        int v4s = v[base + 4];

        int m0s = (v0s > 0 && v0s == v1s && v0s == v2s);
        int m1s = (v1s > 0 && v1s == v2s && v1s == v3s);
        int m2s = (v2s > 0 && v2s == v3s && v2s == v4s);

        f[base] = m0s;
        f[base + 1] = m0s || m1s;
        f[base + 2] = m0s || m1s || m2s;
        f[base + 3] = m1s || m2s;
        f[base + 4] = m2s;
        tail_ret |= (m0s || m1s || m2s);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc_any, vinit, vlmax);
    int32_t red = 0;
    __riscv_vse32_v_i32m1(&red, vred, (size_t)1);
    return (red != 0) | tail_ret;
}
