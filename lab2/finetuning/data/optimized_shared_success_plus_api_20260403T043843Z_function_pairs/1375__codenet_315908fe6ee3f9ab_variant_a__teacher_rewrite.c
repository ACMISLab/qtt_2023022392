/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1375
 * Dataset record id: teacher::codenet_315908fe6ee3f9ab_variant_a::grounded_direct_v1
 * sample_id: codenet_315908fe6ee3f9ab_variant_a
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
int reduce_stride_gcd_with_updates(const int *values, const int *updates, int count, int stride, int threshold) {
    if (!values || count <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int acc = 0;

    while (i < count) {
        int v = values[i * stride];

        if (updates) {
            int u = updates[i];
            if (u < 0) {
                u = -u;
            }
            if ((u & 1) == 0) {
                v += u;
            } else {
                v -= u;
            }
        }

        if (v < 0) {
            v = -v;
        }

        if (v >= threshold) {
            if (acc == 0) {
                acc = v;
            } else {
                int a = acc;
                int b = v;
                if (a < b) {
                    int t = a;
                    a = b;
                    b = t;
                }
                while (b != 0) {
                    a %= b;
                    {
                        int t = a;
                        a = b;
                        b = t;
                    }
                }
                acc = a;
            }
        }

        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_gcd_with_updates(const int *values, const int *updates, int count, int stride, int threshold)
{
    if (!values || count <= 0 || stride <= 0) {
        return 0;
    }

    const int32_t *vptr = (const int32_t *)values;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vg = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1(vptr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        if (updates) {
            vint32m1_t vu = __riscv_vle32_v_i32m1((const int32_t *)(updates + i), vl);
            vint32m1_t usign = __riscv_vsra_vx_i32m1(vu, 31, vl);
            vint32m1_t ux = __riscv_vxor_vv_i32m1(vu, usign, vl);
            vint32m1_t uabs = __riscv_vsub_vv_i32m1(ux, usign, vl);

            vint32m1_t umod = __riscv_vand_vx_i32m1(uabs, 1, vl);
            vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(umod, 0, vl);
            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(umod, 0, vl);

            v = __riscv_vadd_vv_i32m1_m(meven, v, uabs, vl);
            v = __riscv_vsub_vv_i32m1_m(modd, v, uabs, vl);
        }

        vint32m1_t vsign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t vx = __riscv_vxor_vv_i32m1(v, vsign, vl);
        vint32m1_t vin = __riscv_vsub_vv_i32m1(vx, vsign, vl);

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vin, threshold, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vdelta0 = __riscv_vsub_vv_i32m1(vzero, vin, vl);
        vin = __riscv_vadd_vv_i32m1_m(mlt, vin, vdelta0, vl);

        {
            vint32m1_t va = vg;
            vint32m1_t vb = vin;
            for (;;) {
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) {
                    break;
                }
                vint32m1_t vtmp = __riscv_vrem_vv_i32m1_m(m, va, vb, vl);

                vint32m1_t delta_va = __riscv_vsub_vv_i32m1(vb, va, vl);
                va = __riscv_vadd_vv_i32m1_m(m, va, delta_va, vl);

                vint32m1_t delta_vb = __riscv_vsub_vv_i32m1(vtmp, vb, vl);
                vb = __riscv_vadd_vv_i32m1_m(m, vb, delta_vb, vl);
            }
            vg = va;
        }

        i += (int)vl;
    }

    {
        size_t vl = vlmax;
        vint32m1_t v = vg;
        while (vl > 1) {
            size_t half = (vl + 1) >> 1;
            vint32m1_t v2 = __riscv_vslidedown_vx_i32m1(v, half, vl);

            vint32m1_t va = v;
            vint32m1_t vb = v2;
            for (;;) {
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vb, 0, half);
                if (__riscv_vcpop_m_b32(m, half) == 0) {
                    break;
                }
                vint32m1_t vtmp = __riscv_vrem_vv_i32m1_m(m, va, vb, half);

                vint32m1_t delta_va = __riscv_vsub_vv_i32m1(vb, va, half);
                va = __riscv_vadd_vv_i32m1_m(m, va, delta_va, half);

                vint32m1_t delta_vb = __riscv_vsub_vv_i32m1(vtmp, vb, half);
                vb = __riscv_vadd_vv_i32m1_m(m, vb, delta_vb, half);
            }
            v = va;
            vl = half;
        }
        return (int)__riscv_vmv_x_s_i32m1_i32(v);
    }
}
