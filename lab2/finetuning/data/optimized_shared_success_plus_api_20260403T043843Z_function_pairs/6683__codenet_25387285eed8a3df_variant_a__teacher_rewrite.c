/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6683
 * Dataset record id: teacher::codenet_25387285eed8a3df_variant_a::grounded_direct_v1
 * sample_id: codenet_25387285eed8a3df_variant_a
 * split: val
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
unsigned int reduce_stride_gcd(const int *data, int length, int stride) {
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0u;
    }

    unsigned int g = 0u;
    int idx = 0;

    while (idx < length) {
        int raw = *(data + idx);
        unsigned int x = (unsigned int)raw;
        if (raw < 0) {
            x = 0u - x;
        }

        if (x != 0u) {
            if (g == 0u) {
                g = x;
            } else {
                unsigned int a = g;
                unsigned int b = x;
                while (b != 0u) {
                    unsigned int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
                if (g == 1u) {
                    return 1u;
                }
            }
        }

        idx += stride;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int reduce_stride_gcd(const int *data, int length, int stride)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0u;
    }

    unsigned int g = 0u;
    int count = 1 + (length - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(
            (const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride),
            byte_stride,
            vl
        );
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vs, 0, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vs, vneg, mneg, vl);
        vbool32_t mone = __riscv_vmseq_vx_i32m1_b32(vabs, 1, vl);
        if (__riscv_vcpop_m_b32(mone, vl)) {
            return 1u;
        }

        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vabs, 0, vl);
        size_t npos = __riscv_vcpop_m_b32(mnz, vl);
        if (npos) {
            vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vabs, mnz, vl);
            size_t vl2 = __riscv_vsetvl_e32m1(npos);

            for (size_t j = 0; j < npos; ++j) {
                int raw_abs = __riscv_vmv_x_s_i32m1_i32(vpacked);
                unsigned int x = (unsigned int)raw_abs;

                if (g == 0u) {
                    g = x;
                } else {
                    unsigned int a = g;
                    unsigned int b = x;
                    while (b != 0u) {
                        unsigned int r = a % b;
                        a = b;
                        b = r;
                    }
                    g = a;
                    if (g == 1u) {
                        return 1u;
                    }
                }

                vpacked = __riscv_vslidedown_vx_i32m1(vpacked, 1, vl2);
            }
        }

        i += (int)vl;
    }

    return g;
}
