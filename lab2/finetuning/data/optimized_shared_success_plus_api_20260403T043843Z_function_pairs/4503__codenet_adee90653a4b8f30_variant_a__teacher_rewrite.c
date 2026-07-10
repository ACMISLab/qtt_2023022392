/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4503
 * Dataset record id: teacher::codenet_adee90653a4b8f30_variant_a::grounded_direct_v1
 * sample_id: codenet_adee90653a4b8f30_variant_a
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
long long int strided_capped_product(const int *src, int *state, int n, int stride, long long int cap)
{
    long long int acc = 1;
    if (stride <= 0) {
        return 0;
    }
    if (cap < 1) {
        cap = 1;
    }

    for (int i = 0; i < n; i += stride) {
        int v = src[i];
        if (v < 0) {
            v = -v;
        }

        if (v <= 1) {
            state[i] = 0;
            continue;
        }

        if (acc > cap / (long long int)v) {
            acc = cap;
            state[i] = 2;
        } else {
            acc *= (long long int)v;
            state[i] = 1;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long int strided_capped_product(const int *src, int *state, int n, int stride, long long int cap)
{
    long long int acc = 1;
    if (stride <= 0) {
        return 0;
    }
    if (cap < 1) {
        cap = 1;
    }
    if (n <= 0) {
        return acc;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int i = 0;
    for (; i < n; i += stride) {
        int v = src[i];
        if (v < 0) {
            v = -v;
        }

        if (v <= 1) {
            state[i] = 0;
            continue;
        }

        if (acc > cap / (long long int)v) {
            acc = cap;
            state[i] = 2;
            i += stride;
            break;
        }

        acc *= (long long int)v;
        state[i] = 1;
    }

    if (acc == cap && i < n) {
        int remaining = (n - i + stride - 1) / stride;
        int processed = 0;
        while (processed < remaining) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - processed));
            const int *src_base = src + (ptrdiff_t)i + (ptrdiff_t)processed * (ptrdiff_t)stride;
            int *state_base = state + (ptrdiff_t)i + (ptrdiff_t)processed * (ptrdiff_t)stride;

            vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vsrc, 0, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vsrc, __riscv_vneg_v_i32m1(vsrc, vl), mneg, vl);
            vbool32_t m_le1 = __riscv_vmsle_vx_i32m1_b32(vabs, 1, vl);

            vint32m1_t vout = __riscv_vmv_v_x_i32m1(2, vl);
            vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_le1, vl);
            __riscv_vsse32_v_i32m1(state_base, byte_stride, vout, vl);

            processed += (int)vl;
        }
    }

    return acc;
}
