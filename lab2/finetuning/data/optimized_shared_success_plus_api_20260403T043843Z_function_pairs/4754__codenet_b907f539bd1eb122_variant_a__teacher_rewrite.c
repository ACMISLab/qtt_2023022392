/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4754
 * Dataset record id: teacher::codenet_b907f539bd1eb122_variant_a::grounded_direct_v1
 * sample_id: codenet_b907f539bd1eb122_variant_a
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
int stride_prime_reduce(const int *values, int n, int stride) {
    if (values == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int total = 0;
    int lane = 0;
    for (int idx = 0; idx < n; idx += stride, ++lane) {
        int x = *(values + idx);
        int is_prime = (x >= 2);

        for (int d = 2; is_prime && (long long)d * d <= (long long)x; ++d) {
            if (x % d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            total += x;
        } else if ((lane & 1) && x > 0) {
            total -= x % 5;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_reduce(const int *values, int n, int stride)
{
    if (values == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    const int count = ((n - 1) / stride) + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;

    int pos = 0;
    const int *base = values;
    for (; pos + (int)vlmax <= count; pos += (int)vlmax, base += (ptrdiff_t)vlmax * (ptrdiff_t)stride) {
        const vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vlmax);
        vbool32_t mprime = __riscv_vmsge_vx_i32m1_b32(vx, 2, vlmax);

        for (int d = 2;; ++d) {
            const int d2 = d * d;
            const vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vx, d2, vlmax);
            const vbool32_t mneed = __riscv_vmand_mm_b32(mprime, mge, vlmax);
            if (__riscv_vcpop_m_b32(mneed, vlmax) == 0) {
                break;
            }
            const vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vlmax);
            const vbool32_t mdiv0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vlmax);
            const vbool32_t mbad = __riscv_vmand_mm_b32(mneed, mdiv0, vlmax);
            const vbool32_t mnotbad = __riscv_vmnot_m_b32(mbad, vlmax);
            mprime = __riscv_vmand_mm_b32(mprime, mnotbad, vlmax);
        }

        const vuint32m1_t vlane = __riscv_vadd_vx_u32m1(vid, (uint32_t)pos, vlmax);
        const vuint32m1_t vbit = __riscv_vand_vx_u32m1(vlane, 1u, vlmax);
        const vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vlmax);

        const vbool32_t mpos = __riscv_vmsge_vx_i32m1_b32(vx, 1, vlmax);
        const vbool32_t mnonprime = __riscv_vmnot_m_b32(mprime, vlmax);
        vbool32_t msub = __riscv_vmand_mm_b32(mnonprime, modd, vlmax);
        msub = __riscv_vmand_mm_b32(msub, mpos, vlmax);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, vx, mprime, vlmax);
        const vint32m1_t vrem5 = __riscv_vrem_vx_i32m1(vx, 5, vlmax);
        const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vrem5, vlmax);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg, msub, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vlmax);
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int total = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; pos < count; ++pos) {
        const int x = values[pos * stride];
        int is_prime = (x >= 2);

        for (int d = 2; is_prime && (long long)d * d <= (long long)x; ++d) {
            if (x % d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            total += x;
        } else if ((pos & 1) && x > 0) {
            total -= x % 5;
        }
    }

    return total;
}
