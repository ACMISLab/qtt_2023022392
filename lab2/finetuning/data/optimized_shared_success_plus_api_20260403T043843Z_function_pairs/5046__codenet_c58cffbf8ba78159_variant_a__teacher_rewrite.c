/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5046
 * Dataset record id: teacher::codenet_c58cffbf8ba78159_variant_a::grounded_direct_v1
 * sample_id: codenet_c58cffbf8ba78159_variant_a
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
unsigned long long gcd_strided_reduce(const unsigned long long *data, int length, int stride, unsigned long long pivot) {
    if (!data || length <= 0 || stride <= 0) {
        return 0ULL;
    }

    unsigned long long acc = 0ULL;
    int i = 0;

    while (i < length) {
        unsigned long long x = *(data + (long long)i * stride);

        if ((i & 1) == 0) {
            if (x < pivot) {
                x = pivot;
            }
        } else {
            if (x > pivot) {
                x -= pivot;
            }
        }

        if (x != 0ULL) {
            if (acc == 0ULL) {
                acc = x;
            } else {
                unsigned long long a = acc;
                unsigned long long b = x;
                while (b != 0ULL) {
                    unsigned long long r = a % b;
                    a = b;
                    b = r;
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
unsigned long long gcd_strided_reduce(const unsigned long long *data, int length, int stride, unsigned long long pivot)
{
    if (!data || length <= 0 || stride <= 0) {
        return 0ULL;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned long long);
    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0ULL, vlmax);

    int i = 0;
    while ((size_t)(length - i) >= vlmax) {
        const size_t vl = vlmax;
        const uint64_t *base = (const uint64_t *)(const void *)(data + (long long)i * (long long)stride);
        vuint64m1_t vx = __riscv_vlse64_v_u64m1(base, byte_stride, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t idx = __riscv_vadd_vx_u64m1(vid, (uint64_t)i, vl);
        vuint64m1_t idx1 = __riscv_vand_vx_u64m1(idx, 1ULL, vl);
        vbool64_t even_mask = __riscv_vmseq_vx_u64m1_b64(idx1, 0ULL, vl);

        vuint64m1_t x_even = __riscv_vmaxu_vx_u64m1(vx, (uint64_t)pivot, vl);
        vbool64_t gt_mask = __riscv_vmsgtu_vx_u64m1_b64(vx, (uint64_t)pivot, vl);
        vuint64m1_t x_minus = __riscv_vsub_vx_u64m1(vx, (uint64_t)pivot, vl);
        vuint64m1_t x_odd = __riscv_vmerge_vvm_u64m1(vx, x_minus, gt_mask, vl);
        vuint64m1_t x = __riscv_vmerge_vvm_u64m1(x_odd, x_even, even_mask, vl);

        vuint64m1_t va = vacc;
        vuint64m1_t vb = x;
        const vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0ULL, vl);
        vbool64_t m = __riscv_vmsne_vx_u64m1_b64(vb, 0ULL, vl);
        while (__riscv_vcpop_m_b64(m, vl) != 0) {
            vuint64m1_t rcalc = __riscv_vremu_vv_u64m1(va, vb, vl);
            vuint64m1_t r = __riscv_vmerge_vvm_u64m1(vzero, rcalc, m, vl);
            va = __riscv_vmerge_vvm_u64m1(va, vb, m, vl);
            vb = r;
            m = __riscv_vmsne_vx_u64m1_b64(vb, 0ULL, vl);
        }
        vacc = va;

        i += (int)vlmax;
    }

    uint64_t lanes[vlmax];
    __riscv_vse64_v_u64m1(lanes, vacc, vlmax);

    unsigned long long acc = 0ULL;
    for (size_t lane = 0; lane < vlmax; ++lane) {
        unsigned long long x = (unsigned long long)lanes[lane];
        if (x == 0ULL) {
            continue;
        }
        if (acc == 0ULL) {
            acc = x;
            continue;
        }
        unsigned long long a = acc;
        unsigned long long b = x;
        while (b != 0ULL) {
            unsigned long long r = a % b;
            a = b;
            b = r;
        }
        acc = a;
    }

    for (; i < length; ++i) {
        unsigned long long x = *(data + (long long)i * (long long)stride);
        if ((i & 1) == 0) {
            if (x < pivot) {
                x = pivot;
            }
        } else {
            if (x > pivot) {
                x -= pivot;
            }
        }

        if (x == 0ULL) {
            continue;
        }
        if (acc == 0ULL) {
            acc = x;
            continue;
        }
        unsigned long long a = acc;
        unsigned long long b = x;
        while (b != 0ULL) {
            unsigned long long r = a % b;
            a = b;
            b = r;
        }
        acc = a;
    }

    return acc;
}
