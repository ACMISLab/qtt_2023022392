/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3448
 * Dataset record id: teacher::codenet_82da853dbb7585fd_variant_a::grounded_direct_v1
 * sample_id: codenet_82da853dbb7585fd_variant_a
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
unsigned long long reduce_strided_gcd_if_above(const long long *data, int n, int stride, unsigned long long cutoff) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    int idx = 0;
    unsigned long long g = 0ULL;

    while (idx < n) {
        long long raw = data[idx];
        unsigned long long v = (raw < 0)
            ? (unsigned long long)(-(raw + 1LL)) + 1ULL
            : (unsigned long long)raw;

        if (v >= cutoff) {
            if (g == 0ULL) {
                g = v;
            } else {
                unsigned long long a = g;
                unsigned long long b = v;
                while (b != 0ULL) {
                    unsigned long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }

        idx += stride;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_strided_gcd_if_above(const long long *data, int n, int stride, unsigned long long cutoff)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    const int count_i = ((n - 1) / stride) + 1;
    const size_t count = (size_t)count_i;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(long long);

    const size_t vlmax = __riscv_vsetvl_e64m1(count);
    vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0, vlmax);

    size_t off = 0;
    for (; off < count;) {
        size_t vl = __riscv_vsetvl_e64m1(count - off);
        const int64_t *base = (const int64_t *)(data + (ptrdiff_t)off * (ptrdiff_t)stride);

        vint64m1_t vraw;
        if (stride == 1) {
            vraw = __riscv_vle64_v_i64m1(base, vl);
        } else {
            vraw = __riscv_vlse64_v_i64m1(base, byte_stride, vl);
        }

        vint64m1_t sign = __riscv_vsra_vx_i64m1(vraw, 63, vl);
        vint64m1_t ax = __riscv_vxor_vv_i64m1(vraw, sign, vl);
        vint64m1_t absbits = __riscv_vsub_vv_i64m1(ax, sign, vl);
        vuint64m1_t vabs = __riscv_vreinterpret_v_i64m1_u64m1(absbits);

        vbool64_t mkeep = __riscv_vmsgeu_vx_u64m1_b64(vabs, (uint64_t)cutoff, vl);
        vuint64m1_t vsel = __riscv_vmerge_vvm_u64m1(__riscv_vmv_v_x_u64m1(0, vl), vabs, mkeep, vl);

        vuint64m1_t a = vacc;
        vuint64m1_t b = vsel;
        while (1) {
            vbool64_t active = __riscv_vmsne_vx_u64m1_b64(b, 0ULL, vl);
            if (__riscv_vfirst_m_b64(active, vl) < 0) {
                break;
            }
            vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, a, b, vl);
            a = __riscv_vmerge_vvm_u64m1(a, b, active, vl);
            b = __riscv_vmerge_vvm_u64m1(b, r, active, vl);
        }
        vacc = a;

        off += vl;
    }

    vuint64m1_t acc = vacc;
    size_t vl = vlmax;

    while (vl > 1) {
        const size_t half = (vl + 1) >> 1;
        vuint64m1_t upper = __riscv_vslidedown_vx_u64m1(acc, (size_t)half, vl);

        size_t vl2 = __riscv_vsetvl_e64m1(half);
        vuint64m1_t a = acc;
        vuint64m1_t b = upper;
        while (1) {
            vbool64_t active = __riscv_vmsne_vx_u64m1_b64(b, 0ULL, vl2);
            if (__riscv_vfirst_m_b64(active, vl2) < 0) {
                break;
            }
            vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, a, b, vl2);
            a = __riscv_vmerge_vvm_u64m1(a, b, active, vl2);
            b = __riscv_vmerge_vvm_u64m1(b, r, active, vl2);
        }

        acc = a;
        vl = half;
    }

    uint64_t out = __riscv_vmv_x_s_u64m1_u64(acc);
    return (unsigned long long)out;
}
