/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3842
 * Dataset record id: teacher::codenet_93486d08f99e94f5_variant_a::grounded_direct_v1
 * sample_id: codenet_93486d08f99e94f5_variant_a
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
int stride_prime_mask_reduce(const int *data, int length, int stride, int upper, unsigned char *mask) {
    if (!data || !mask || length <= 0 || stride <= 0 || upper < 2) {
        return 0;
    }

    for (int i = 0; i <= upper; ++i) {
        mask[i] = 1;
    }
    mask[0] = 0;
    mask[1] = 0;

    for (int i = 2; i <= upper / i; ++i) {
        if (mask[i]) {
            for (int j = i * i; j <= upper; j += i) {
                mask[j] = 0;
            }
        }
    }

    int acc = 0;
    int seen = 0;
    for (int idx = 0; idx < length; idx += stride) {
        int v = *(data + idx);
        int key = v % (upper - 1);
        if (key < 0) {
            key = -key;
        }
        key += 2;

        if (mask[key]) {
            acc += v;
            ++seen;
        } else {
            acc -= v / 2;
        }

        if (seen != 0 && (seen % 4) == 0) {
            acc += key;
        }
    }

    for (int i = 2; i <= upper; ++i) {
        if (mask[i] && (i % stride) == 0) {
            acc += i;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_mask_reduce(const int *data, int length, int stride, int upper, unsigned char *mask)
{
    if (!data || !mask || length <= 0 || stride <= 0 || upper < 2) {
        return 0;
    }

    for (int i = 0; i <= upper; ++i) {
        mask[i] = 1;
    }
    mask[0] = 0;
    mask[1] = 0;

    for (int i = 2; i <= upper / i; ++i) {
        if (mask[i]) {
            for (int j = i * i; j <= upper; j += i) {
                mask[j] = 0;
            }
        }
    }

    int acc = 0;
    int seen = 0;
    const int mod_base = upper - 1;
    for (int idx = 0; idx < length; idx += stride) {
        int v = data[idx];
        int key = v % mod_base;
        if (key < 0) {
            key = -key;
        }
        key += 2;

        if (mask[key]) {
            acc += v;
            ++seen;
        } else {
            acc -= v / 2;
        }

        if (seen != 0 && (seen & 3) == 0) {
            acc += key;
        }
    }

    int first = ((2 + stride - 1) / stride) * stride;
    if (first <= upper) {
        size_t count = ((size_t)(upper - first) / (size_t)stride) + 1u;

        const size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
        vuint32m4_t vsum = __riscv_vmv_v_x_u32m4(0, vlmax);

        for (size_t k = 0; k < count;) {
            size_t vl = __riscv_vsetvl_e32m4(count - k);
            size_t base = (size_t)first + k * (size_t)stride;

            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
            vuint32m4_t vstep = __riscv_vmul_vx_u32m4(vid, (uint32_t)stride, vl);
            vuint32m4_t vind = __riscv_vadd_vx_u32m4(vstep, (uint32_t)base, vl);

            vuint8m1_t mb = __riscv_vlse8_v_u8m1((const uint8_t *)(mask + base), (ptrdiff_t)stride, vl);
            vbool8_t mprime = __riscv_vmsne_vx_u8m1_b8(mb, 0, vl);

            vsum = __riscv_vadd_vv_u32m4_m(mprime, vsum, vind, vl);
            k += vl;
        }

        vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(vsum, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
        uint32_t part = 0;
        __riscv_vse32_v_u32m1(&part, red, 1);
        acc += (int)part;
    }

    return acc;
}
