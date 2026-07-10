/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4646
 * Dataset record id: teacher::codenet_b3be142489ed2505_variant_a::grounded_direct_v1
 * sample_id: codenet_b3be142489ed2505_variant_a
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
long long reduce_strided_power_clamp(const int *x, int n, int stride, int max_exp, long long clamp) {
    if (x == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_exp <= 0) {
        max_exp = 1;
    }
    if (clamp < 0) {
        clamp = -clamp;
    }

    long long total = 0;
    int idx = 0;
    while (idx < n) {
        int base = *(x + idx);
        int exp = (idx % max_exp) + 1;

        long long term = 1;
        while (exp > 0) {
            term *= (long long)base;
            exp--;
        }

        if (term > clamp) {
            total += clamp;
        } else if (term < -clamp) {
            total -= clamp;
        } else {
            total += term;
        }

        idx += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_power_clamp(const int *x, int n, int stride, int max_exp, long long clamp)
{
    if (x == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_exp <= 0) {
        max_exp = 1;
    }
    if (clamp < 0) {
        clamp = -clamp;
    }
    if (clamp == 0) {
        return 0;
    }

    size_t remaining = (size_t)((n - 1) / stride) + 1u;
    size_t vl = __riscv_vsetvl_e64m1(remaining);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    uint64_t max_exp_u = (uint64_t)(unsigned)max_exp;
    unsigned int exp_bits = 0;
    {
        uint64_t t = max_exp_u;
        do {
            ++exp_bits;
            t >>= 1;
        } while (t);
    }

    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

    size_t processed = 0;
    while (processed + vl <= remaining) {
        uint64_t idx_base = (uint64_t)(processed * (size_t)stride);
        const int32_t *base_ptr = (const int32_t *)(x + (ptrdiff_t)idx_base);

        vint32mf2_t vbase32 = __riscv_vlse32_v_i32mf2(base_ptr, byte_stride, vl);
        vint64m1_t vbase = __riscv_vsext_vf2_i64m1(vbase32, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vidx = __riscv_vmul_vx_u64m1(vid, (uint64_t)(unsigned)stride, vl);
        vidx = __riscv_vadd_vx_u64m1(vidx, idx_base, vl);
        vuint64m1_t vexp = __riscv_vremu_vx_u64m1(vidx, max_exp_u, vl);
        vexp = __riscv_vadd_vx_u64m1(vexp, 1, vl);

        vint64m1_t vterm = __riscv_vmv_v_x_i64m1(1, vl);
        vint64m1_t vpow = vbase;
        vuint64m1_t e = vexp;
        for (unsigned int b = 0; b < exp_bits; ++b) {
            vuint64m1_t e1 = __riscv_vand_vx_u64m1(e, 1, vl);
            vbool64_t m = __riscv_vmsne_vx_u64m1_b64(e1, 0, vl);
            vterm = __riscv_vmul_vv_i64m1_m(m, vterm, vpow, vl);
            e = __riscv_vsrl_vx_u64m1(e, 1, vl);
            if (b + 1 < exp_bits) {
                vpow = __riscv_vmul_vv_i64m1(vpow, vpow, vl);
            }
        }

        vterm = __riscv_vmin_vx_i64m1(vterm, (int64_t)clamp, vl);
        vterm = __riscv_vmax_vx_i64m1(vterm, (int64_t)(-clamp), vl);
        vsum = __riscv_vadd_vv_i64m1(vsum, vterm, vl);

        processed += vl;
    }

    long long tail_sum = 0;
    for (; processed < remaining; ++processed) {
        int idx = (int)(processed * (size_t)stride);
        int base = x[idx];
        int exp = (idx % max_exp) + 1;

        long long term = 1;
        while (exp > 0) {
            term *= (long long)base;
            exp--;
        }

        if (term > clamp) {
            term = clamp;
        } else if (term < -clamp) {
            term = -clamp;
        }

        tail_sum += term;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vl);
    int64_t red_out;
    __riscv_vse64_v_i64m1(&red_out, vred, 1);
    return (long long)red_out + tail_sum;
}
