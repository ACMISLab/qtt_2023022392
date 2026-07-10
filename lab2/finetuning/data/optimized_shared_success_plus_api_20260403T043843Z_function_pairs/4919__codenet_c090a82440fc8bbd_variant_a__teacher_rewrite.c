/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4919
 * Dataset record id: teacher::codenet_c090a82440fc8bbd_variant_a::grounded_direct_v1
 * sample_id: codenet_c090a82440fc8bbd_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long build_divisor_profile(const long *values, int n, int stride, long *profile) {
    long reduced = 0;
    if (values == 0 || profile == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int idx = 0; idx < n; ++idx) {
        long x = *(values + (long)idx * stride);
        long divisors = 0;

        if (x > 0) {
            for (long d = 1; d <= x / d; ++d) {
                if (x % d == 0) {
                    long pair = x / d;
                    divisors += (pair == d) ? 1 : 2;
                }
            }
        }

        profile[idx] = divisors;
        if (idx > 0 && divisors < profile[idx - 1]) {
            reduced += profile[idx - 1] - divisors;
        } else {
            reduced += divisors;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long build_divisor_profile(const long *values, int n, int stride, long *profile)
{
    long reduced = 0;
    if (values == 0 || profile == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long prev_divisors = 0;
    int have_prev = 0;
    long byte_stride = (long)stride * (long)sizeof(long);

    for (int i = 0; i < n; ) {
        const size_t kMax = 256;
        size_t avl = (size_t)(n - i);
        if (avl > kMax) avl = kMax;
        size_t vl = __riscv_vsetvl_e64m1(avl);

        const long *base = values + (long)i * (long)stride;
        vint64m1_t vx = __riscv_vlse64_v_i64m1(base, byte_stride, vl);

        long x_buf[256];
        __riscv_vse64_v_i64m1(x_buf, vx, vl);
        long maxx = 0;
        for (size_t j = 0; j < vl; ++j) {
            long x = x_buf[j];
            if (x > maxx) maxx = x;
        }

        vbool64_t pos = __riscv_vmsgt_vx_i64m1_b64(vx, 0, vl);
        vint64m1_t vdivs = __riscv_vmv_v_x_i64m1(0, vl);

        if (maxx > 0) {
            for (long d = 1; d <= maxx / d; ++d) {
                long dd = d * d;
                vbool64_t active = __riscv_vmand_mm_b64(
                    pos, __riscv_vmsge_vx_i64m1_b64(vx, dd, vl), vl);

                vint64m1_t rem = __riscv_vrem_vx_i64m1(vx, d, vl);
                vbool64_t div0 = __riscv_vmand_mm_b64(
                    active, __riscv_vmseq_vx_i64m1_b64(rem, 0, vl), vl);

                vdivs = __riscv_vadd_vx_i64m1_m(div0, vdivs, 2, vl);

                vbool64_t square = __riscv_vmand_mm_b64(
                    div0, __riscv_vmseq_vx_i64m1_b64(vx, dd, vl), vl);
                vdivs = __riscv_vsub_vx_i64m1_m(square, vdivs, 1, vl);
            }
        }

        long div_buf[256];
        __riscv_vse64_v_i64m1(div_buf, vdivs, vl);
        for (size_t lane = 0; lane < vl; ++lane) {
            long divisors = div_buf[lane];
            int idx = i + (int)lane;
            profile[idx] = divisors;
            if (have_prev && divisors < prev_divisors) {
                reduced += prev_divisors - divisors;
            } else {
                reduced += divisors;
            }
            prev_divisors = divisors;
            have_prev = 1;
        }

        i += (int)vl;
    }

    return reduced;
}
