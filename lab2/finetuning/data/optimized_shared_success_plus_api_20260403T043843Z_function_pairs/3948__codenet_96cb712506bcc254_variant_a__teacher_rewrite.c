/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3948
 * Dataset record id: teacher::codenet_96cb712506bcc254_variant_a::grounded_direct_v1
 * sample_id: codenet_96cb712506bcc254_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int select_stride_reduction_seed(const int *a, int n, int stride, int window, int threshold, int *out_score) {
    if (a == 0 || out_score == 0 || n <= 0 || window <= 0 || stride == 0) {
        return -1;
    }

    int start = 0;
    int best_start = 0;
    long long best_value = 0;
    int has_best = 0;

    while (start < n) {
        int t = 0;
        long long acc = 0;
        int positives = 0;
        int negatives = 0;

        while (t < window) {
            int idx = (start + t * stride) % n;
            if (idx < 0) {
                idx += n;
            }

            int v = *(a + idx);
            if (v >= threshold) {
                acc += v;
                positives++;
            } else {
                acc -= (threshold - v);
                negatives++;
            }

            if ((t & 1) == 1) {
                int prev_idx = (start + (t - 1) * stride) % n;
                if (prev_idx < 0) {
                    prev_idx += n;
                }
                int prev = *(a + prev_idx);
                if (v < prev) {
                    acc -= (prev - v) / 2;
                }
            }

            t++;
        }

        long long score = acc + (long long)positives * 3 - (long long)negatives * 2;

        if (!has_best || score > best_value) {
            best_value = score;
            best_start = start;
            has_best = 1;
        } else if (score == best_value) {
            int p = 0;
            while (p < window) {
                int b_idx = (best_start + p * stride) % n;
                int c_idx = (start + p * stride) % n;
                if (b_idx < 0) {
                    b_idx += n;
                }
                if (c_idx < 0) {
                    c_idx += n;
                }

                int bv = *(a + b_idx);
                int cv = *(a + c_idx);
                if (cv > bv) {
                    best_start = start;
                    break;
                }
                if (cv < bv) {
                    break;
                }
                p++;
            }
        }

        start++;
    }

    *out_score = (int)best_value;
    return best_start;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_stride_reduction_seed(const int *a, int n, int stride, int window, int threshold, int *out_score)
{
    if (a == 0 || out_score == 0 || n <= 0 || window <= 0 || stride == 0) {
        return -1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)window);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vnegone = __riscv_vmv_v_x_i32m1(-1, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int penalty_scalar = -(threshold + 5);
    vint32m1_t vpenalty = __riscv_vmv_v_x_i32m1(penalty_scalar, vlmax);

    int best_start = 0;
    long long best_value = 0;
    int has_best = 0;

    for (int start = 0; start < n; ++start) {
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int t = 0;
        int prev_scalar = 0;

        while (t < window) {
            long long raw = (long long)start + (long long)t * (long long)stride;
            int idx0 = (int)(raw % (long long)n);
            if (idx0 < 0) {
                idx0 += n;
            }

            size_t usable;
            if (stride > 0) {
                long long max_steps = ((long long)(n - 1 - idx0)) / (long long)stride;
                usable = (size_t)(max_steps + 1);
            } else {
                long long step = -(long long)stride;
                long long max_steps = ((long long)idx0) / step;
                usable = (size_t)(max_steps + 1);
            }

            size_t seg = (size_t)(window - t);
            if (seg > usable) {
                seg = usable;
            }

            while (seg) {
                size_t chunk = (seg < vlmax) ? seg : vlmax;
                vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);

                vint32m1_t vvals =
                    __riscv_vlse32_v_i32m1_m(mactive, (const int32_t *)(a + idx0), byte_stride, vlmax);

                vacc = __riscv_vwmacc_vv_i64m2_m(mactive, vacc, vvals, vone, vlmax);

                vbool32_t mlt_th = __riscv_vmslt_vx_i32m1_b32(vvals, threshold, vlmax);
                vbool32_t mlt_th_a = __riscv_vmand_mm_b32(mactive, mlt_th, vlmax);
                vacc = __riscv_vwmacc_vv_i64m2_m(mlt_th_a, vacc, vone, vpenalty, vlmax);

                vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vlmax);
                vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vpos, 1u, vlmax);
                vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vlsb, 0u, vlmax);
                vbool32_t modd_a = __riscv_vmand_mm_b32(mactive, modd, vlmax);

                vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vvals, prev_scalar, vlmax);
                vbool32_t mlt_prev = __riscv_vmslt_vv_i32m1_b32(vvals, vprev, vlmax);
                vbool32_t mpen = __riscv_vmand_mm_b32(modd_a, mlt_prev, vlmax);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vprev, vvals, vlmax);
                vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff, 1, vlmax);
                vacc = __riscv_vwmacc_vv_i64m2_m(mpen, vacc, vhalf, vnegone, vlmax);

                size_t shift = chunk - 1;
                vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vvals, shift, vlmax);
                prev_scalar = __riscv_vmv_x_s_i32m1_i32(vlast);

                t += (int)chunk;
                idx0 += (int)chunk * stride;
                seg -= chunk;
            }
        }

        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        long long score = __riscv_vmv_x_s_i64m1_i64(vsum) + 3LL * (long long)window;

        if (!has_best || score > best_value) {
            best_value = score;
            best_start = start;
            has_best = 1;
        } else if (score == best_value) {
            int p = 0;
            while (p < window) {
                long long b_raw = (long long)best_start + (long long)p * (long long)stride;
                long long c_raw = (long long)start + (long long)p * (long long)stride;

                int b_idx = (int)(b_raw % (long long)n);
                int c_idx = (int)(c_raw % (long long)n);

                if (b_idx < 0) {
                    b_idx += n;
                }
                if (c_idx < 0) {
                    c_idx += n;
                }

                int bv = *(a + b_idx);
                int cv = *(a + c_idx);
                if (cv > bv) {
                    best_start = start;
                    break;
                }
                if (cv < bv) {
                    break;
                }
                p++;
            }
        }
    }

    *out_score = (int)best_value;
    return best_start;
}
