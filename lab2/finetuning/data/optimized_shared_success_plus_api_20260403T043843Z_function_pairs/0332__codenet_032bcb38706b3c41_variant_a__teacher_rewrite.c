/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0332
 * Dataset record id: teacher::codenet_032bcb38706b3c41_variant_a::grounded_direct_v1
 * sample_id: codenet_032bcb38706b3c41_variant_a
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
void build_stride_imbalance_profile(const int *samples, int n, int step, int pivot, int *out) {
    if (step <= 0) {
        step = 1;
    }

    int leftHits = 0;
    int rightHits = 0;
    long long leftIndexSum = 0;
    long long rightIndexSum = 0;
    long long leftValueSum = 0;
    long long rightValueSum = 0;

    for (int i = 0; i < n; i += step) {
        int v = samples[i];
        if (v >= pivot) {
            rightHits += 1;
            rightIndexSum += i;
            rightValueSum += v;
        }
    }

    for (int i = 0; i < n; ++i) {
        const int *cur = samples + i;

        if ((i % step) == 0 && *cur >= pivot) {
            rightHits -= 1;
            rightIndexSum -= i;
            rightValueSum -= *cur;
            leftHits += 1;
            leftIndexSum += i;
            leftValueSum += *cur;
        }

        long long leftDist = (long long)leftHits * i - leftIndexSum;
        long long rightDist = rightIndexSum - (long long)rightHits * i;
        long long drift = rightValueSum - leftValueSum;
        long long score = leftDist + rightDist + drift;

        if (*cur < pivot) {
            score += (long long)(pivot - *cur);
        } else if ((*cur - pivot) > step) {
            score -= (long long)(*cur - pivot - step);
        }

        out[i] = (int)score;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_stride_imbalance_profile(const int *samples, int n, int step, int pivot, int *out)
{
    if (step <= 0) {
        step = 1;
    }

    int leftHits = 0;
    int rightHits = 0;
    long long leftIndexSum = 0;
    long long rightIndexSum = 0;
    long long leftValueSum = 0;
    long long rightValueSum = 0;

    for (int i = 0; i < n; i += step) {
        int v = samples[i];
        if (v >= pivot) {
            rightHits += 1;
            rightIndexSum += i;
            rightValueSum += v;
        }
    }

    if (step <= 1) {
        for (int i = 0; i < n; ++i) {
            int curv = samples[i];

            if (curv >= pivot) {
                rightHits -= 1;
                rightIndexSum -= i;
                rightValueSum -= curv;
                leftHits += 1;
                leftIndexSum += i;
                leftValueSum += curv;
            }

            long long leftDist = (long long)leftHits * i - leftIndexSum;
            long long rightDist = rightIndexSum - (long long)rightHits * i;
            long long drift = rightValueSum - leftValueSum;
            long long score = leftDist + rightDist + drift;

            if (curv < pivot) {
                score += (long long)(pivot - curv);
            } else if ((curv - pivot) > step) {
                score -= (long long)(curv - pivot - step);
            }

            out[i] = (int)score;
        }
        return;
    }

    for (int base = 0; base < n; base += step) {
        int curv0 = samples[base];
        if (curv0 >= pivot) {
            rightHits -= 1;
            rightIndexSum -= base;
            rightValueSum -= curv0;
            leftHits += 1;
            leftIndexSum += base;
            leftValueSum += curv0;
        }

        long long a = (long long)leftHits - (long long)rightHits;
        long long b = (rightIndexSum - leftIndexSum) + (rightValueSum - leftValueSum);

        int end = base + step;
        if (end > n) {
            end = n;
        }

        int j = base;
        while (j < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));
            vuint32m1_t vidu = __riscv_vid_v_u32m1(vl);
            vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vidu);

            long long base0 = a * (long long)j + b;
            vint64m2_t vscore = __riscv_vwmul_vx_i64m2(vid, (int32_t)a, vl);
            vscore = __riscv_vadd_vx_i64m2(vscore, base0, vl);

            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(samples + j), vl);

            vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vcur, pivot, vl);
            vint32m1_t vdiff_lt =
                __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(pivot, vl), vcur, vl);
            vint64m2_t vdiff_lt64 = __riscv_vsext_vf2_i64m2(vdiff_lt, vl);
            vscore = __riscv_vadd_vv_i64m2_m(mlt, vscore, vdiff_lt64, vl);

            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vcur, pivot, vl);
            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vdiff, step, vl);
            vint32m1_t vdiff_gt = __riscv_vsub_vx_i32m1(vdiff, step, vl);
            vint64m2_t vdiff_gt64 = __riscv_vsext_vf2_i64m2(vdiff_gt, vl);
            vscore = __riscv_vsub_vv_i64m2_m(mgt, vscore, vdiff_gt64, vl);

            vint32m1_t vout = __riscv_vnsra_wx_i32m1(vscore, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + j), vout, vl);

            j += (int)vl;
        }
    }
}
