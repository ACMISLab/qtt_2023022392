/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4447
 * Dataset record id: teacher::codenet_abcb55d043f72afc_variant_a::grounded_direct_v1
 * sample_id: codenet_abcb55d043f72afc_variant_a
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
int smooth_and_reduce_strided(int *arr, int n, int stride, int limit)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    long long score = 0;
    int lane = 0;

    while (lane < stride && lane < n) {
        int i = lane + stride;

        while (i < n) {
            int prev = *(arr + i - stride);
            int cur = *(arr + i);
            int diff = cur - prev;

            if (diff > limit) {
                cur = prev + limit;
                *(arr + i) = cur;
            } else if (diff < -limit) {
                cur = prev - limit;
                *(arr + i) = cur;
            }

            score += (long long)(cur - prev) * (long long)(cur - prev);

            if (i >= lane + 2 * stride) {
                int back = i - stride;

                while (back >= lane + stride) {
                    int left = *(arr + back - stride);
                    int mid = *(arr + back);
                    int d = mid - left;

                    if (d > limit) {
                        *(arr + back) = left + limit;
                        score += (long long)(d - limit);
                    } else if (d < -limit) {
                        *(arr + back) = left - limit;
                        score += (long long)(-limit - d);
                    } else {
                        break;
                    }

                    back -= stride;
                }
            }

            i += stride;
        }

        lane++;
    }

    if (score > 2147483647LL) {
        return 2147483647;
    }
    return (int)score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_and_reduce_strided(int *arr, int n, int stride, int limit)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    long long score = 0;
    int lane_count = (stride < n) ? stride : n;

    for (int base_lane = 0; base_lane < lane_count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_count - base_lane));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vlane = __riscv_vadd_vx_u32m1(vid, (uint32_t)base_lane, vl);

        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint64m2_t vscore = __riscv_vmv_v_x_i64m2(0, vl);

        for (int k = 1;; ++k) {
            long long step_base = (long long)k * (long long)stride;
            if (step_base >= (long long)n) {
                break;
            }

            int active = n - (int)step_base;
            if (active > lane_count) {
                active = lane_count;
            }

            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vlane, (uint32_t)active, vl);

            const int32_t *prev_ptr = (const int32_t *)(arr + (k - 1) * stride + base_lane);
            int32_t *cur_ptr = (int32_t *)(arr + k * stride + base_lane);

            vint32m1_t vprev = __riscv_vle32_v_i32m1_m(m, prev_ptr, vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1_m(m, cur_ptr, vl);

            vprev = __riscv_vmerge_vvm_i32m1(vzero32, vprev, m, vl);
            vcur = __riscv_vmerge_vvm_i32m1(vzero32, vcur, m, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);

            vbool32_t mhi = __riscv_vmsgt_vx_i32m1_b32(vdiff, limit, vl);
            vbool32_t mlo = __riscv_vmslt_vx_i32m1_b32(vdiff, -limit, vl);

            vint32m1_t vhi = __riscv_vadd_vx_i32m1(vprev, limit, vl);
            vint32m1_t vlo = __riscv_vsub_vx_i32m1(vprev, limit, vl);

            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vcur, vhi, mhi, vl);
            vnew = __riscv_vmerge_vvm_i32m1(vnew, vlo, mlo, vl);

            __riscv_vse32_v_i32m1_m(m, cur_ptr, vnew, vl);

            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vnew, vprev, vl);
            vint64m2_t vdelta2 = __riscv_vwmul_vv_i64m2(vdelta, vdelta, vl);
            vscore = __riscv_vadd_vv_i64m2(vscore, vdelta2, vl);

            if (k >= 2) {
                for (size_t off = 0; off < vl; ++off) {
                    int lane = base_lane + (int)off;
                    if (lane >= active) {
                        continue;
                    }

                    int i = lane + k * stride;
                    int back = i - stride;

                    while (back >= lane + stride) {
                        int left = *(arr + back - stride);
                        int mid = *(arr + back);
                        int d = mid - left;

                        if (d > limit) {
                            *(arr + back) = left + limit;
                            score += (long long)(d - limit);
                        } else if (d < -limit) {
                            *(arr + back) = left - limit;
                            score += (long long)(-limit - d);
                        } else {
                            break;
                        }

                        back -= stride;
                    }
                }
            }
        }

        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vscore, vzero64, vl);
        score += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

        base_lane += (int)vl;
    }

    if (score > 2147483647LL) {
        return 2147483647;
    }
    return (int)score;
}
