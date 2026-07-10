/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1315
 * Dataset record id: teacher::codenet_2f02fb9da94f04dc_variant_a::grounded_direct_v1
 * sample_id: codenet_2f02fb9da94f04dc_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long stride_balance_reduce(int n, int stride, int max_rounds, int cap, int *arr, long long *buffer) {
    if (arr == 0 || buffer == 0 || n <= 0 || stride <= 0 || max_rounds <= 0 || cap < 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        buffer[i] = 0;
        ++i;
    }

    long long moved_total = 0;
    long long tail_loss = 0;
    int round = 0;

    while (round < max_rounds) {
        int changed = 0;

        int idx = 0;
        while (idx < n) {
            int *cell = arr + idx;
            if (*cell > cap) {
                long long overflow = (long long)(*cell - cap);
                *cell = cap;
                int to = idx + stride;
                if (to < n) {
                    buffer[to] += overflow;
                } else {
                    tail_loss += overflow;
                }
                changed = 1;
            }
            ++idx;
        }

        idx = 0;
        while (idx < n) {
            long long pending = buffer[idx];
            if (pending > 0) {
                buffer[idx] = 0;
                int room = cap - arr[idx];
                if (room > 0) {
                    long long take = pending < (long long)room ? pending : (long long)room;
                    arr[idx] += (int)take;
                    pending -= take;
                    moved_total += take;
                    if (take > 0) {
                        changed = 1;
                    }
                }
                if (pending > 0) {
                    int to = idx + stride;
                    if (to < n) {
                        buffer[to] += pending;
                    } else {
                        tail_loss += pending;
                    }
                }
            }
            ++idx;
        }

        if (!changed) {
            break;
        }
        ++round;
    }

    long long weighted_sum = 0;
    i = 0;
    while (i < n) {
        weighted_sum += (long long)arr[i] * (long long)(i + 1);
        ++i;
    }

    return weighted_sum + moved_total - tail_loss;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_balance_reduce(int n, int stride, int max_rounds, int cap, int *arr, long long *buffer)
{
    if (arr == 0 || buffer == 0 || n <= 0 || stride <= 0 || max_rounds <= 0 || cap < 0) {
        return 0;
    }

    {
        int64_t *buf64 = (int64_t *)buffer;
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(buf64 + i, vz, vl);
            i += (int)vl;
        }
    }

    long long moved_total = 0;
    long long tail_loss = 0;
    int round = 0;

    while (round < max_rounds) {
        int changed = 0;

        int idx = 0;
        while (idx < n) {
            int *cell = arr + idx;
            if (*cell > cap) {
                long long overflow = (long long)(*cell - cap);
                *cell = cap;
                int to = idx + stride;
                if (to < n) {
                    buffer[to] += overflow;
                } else {
                    tail_loss += overflow;
                }
                changed = 1;
            }
            ++idx;
        }

        idx = 0;
        while (idx < n) {
            long long pending = buffer[idx];
            if (pending > 0) {
                buffer[idx] = 0;
                int room = cap - arr[idx];
                if (room > 0) {
                    long long take = pending < (long long)room ? pending : (long long)room;
                    arr[idx] += (int)take;
                    pending -= take;
                    moved_total += take;
                    if (take > 0) {
                        changed = 1;
                    }
                }
                if (pending > 0) {
                    int to = idx + stride;
                    if (to < n) {
                        buffer[to] += pending;
                    } else {
                        tail_loss += pending;
                    }
                }
            }
            ++idx;
        }

        if (!changed) {
            break;
        }
        ++round;
    }

    long long weighted_sum = 0;
    {
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vval32 = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

            vuint32m1_t vidu = __riscv_vid_v_u32m1(vl);
            vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vidu);
            vint32m1_t vidx32 = __riscv_vadd_vx_i32m1(vid, i + 1, vl);

            vint64m2_t vval64 = __riscv_vsext_vf2_i64m2(vval32, vl);
            vint64m2_t vidx64 = __riscv_vsext_vf2_i64m2(vidx32, vl);
            vint64m2_t vprod = __riscv_vmul_vv_i64m2(vval64, vidx64, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

            i += (int)vl;
        }

        size_t vl1 = __riscv_vsetvl_e64m1(1);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        int64_t sum64 = 0;
        __riscv_vse64_v_i64m1(&sum64, vred, vl1);
        weighted_sum = (long long)sum64;
    }

    return weighted_sum + moved_total - tail_loss;
}
