/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1208
 * Dataset record id: teacher::codenet_2afafb8687caabe6_simple_seed::grounded_direct_v1
 * sample_id: codenet_2afafb8687caabe6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int find_best_shift_index(const int *S1, int N, const int *S2, int M) {
    int sum1 = 0;
    int sum2 = 0;
    int limit = N > M ? N : M;
    for (int i = 0; i < limit; ++i) {
        if (i < N) sum1 += S1[i];
        if (i < M) sum2 += S2[i];
    }
    int diff = sum1 - sum2;
    int best = 1 << 30;
    int ans = -1;
    for (int i = 0; i < N; ++i) {
        int cur = diff - (S1[i] << 1);
        int score = cur < 0 ? -cur : cur;
        if (score < best) {
            best = score;
            ans = i;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_best_shift_index(const int *S1, int N, const int *S2, int M)
{
    int sum1 = 0;
    int sum2 = 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int step = (int)vlmax;

    if (step > 0) {
        if (N > 0) {
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            int i = 0;
            for (; i + step <= N; i += step) {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(S1 + i), vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t partial = 0;
            __riscv_vse32_v_i32m1(&partial, vred, 1);
            sum1 += (int)partial;

            for (; i < N; ++i) {
                sum1 += S1[i];
            }
        }

        if (M > 0) {
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            int i = 0;
            for (; i + step <= M; i += step) {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(S2 + i), vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t partial = 0;
            __riscv_vse32_v_i32m1(&partial, vred, 1);
            sum2 += (int)partial;

            for (; i < M; ++i) {
                sum2 += S2[i];
            }
        }
    } else {
        for (int i = 0; i < N; ++i) {
            sum1 += S1[i];
        }
        for (int i = 0; i < M; ++i) {
            sum2 += S2[i];
        }
    }

    int diff = sum1 - sum2;
    int best = 1 << 30;
    int ans = -1;

    if (N <= 0) {
        return -1;
    }

    if (step > 0) {
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(best, vlmax);
        vint32m1_t vidxbest = __riscv_vmv_v_x_i32m1(0, vlmax);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        int i = 0;
        for (; i + step <= N; i += step) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(S1 + i), vlmax);
            vint32m1_t doubled = __riscv_vadd_vv_i32m1(v, v, vlmax);
            vint32m1_t neg = __riscv_vmul_vx_i32m1(doubled, -1, vlmax);
            vint32m1_t curv = __riscv_vadd_vx_i32m1(neg, (int32_t)diff, vlmax);

            vbool32_t mask_neg = __riscv_vmslt_vx_i32m1_b32(curv, 0, vlmax);
            vint32m1_t cur_neg = __riscv_vmul_vx_i32m1(curv, -1, vlmax);
            vint32m1_t scorev = __riscv_vmerge_vvm_i32m1(curv, cur_neg, mask_neg, vlmax);

            vbool32_t mask_lt = __riscv_vmslt_vv_i32m1_b32(scorev, vbest, vlmax);
            vbest = __riscv_vmerge_vvm_i32m1(vbest, scorev, mask_lt, vlmax);

            vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vlmax);
            vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
            vidxbest = __riscv_vmerge_vvm_i32m1(vidxbest, vidx, mask_lt, vlmax);
        }

        int32_t best_buf[vlmax];
        int32_t idx_buf[vlmax];
        __riscv_vse32_v_i32m1(best_buf, vbest, vlmax);
        __riscv_vse32_v_i32m1(idx_buf, vidxbest, vlmax);

        for (size_t lane = 0; lane < vlmax; ++lane) {
            int score = (int)best_buf[lane];
            int idx = (int)idx_buf[lane];
            if (score < best || (score == best && (ans < 0 || idx < ans))) {
                best = score;
                ans = idx;
            }
        }

        for (; i < N; ++i) {
            int cur = diff - (S1[i] << 1);
            int score = cur < 0 ? -cur : cur;
            if (score < best) {
                best = score;
                ans = i;
            }
        }
    } else {
        for (int i = 0; i < N; ++i) {
            int cur = diff - (S1[i] << 1);
            int score = cur < 0 ? -cur : cur;
            if (score < best) {
                best = score;
                ans = i;
            }
        }
    }

    return ans;
}
