/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1489
 * Dataset record id: teacher::codenet_356fc0c8aae33661_variant_a::grounded_direct_v1
 * sample_id: codenet_356fc0c8aae33661_variant_a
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
int select_job_with_aging(const int *arrival,
                          const int *burst,
                          const int *priority,
                          int *remaining,
                          int *age_credit,
                          int n,
                          int stride,
                          int now,
                          int *completion_time,
                          int *pressure_sum)
{
    if (!arrival || !burst || !priority || !remaining || !age_credit ||
        !completion_time || !pressure_sum || n <= 0 || stride <= 0) {
        return -1;
    }

    int i = 0;
    int best = -1;
    int best_off = 0;
    int best_eff_prio = 0;

    while (i < n) {
        int off = i * stride;
        if (remaining[off] > 0 && arrival[off] <= now) {
            int eff_prio = priority[off] + age_credit[off];
            if (best < 0 ||
                eff_prio > best_eff_prio ||
                (eff_prio == best_eff_prio && burst[off] < burst[best_off]) ||
                (eff_prio == best_eff_prio && burst[off] == burst[best_off] &&
                 arrival[off] < arrival[best_off])) {
                best = i;
                best_off = off;
                best_eff_prio = eff_prio;
            }
        }
        i++;
    }

    if (best < 0) {
        int earliest = 0;
        i = 0;
        while (i < n) {
            int off = i * stride;
            if (remaining[off] > 0) {
                if (best < 0 || arrival[off] < earliest ||
                    (arrival[off] == earliest && priority[off] > priority[best_off])) {
                    best = i;
                    best_off = off;
                    earliest = arrival[off];
                }
            }
            i++;
        }
        if (best < 0) {
            *completion_time = now;
            *pressure_sum = 0;
            return -1;
        }
        if (now < arrival[best_off]) {
            now = arrival[best_off];
        }
    }

    int run = remaining[best_off];
    if (run <= 0) {
        run = burst[best_off];
    }
    if (run <= 0) {
        run = 1;
    }

    int finish = now + run;
    remaining[best_off] = 0;
    age_credit[best_off] = 0;

    int pressure = 0;
    i = 0;
    while (i < n) {
        int off = i * stride;
        if (i != best && remaining[off] > 0) {
            int waited = finish - arrival[off];
            if (waited > 0) {
                pressure += waited * (priority[off] + 1);
                age_credit[off] += 1 + (waited >> 2);
            }
        }
        i++;
    }

    *completion_time = finish;
    *pressure_sum = pressure;
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_job_with_aging(const int *arrival,
                          const int *burst,
                          const int *priority,
                          int *remaining,
                          int *age_credit,
                          int n,
                          int stride,
                          int now,
                          int *completion_time,
                          int *pressure_sum)
{
    if (!arrival || !burst || !priority || !remaining || !age_credit ||
        !completion_time || !pressure_sum || n <= 0 || stride <= 0) {
        return -1;
    }

    int best = -1;
    int best_off = 0;
    int best_eff_prio = 0;
    int best_burst = 0;
    int best_arrival = 0;

    for (int i = 0; i < n; ++i) {
        int off = i * stride;
        int rem = remaining[off];
        int arrv = arrival[off];
        if (rem > 0 && arrv <= now) {
            int eff_prio = priority[off] + age_credit[off];
            int burv = burst[off];
            if (best < 0 ||
                eff_prio > best_eff_prio ||
                (eff_prio == best_eff_prio && burv < best_burst) ||
                (eff_prio == best_eff_prio && burv == best_burst && arrv < best_arrival)) {
                best = i;
                best_off = off;
                best_eff_prio = eff_prio;
                best_burst = burv;
                best_arrival = arrv;
            }
        }
    }

    if (best < 0) {
        int earliest = 0;
        int best_prio = 0;

        for (int i = 0; i < n; ++i) {
            int off = i * stride;
            int rem = remaining[off];
            if (rem > 0) {
                int arrv = arrival[off];
                int pr = priority[off];
                if (best < 0 || arrv < earliest ||
                    (arrv == earliest && pr > best_prio)) {
                    best = i;
                    best_off = off;
                    earliest = arrv;
                    best_prio = pr;
                }
            }
        }

        if (best < 0) {
            *completion_time = now;
            *pressure_sum = 0;
            return -1;
        }

        if (now < arrival[best_off]) {
            now = arrival[best_off];
        }
    }

    int run = remaining[best_off];
    if (run <= 0) {
        run = burst[best_off];
    }
    if (run <= 0) {
        run = 1;
    }

    int finish = now + run;
    remaining[best_off] = 0;
    age_credit[best_off] = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vpsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *p_rem = (const int32_t *)(remaining + i * stride);
        const int32_t *p_arr = (const int32_t *)(arrival + i * stride);
        const int32_t *p_pri = (const int32_t *)(priority + i * stride);
        int32_t *p_age = (int32_t *)(age_credit + i * stride);

        vint32m1_t vrem = __riscv_vlse32_v_i32m1(p_rem, byte_stride, vl);
        vint32m1_t varr = __riscv_vlse32_v_i32m1(p_arr, byte_stride, vl);
        vint32m1_t vpri = __riscv_vlse32_v_i32m1(p_pri, byte_stride, vl);
        vint32m1_t vage = __riscv_vlse32_v_i32m1(p_age, byte_stride, vl);

        vint32m1_t vfinish = __riscv_vmv_v_x_i32m1(finish, vl);
        vint32m1_t vwait = __riscv_vsub_vv_i32m1(vfinish, varr, vl);

        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t m_rem = __riscv_vmsgt_vx_i32m1_b32(vrem, 0, vl);
        vbool32_t m_wait = __riscv_vmsgt_vx_i32m1_b32(vwait, 0, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_rem, m_wait, vl);

        const vint32m1_t vpri1 = __riscv_vadd_vx_i32m1(vpri, 1, vl);
        const vint32m1_t vprod = __riscv_vmul_vv_i32m1(vwait, vpri1, vl);
        const vint32m1_t vprod_masked = __riscv_vmerge_vvm_i32m1(vzero32, vprod, m, vl);
        const vint64m2_t vprod64 = __riscv_vwadd_vx_i64m2(vprod_masked, 0, vl);
        vpsum = __riscv_vadd_vv_i64m2(vpsum, vprod64, vl);

        const vint32m1_t vshift = __riscv_vsra_vx_i32m1(vwait, 2, vl);
        const vint32m1_t vinc = __riscv_vadd_vx_i32m1(vshift, 1, vl);
        const vint32m1_t vinc_masked = __riscv_vmerge_vvm_i32m1(vzero32, vinc, m, vl);
        const vint32m1_t vnew_age = __riscv_vadd_vv_i32m1(vage, vinc_masked, vl);
        __riscv_vsse32_v_i32m1(p_age, byte_stride, vnew_age, vl);

        i += (int)vl;
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vpsum, vzero64, vlmax);
    int64_t pressure64 = 0;
    __riscv_vse64_v_i64m1(&pressure64, vred, 1);

    *completion_time = finish;
    *pressure_sum = (int)pressure64;
    return best;
}
