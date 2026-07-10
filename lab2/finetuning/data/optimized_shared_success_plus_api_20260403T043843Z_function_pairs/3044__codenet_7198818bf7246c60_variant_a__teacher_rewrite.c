/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3044
 * Dataset record id: teacher::codenet_7198818bf7246c60_variant_a::grounded_direct_v1
 * sample_id: codenet_7198818bf7246c60_variant_a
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
long long count_capped_sums(const int *caps, int depth, int total, long long *workspace, int stride) {
    if (!caps || !workspace || depth < 0 || total < 0 || stride < total + 1) {
        return 0;
    }

    long long *last_row = workspace + depth * stride;
    for (int s = 0; s <= total; ++s) {
        last_row[s] = (s == 0) ? 1LL : 0LL;
    }

    for (int d = depth - 1; d >= 0; --d) {
        long long *curr = workspace + d * stride;
        long long *next = workspace + (d + 1) * stride;
        int cap = caps[d];
        if (cap < 0) {
            cap = 0;
        }

        for (int s = 0; s <= total; ++s) {
            int upper = (cap < s) ? cap : s;
            long long count = 0;
            for (int i = upper; i >= 0; --i) {
                count += next[s - i];
            }
            curr[s] = count;
        }
    }

    return workspace[total];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_capped_sums(const int *caps, int depth, int total, long long *workspace, int stride)
{
    if (!caps || !workspace || depth < 0 || total < 0 || stride < total + 1) {
        return 0;
    }

    long long *last_row = workspace + (long long)depth * stride;
    {
        size_t n = (size_t)(total + 1);
        size_t off = 0;
        while (off < n) {
            size_t vl = __riscv_vsetvl_e64m1(n - off);
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(last_row + off), vz, vl);
            off += vl;
        }
        last_row[0] = 1LL;
    }

    for (int d = depth - 1; d >= 0; --d) {
        long long *curr = workspace + (long long)d * stride;
        long long *next = workspace + (long long)(d + 1) * stride;
        int cap = caps[d];
        if (cap < 0) {
            cap = 0;
        }

        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);

        for (int s = 0; s <= total; ++s) {
            int lower = s - cap;
            if (lower < 0) {
                lower = 0;
            }
            int len = s - lower + 1;

            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
            const int64_t *base = (const int64_t *)(next + lower);

            int i = 0;
            while (i < len) {
                size_t remaining = (size_t)(len - i);
                size_t chunk = remaining < vlmax ? remaining : vlmax;
                vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)chunk, vlmax);
                vint64m1_t v = __riscv_vle64_v_i64m1_m(m, base + i, vlmax);
                vacc = __riscv_vadd_vv_i64m1_m(m, vacc, v, vlmax);
                i += (int)chunk;
            }

            vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vinit, vlmax);
            curr[s] = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
        }
    }

    return workspace[total];
}
