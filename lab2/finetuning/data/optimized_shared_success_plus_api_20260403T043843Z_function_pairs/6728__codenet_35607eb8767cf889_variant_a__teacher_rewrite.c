/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6728
 * Dataset record id: teacher::codenet_35607eb8767cf889_variant_a::grounded_direct_v1
 * sample_id: codenet_35607eb8767cf889_variant_a
 * split: val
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
int build_transition_profile(const int *x, int n, int levels, long long *profile) {
    enum { MAX_LEVELS = 32 };
    long long prev[MAX_LEVELS * MAX_LEVELS];
    long long curr[MAX_LEVELS * MAX_LEVELS];
    int state_count;

    if (x == 0 || profile == 0 || n <= 0 || levels <= 0 || levels > MAX_LEVELS) {
        return -1;
    }

    state_count = levels * levels;
    for (int i = 0; i < state_count; ++i) {
        prev[i] = 0;
        curr[i] = 0;
    }
    prev[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = x[i];
        if (v < 0) {
            v = 0;
        } else if (v >= levels) {
            v = levels - 1;
        }

        for (int s = 0; s < state_count; ++s) {
            curr[s] = 0;
        }

        for (int a = 0; a < levels; ++a) {
            int row = a * levels;
            for (int b = 0; b < levels; ++b) {
                long long ways = prev[row + b];
                if (ways == 0) {
                    continue;
                }
                curr[row + v] += ways;
                curr[v * levels + b] += ways;
            }
        }

        for (int s = 0; s < state_count; ++s) {
            prev[s] = curr[s];
        }
    }

    for (int i = 0; i < levels; ++i) {
        profile[i] = 0;
    }

    for (int a = 0; a < levels; ++a) {
        int row = a * levels;
        for (int b = 0; b < levels; ++b) {
            long long ways = prev[row + b];
            int idx = (a > b) ? a : b;
            if (((a + b) & 1) == 0) {
                profile[idx] += ways * 2;
            } else {
                profile[idx] += ways;
            }
        }
    }

    long long checksum = 0;
    for (int i = 0; i < levels; i += 2) {
        checksum += profile[i];
        if (i + 1 < levels && profile[i + 1] > profile[i]) {
            profile[i + 1] -= profile[i];
        }
    }

    return (int)(checksum & 0x7fffffff);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_transition_profile(const int *x, int n, int levels, long long *profile)
{
    long long buf0[32 * 32];
    long long buf1[32 * 32];
    long long *prev = buf0;
    long long *curr = buf1;
    int state_count;

    if (x == 0 || profile == 0 || n <= 0 || levels <= 0 || levels > 32) {
        return -1;
    }

    state_count = levels * levels;

    for (int i = 0; i < state_count; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(state_count - i));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1((int64_t)0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(buf0 + i), vz, vl);
        __riscv_vse64_v_i64m1((int64_t *)(buf1 + i), vz, vl);
        i += (int)vl;
    }
    prev[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = x[i];
        if (v < 0) {
            v = 0;
        } else if (v >= levels) {
            v = levels - 1;
        }

        for (int s = 0; s < state_count; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(state_count - s));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1((int64_t)0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(curr + s), vz, vl);
            s += (int)vl;
        }

        int64_t col_tmp[32];

        for (int b0 = 0; b0 < levels; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(levels - b0));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1((int64_t)0, vl);
            __riscv_vse64_v_i64m1(col_tmp + b0, vz, vl);
            b0 += (int)vl;
        }

        for (int a = 0; a < levels; ++a) {
            int row_base = a * levels;
            for (int b0 = 0; b0 < levels; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(levels - b0));
                vint64m1_t vprev = __riscv_vle64_v_i64m1((const int64_t *)(prev + row_base + b0), vl);
                vint64m1_t vacc = __riscv_vle64_v_i64m1(col_tmp + b0, vl);
                vacc = __riscv_vadd_vv_i64m1(vacc, vprev, vl);
                __riscv_vse64_v_i64m1(col_tmp + b0, vacc, vl);
                b0 += (int)vl;
            }
        }

        {
            int dst_base = v * levels;
            for (int b0 = 0; b0 < levels; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(levels - b0));
                vint64m1_t vcol = __riscv_vle64_v_i64m1(col_tmp + b0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(curr + dst_base + b0), vcol, vl);
                b0 += (int)vl;
            }
        }

        for (int a = 0; a < levels; ++a) {
            int row_base = a * levels;
            long long rowsum = 0;

            for (int b0 = 0; b0 < levels; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(levels - b0));
                vint64m1_t vprev = __riscv_vle64_v_i64m1((const int64_t *)(prev + row_base + b0), vl);
                vint64m1_t vacc = __riscv_vmv_v_x_i64m1((int64_t)0, vl);
                vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vprev, vacc, vl);

                int64_t part = 0;
                __riscv_vse64_v_i64m1(&part, vsum, (size_t)1);
                rowsum += (long long)part;

                b0 += (int)vl;
            }

            curr[row_base + v] += rowsum;
        }
        long long *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    for (int i = 0; i < levels; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(levels - i));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1((int64_t)0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(profile + i), vz, vl);
        i += (int)vl;
    }

    for (int a = 0; a < levels; ++a) {
        int row = a * levels;
        for (int b = 0; b < levels; ++b) {
            long long ways = prev[row + b];
            int idx = (a > b) ? a : b;
            if (((a + b) & 1) == 0) {
                profile[idx] += ways * 2;
            } else {
                profile[idx] += ways;
            }
        }
    }

    long long checksum = 0;
    for (int i = 0; i < levels; i += 2) {
        checksum += profile[i];
        if (i + 1 < levels && profile[i + 1] > profile[i]) {
            profile[i + 1] -= profile[i];
        }
    }

    return (int)(checksum & 0x7fffffff);
}
